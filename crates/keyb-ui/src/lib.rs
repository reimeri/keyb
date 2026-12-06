//! keyb-ui: the zooming canvas (SPEC §7).
//!
//! Two window frontends share one frame core:
//! - `layer_shell`: Wayland wlr-layer-shell overlay that can never take
//!   keyboard focus (SPEC §7.3) — the OSK proper.
//! - `winit_shell`: X11 override-redirect/dock OSK, and a plain window for
//!   development.
//!
//! Committed-text changes are forwarded to `sink` every frame; keyb-app
//! routes them to the injection worker (keyb-ui never depends on
//! keyb-inject).

mod font;
mod layer_shell;
mod niri_focus;
mod scene;
mod winit_shell;

use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use keyb_core::{Engine, PointerInput, TextEvent};
use vello::peniko::Color;
use vello::util::{RenderContext, RenderSurface};
use vello::{AaConfig, AaSupport, RenderParams, Renderer, RendererOptions, Scene};

/// Height of the top toolbar row inside the ribbon (logical px).
pub const TOOLBAR_H: f64 = 38.0;
/// Total height of the two-row header (toolbar + dedicated committed-text
/// strip, logical px).
pub const RIBBON_H: f64 = 80.0;
/// Origin line: pointer right of this fraction of the canvas zooms in,
/// left of it zooms out.
pub const ORIGIN_X_FRAC: f64 = 0.18;
/// Fallback width of the OSK column (logical px) for the layer-shell and X11
/// dock frontends, used when the output size is unknown. `KEYB_WIDTH`
/// overrides; otherwise the column is ~1/3 of the output width. The column is
/// always full height.
pub const OSK_W: u32 = 620;
/// Size of the collapsed handle/tab (logical px) shown on the screen edge when
/// the keyboard is collapsed. Clicking it brings the OSK back.
pub const HANDLE_W: u32 = 28;
pub const HANDLE_H: u32 = 110;

/// Byte cap for a captured context block (SPEC §6.8); the tail is kept, so
/// the most recent text always survives. The LLM worker applies its own
/// tighter token budget on top.
pub const CONTEXT_MAX_BYTES: usize = 16 * 1024;
/// How long the context preview panel stays up after a capture.
const CONTEXT_PREVIEW_SECS: f64 = 6.0;
/// How long a capture-failure or copy-failure message stays up.
const CONTEXT_ERROR_SECS: f64 = 5.0;
/// How long a toolbar action confirmation badge (copy/reset) stays up.
const NOTICE_SECS: f64 = 2.0;

struct ToolbarNotice {
    text: String,
    success: bool,
    highlight_copy: bool,
    until: Instant,
}

/// Screen edge the OSK column and collapsed handle anchor to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DockSide {
    Left,
    #[default]
    Right,
}

/// Action requested by `Core::handle_left_press` for the window shell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PressOutcome {
    None,
    Redraw,
    SetVisible(bool),
    SetDockSide(DockSide),
    AdjustWidth(i32),
    Quit,
}

/// The captured context block (SPEC §6.8) as the UI promised it to the model.
pub struct ContextState {
    /// Post-cap text handed to `Engine::set_context`.
    text: String,
    /// Display count, computed once at capture.
    chars: usize,
    /// The raw capture exceeded the byte cap; the panel notes the trim.
    trimmed: bool,
    /// Transient post-capture confirmation deadline.
    preview_until: Instant,
    /// Chip click pins the panel open; another click dismisses it.
    pinned: bool,
}

/// Receives committed-text changes once per frame, on the UI thread.
pub type TextSink = Box<dyn FnMut(TextEvent)>;

/// Parse `KEYB_WIDTH` if set to a valid logical pixel width.
pub(crate) fn parsed_keyb_width() -> Option<u32> {
    std::env::var("KEYB_WIDTH")
        .ok()
        .and_then(|s| s.parse().ok())
}

/// Width of the OSK column in logical px. `KEYB_WIDTH` (absolute px) wins;
/// otherwise 1/3 of the output width when known, falling back to `OSK_W`.
pub(crate) fn osk_width(output_w: Option<u32>) -> u32 {
    parsed_keyb_width()
        .or_else(|| output_w.map(|w| w / 3))
        .unwrap_or(OSK_W)
        .clamp(240, 3000)
}

/// Frame logic shared by both frontends: pointer mapping, engine stepping,
/// event draining, scene building.
pub(crate) struct Core {
    pub engine: Engine,
    pub fonts: font::FontAssets,
    pub scene: Scene,
    /// Hit-test cache for dynamic chrome targets (ctx chip, speed pill);
    /// frontends and `Core` read it.
    pub(crate) ribbon: scene::RibbonCache,
    pub cursor: (f64, f64),
    pub cursor_inside: bool,
    pub(crate) hover: Option<scene::HitTarget>,
    pub engaged: bool,
    /// Whether the user has steered at least once this session (hides the
    /// first-run onboarding hint card permanently once steering starts).
    pub has_steered: bool,
    /// Whether the in-canvas quick settings popover is open.
    pub settings_open: bool,
    /// Active screen edge anchor for layer-shell / X11 dock frontends.
    pub dock_side: DockSide,
    /// Whether the OSK is expanded. When false the engine is frozen and only
    /// the collapsed handle is drawn (SPEC §7.3: dismissible overlay).
    pub visible: bool,
    pub sink: TextSink,
    /// Lazily opened so startup still succeeds when clipboard access is
    /// unavailable. A successful handle is retained to preserve X11 ownership.
    clipboard: Option<arboard::Clipboard>,
    /// Active context block (SPEC §6.8), shown as a ribbon chip.
    context: Option<ContextState>,
    /// Transient error panel (`(title, detail, deadline)`), shared by context
    /// capture and clipboard copy failures.
    flash: Option<(&'static str, String, Instant)>,
    /// Transient toolbar confirmation badge (copy count, reset).
    notice: Option<ToolbarNotice>,
    last_frame: Instant,
}

impl Core {
    pub fn new(engine: Engine, sink: TextSink) -> Result<Self> {
        Ok(Core {
            engine,
            fonts: font::FontAssets::load_system()?,
            scene: Scene::new(),
            ribbon: scene::RibbonCache::default(),
            cursor: (0.0, 0.0),
            cursor_inside: false,
            hover: None,
            engaged: false,
            has_steered: false,
            settings_open: false,
            dock_side: DockSide::Right,
            visible: true,
            sink,
            clipboard: None,
            context: None,
            flash: None,
            notice: None,
            last_frame: Instant::now(),
        })
    }

    pub fn adjust_speed(&mut self, delta: f64) {
        adjust_engine_speed(&mut self.engine, delta);
    }

    /// Whether the UI should drive continuous vsync-paced redraws (active
    /// steering or in-flight partition animations).
    pub(crate) fn needs_continuous_redraw(&self) -> bool {
        self.visible && (self.engaged || self.engine.is_animating())
    }

    /// Update pointer position, refresh hover state, and return
    /// `(hover_changed, cursor_role)` so shells redraw only on hover
    /// transitions while idle and keep cursor shapes in sync.
    pub(crate) fn update_pointer(
        &mut self,
        lw: f64,
        pos: (f64, f64),
    ) -> (bool, scene::CursorRole) {
        self.cursor = pos;
        self.cursor_inside = true;
        let point = vello::kurbo::Point::new(pos.0, pos.1);
        let next_hover = if self.engaged {
            None
        } else {
            scene::hit_target_at(self.visible, lw, &self.ribbon, point)
        };
        let changed = self.hover != next_hover;
        self.hover = next_hover;
        let role = if self.engaged {
            scene::CursorRole::Crosshair
        } else {
            scene::cursor_role_at(self.visible, lw, &self.ribbon, point)
        };
        (changed, role)
    }

    /// Handle pointer leaving the surface: disengage steering and clear hover.
    /// Returns whether a redraw is needed.
    pub(crate) fn pointer_left(&mut self) -> bool {
        self.cursor_inside = false;
        let mut redraw = false;
        if self.engaged {
            self.engaged = false;
            redraw = true;
        }
        if self.hover.take().is_some() {
            redraw = true;
        }
        redraw
    }

    /// Unified primary-button click router shared by both window frontends.
    /// Clicking dead space in the ribbon header, status pill, or open settings
    /// popover never engages stray steering.
    pub(crate) fn handle_left_press(&mut self, lw: f64) -> PressOutcome {
        if !self.visible {
            self.hover = None;
            return PressOutcome::SetVisible(true);
        }
        let point = vello::kurbo::Point::new(self.cursor.0, self.cursor.1);
        match scene::hit_target_at(self.visible, lw, &self.ribbon, point) {
            Some(scene::HitTarget::ContextChip) => {
                self.settings_open = false;
                self.toggle_context_preview();
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::PrivacyBadge) => {
                self.engaged = false;
                self.settings_open = true;
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::Settings)) => {
                self.engaged = false;
                self.settings_open = !self.settings_open;
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::Collapse)) => {
                self.hover = None;
                self.settings_open = false;
                PressOutcome::SetVisible(false)
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::Reset)) => {
                self.settings_open = false;
                self.reset_with_notice();
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::Copy)) => {
                self.engaged = false;
                self.copy_with_feedback();
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::CaptureContext)) => {
                self.engaged = false;
                self.settings_open = false;
                self.capture_context();
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::Ribbon(scene::RibbonControl::Close)) => {
                self.engaged = false;
                PressOutcome::Quit
            }
            Some(scene::HitTarget::SpeedDown | scene::HitTarget::SettingsSpeedDown) => {
                self.engaged = false;
                self.adjust_speed(-0.5);
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::SpeedUp | scene::HitTarget::SettingsSpeedUp) => {
                self.engaged = false;
                self.adjust_speed(0.5);
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::SettingsToggleAdaptive) => {
                self.engaged = false;
                self.engine.params.adaptive_speed = !self.engine.params.adaptive_speed;
                if self.engine.params.adaptive_speed {
                    let floor = self.engine.params.min_bits_per_sec.clamp(1.0, 10.0);
                    let cap = self.engine.params.max_bits_per_sec.max(floor);
                    self.engine.params.max_bits_per_sec = cap;
                    self.engine.speed_bits = self.engine.speed_bits.clamp(floor, cap);
                }
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::SettingsToggleLearning) => {
                self.engaged = false;
                if let Some(enabled) = self.engine.learning_enabled() {
                    self.engine.set_learning_enabled(!enabled);
                }
                PressOutcome::Redraw
            }
            Some(scene::HitTarget::SettingsDock(side)) => {
                self.engaged = false;
                self.dock_side = side;
                PressOutcome::SetDockSide(side)
            }
            Some(scene::HitTarget::SettingsWidthDown) => {
                self.engaged = false;
                PressOutcome::AdjustWidth(-60)
            }
            Some(scene::HitTarget::SettingsWidthUp) => {
                self.engaged = false;
                PressOutcome::AdjustWidth(60)
            }
            Some(scene::HitTarget::Handle) => PressOutcome::SetVisible(true),
            None => {
                if self.settings_open {
                    // Clicking outside the popover dismisses it cleanly
                    // without engaging steering on that tap.
                    if scene::is_steering_point(&self.ribbon, point) {
                        self.settings_open = false;
                        return PressOutcome::Redraw;
                    }
                    return PressOutcome::None;
                }
                if scene::is_steering_point(&self.ribbon, point) {
                    self.engaged = true;
                    self.has_steered = true;
                    self.hover = None;
                    PressOutcome::Redraw
                } else {
                    PressOutcome::None
                }
            }
        }
    }

    /// Unified secondary-button click router: right-clicking the ctx chip
    /// clears the context block without resetting typed text.
    pub(crate) fn handle_right_press(&mut self) -> bool {
        if !self.visible {
            return false;
        }
        let point = vello::kurbo::Point::new(self.cursor.0, self.cursor.1);
        if scene::context_chip_hit(&self.ribbon, point) {
            self.clear_context();
            return true;
        }
        false
    }

    /// Reset the engine to its start state and drop any in-progress steering.
    /// Text already injected into the target app is left untouched (SPEC §7).
    /// The captured context block goes too: `Engine::reset` clears it on the
    /// LM side (SPEC §6.8), and the UI drops its display copy here.
    pub fn reset(&mut self) {
        self.engine.reset();
        self.context = None;
        self.flash = None;
        self.engaged = false;
    }

    fn reset_with_notice(&mut self) {
        self.reset();
        self.notice = Some(ToolbarNotice {
            text: "Reset".into(),
            success: false,
            highlight_copy: false,
            until: Instant::now() + Duration::from_secs_f64(1.4),
        });
    }

    /// Copy finalized text and show a clear confirmation badge (or surface
    /// clipboard errors in the error panel instead of failing silently).
    fn copy_with_feedback(&mut self) {
        let chars = self.engine.committed_text().chars().count();
        match self.copy_committed_text() {
            Ok(()) => {
                self.flash = None;
                let text = if chars == 0 {
                    "Nothing to copy".into()
                } else if self.fonts.has_glyph('\u{2713}') {
                    format!("\u{2713} Copied {chars}")
                } else {
                    format!("Copied {chars}")
                };
                self.notice = Some(ToolbarNotice {
                    text,
                    success: chars > 0,
                    highlight_copy: chars > 0,
                    until: Instant::now() + Duration::from_secs_f64(NOTICE_SECS),
                });
            }
            Err(error) => {
                eprintln!("keyb: could not copy text: {error:#}");
                self.notice = None;
                self.flash = Some((
                    "copy failed",
                    format!("{error:#}"),
                    Instant::now() + Duration::from_secs_f64(CONTEXT_ERROR_SECS),
                ));
            }
        }
    }

    /// Capture the primary selection (falling back to the clipboard) as the
    /// LLM's auxiliary context block (SPEC §6.8), and show the preview panel
    /// so the user can verify what the model will see.
    pub fn capture_context(&mut self) {
        match self.read_selection() {
            Ok(raw) => {
                let capped = cap_tail(&raw, CONTEXT_MAX_BYTES).to_string();
                self.engine.set_context(Some(&capped));
                dump_context(&capped);
                self.flash = None;
                self.context = Some(ContextState {
                    chars: capped.chars().count(),
                    trimmed: capped.len() < raw.len(),
                    text: capped,
                    preview_until: Instant::now() + Duration::from_secs_f64(CONTEXT_PREVIEW_SECS),
                    pinned: false,
                });
            }
            Err(error) => {
                self.flash = Some((
                    "context capture failed",
                    format!("{error:#}"),
                    Instant::now() + Duration::from_secs_f64(CONTEXT_ERROR_SECS),
                ));
            }
        }
    }

    /// Left-click on the ctx chip: pin the preview panel open or dismiss it.
    pub fn toggle_context_preview(&mut self) {
        if let Some(c) = &mut self.context {
            c.pinned = !c.pinned;
        }
    }

    /// Right-click on the ctx chip: drop the context block without touching
    /// zoom state or committed text.
    pub fn clear_context(&mut self) {
        if self.context.take().is_some() {
            self.engine.set_context(None);
        }
    }

    /// Read the text the user most likely means as context: the primary
    /// selection (mark text, click ⧉ — no copying step), falling back to the
    /// regular clipboard for compositors without primary selection and for
    /// Ctrl+C habits.
    fn read_selection(&mut self) -> Result<String> {
        if self.clipboard.is_none() {
            self.clipboard = Some(arboard::Clipboard::new().context("open system clipboard")?);
        }
        let result = read_selection_text(self.clipboard.as_mut().expect("initialized above"));
        if result.is_err() {
            // Reconnect on the next click rather than trusting a connection
            // that just failed (same discipline as copy_committed_text).
            self.clipboard = None;
        }
        result
    }

    /// Copy exactly the finalized text shown before the ribbon caret. Pending
    /// crosshair preview characters are deliberately excluded.
    pub fn copy_committed_text(&mut self) -> Result<()> {
        let text = self.engine.committed_text();
        if self.clipboard.is_none() {
            self.clipboard = Some(arboard::Clipboard::new().context("open system clipboard")?);
        }
        let result = self
            .clipboard
            .as_mut()
            .expect("clipboard was initialized above")
            .set_text(text);
        match result {
            Ok(()) => Ok(()),
            Err(error) => {
                // Reconnect on the next click rather than caching a stale X11
                // or Wayland connection after a transient failure.
                self.clipboard = None;
                Err(error).context("write committed text to system clipboard")
            }
        }
    }

    fn pointer_input(&self, width: f64, height: f64) -> PointerInput {
        let (px, py) = self.cursor;
        let canvas_h = (height - RIBBON_H).max(1.0);
        let x_origin = width * ORIGIN_X_FRAC;
        let dx = if px >= x_origin {
            (px - x_origin) / (width - x_origin).max(1.0)
        } else {
            (px - x_origin) / x_origin.max(1.0)
        };
        // Mild expansion around the center so edge targets stay reachable.
        let y_raw = (py - RIBBON_H) / canvas_h;
        let y = 0.5 + (y_raw - 0.5) * 1.15;
        PointerInput {
            dx: dx.clamp(-1.0, 1.0),
            y: y.clamp(-0.15, 1.15),
            engaged: self.engaged,
        }
    }

    /// Step the engine and rebuild the scene for a `lw` x `lh` logical-px
    /// canvas at `scale`. Committed-text changes flow into the sink here.
    pub fn tick(&mut self, lw: f64, lh: f64, scale: f64) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64().clamp(0.0, 0.05);
        self.last_frame = now;

        self.scene.reset();
        if !self.visible {
            // Frozen: no engine step, no commits — just the collapsed handle.
            self.ribbon.clear_interactive();
            let hovered = self.hover == Some(scene::HitTarget::Handle);
            scene::build_handle(
                &mut self.scene,
                &self.fonts,
                lw,
                lh,
                scale,
                self.dock_side,
                hovered,
            );
            return;
        }

        let input = self.pointer_input(lw, lh);
        self.engine.set_viewport_px(lh - RIBBON_H);
        self.engine.step(input, dt);
        for ev in self.engine.drain_text_events() {
            (self.sink)(ev);
        }

        let chrome = scene::ChromeView {
            ctx: context_view(&self.context, &self.flash, self.engaged),
            notice: notice_view(&self.notice, now),
            hover: if self.engaged { None } else { self.hover },
            settings_open: self.settings_open,
            show_onboarding: !self.has_steered,
            dock_side: self.dock_side,
            column_width_px: lw.round().max(1.0) as u32,
        };
        scene::build(
            &mut self.scene,
            &mut self.ribbon,
            &self.engine,
            &self.fonts,
            (lw, lh, scale),
            input,
            self.cursor,
            chrome,
        );
    }
}

fn notice_view<'a>(notice: &'a Option<ToolbarNotice>, now: Instant) -> Option<scene::NoticeView<'a>> {
    let n = notice.as_ref()?;
    (now < n.until).then_some(scene::NoticeView {
        text: n.text.as_str(),
        success: n.success,
        highlight_copy: n.highlight_copy,
    })
}

/// Adjust the engine's speed (and adaptive speed cap when auto speed control
/// is enabled). Keeps `max_bits_per_sec >= min_bits_per_sec` so jitter cuts
/// never speed the user up above the cap.
fn adjust_engine_speed(engine: &mut Engine, delta: f64) {
    if engine.params.adaptive_speed {
        let floor = engine.params.min_bits_per_sec.clamp(1.0, 10.0);
        engine.params.max_bits_per_sec =
            (engine.params.max_bits_per_sec + delta).clamp(floor, 10.0);
        engine.speed_bits =
            (engine.speed_bits + delta).clamp(floor, engine.params.max_bits_per_sec);
    } else {
        engine.speed_bits = (engine.speed_bits + delta).clamp(1.0, 10.0);
    }
}

/// What the scene needs to draw the context UI this frame: the chip while
/// a block is active, plus the panel while transiently or pinned visible.
/// The transient confirmation hides while steering; the pinned panel and
/// error flash stay. A free function over disjoint fields, so `tick` can
/// borrow the scene and ribbon mutably at the same time.
fn context_view<'a>(
    context: &'a Option<ContextState>,
    flash: &'a Option<(&'static str, String, Instant)>,
    engaged: bool,
) -> scene::CtxView<'a> {
    let now = Instant::now();
    if let Some((title, msg, until)) = flash {
        if now < *until {
            return scene::CtxView {
                chip: context.as_ref().map(|c| c.chars),
                panel: Some(scene::PanelView {
                    title: (*title).into(),
                    body: msg.as_str(),
                    error: true,
                }),
            };
        }
    }
    let panel = context.as_ref().and_then(|c| {
        let transient = now < c.preview_until && !engaged;
        (c.pinned || transient).then(|| scene::PanelView {
            title: if c.trimmed {
                format!("context — {} chars (tail of a longer capture)", c.chars)
            } else {
                format!("context — {} chars", c.chars)
            },
            body: c.text.as_str(),
            error: false,
        })
    });
    scene::CtxView {
        chip: context.as_ref().map(|c| c.chars),
        panel,
    }
}

/// Keep the last `max` bytes of `text`, on a char boundary: recent context
/// matters more than the beginning of a capture.
fn cap_tail(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut start = text.len() - max;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

fn read_selection_text(cb: &mut arboard::Clipboard) -> Result<String> {
    use arboard::{GetExtLinux, LinuxClipboardKind};
    let primary = cb.get().clipboard(LinuxClipboardKind::Primary).text();
    let text = match primary {
        Ok(t) if !t.trim().is_empty() => t,
        _ => {
            let t = cb.get_text().context("read selection or clipboard")?;
            if t.trim().is_empty() {
                anyhow::bail!("nothing selected, and the clipboard is empty");
            }
            t
        }
    };
    Ok(text)
}

fn context_dump_path(
    xdg: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    xdg.map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            home.map(std::path::PathBuf::from)
                .filter(|p| p.is_absolute())
                .map(|p| p.join(".local/state"))
        })
        .map(|d| d.join("keyb/last_context.txt"))
}

/// Debug/verification dump of the exact bytes promised to the model:
/// `$XDG_STATE_HOME/keyb/last_context.txt` (SPEC §6.8). A few KB written on
/// a deliberate click — infrequent enough to stay on the UI thread.
fn dump_context(text: &str) {
    let Some(path) =
        context_dump_path(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME"))
    else {
        return;
    };
    if let Some(dir) = path.parent() {
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }
    }
    let _ = std::fs::write(path, text);
}

/// One vello render context + per-device renderers, shared by frontends.
pub(crate) struct Gpu {
    pub context: RenderContext,
    /// Renderer pipelines are surface-format-specific. A migrated layer may
    /// keep the same device while selecting a different format.
    renderers: Vec<Option<(vello::wgpu::TextureFormat, Renderer)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RenderOutcome {
    Presented,
    Retry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurfaceErrorAction {
    Retry,
    Reconfigure,
    Fatal,
}

fn surface_error_action(error: &vello::wgpu::SurfaceError) -> SurfaceErrorAction {
    match error {
        vello::wgpu::SurfaceError::Timeout => SurfaceErrorAction::Retry,
        vello::wgpu::SurfaceError::Outdated | vello::wgpu::SurfaceError::Lost => {
            SurfaceErrorAction::Reconfigure
        }
        vello::wgpu::SurfaceError::OutOfMemory => SurfaceErrorAction::Fatal,
    }
}

impl Gpu {
    pub fn new() -> Self {
        Gpu {
            context: RenderContext::new(),
            renderers: Vec::new(),
        }
    }

    pub fn ensure_renderer(
        &mut self,
        dev_id: usize,
        format: vello::wgpu::TextureFormat,
    ) -> Result<()> {
        self.renderers
            .resize_with(self.context.devices.len().max(dev_id + 1), || None);
        let format_changed = self.renderers[dev_id]
            .as_ref()
            .is_some_and(|(configured_format, _)| *configured_format != format);
        if self.renderers[dev_id].is_none() || format_changed {
            let renderer = Renderer::new(
                &self.context.devices[dev_id].device,
                RendererOptions {
                    surface_format: Some(format),
                    use_cpu: false,
                    antialiasing_support: AaSupport::area_only(),
                    num_init_threads: None,
                },
            )
            .context("create vello renderer")?;
            self.renderers[dev_id] = Some((format, renderer));
        }
        Ok(())
    }

    /// Render `scene` to the current surface texture. Transient acquisition
    /// failures are returned as `Retry`; lost/outdated surfaces are
    /// reconfigured first. Pipeline and memory failures remain explicit.
    pub fn render(
        &mut self,
        surface: &mut RenderSurface<'_>,
        scene: &Scene,
        w: u32,
        h: u32,
    ) -> Result<RenderOutcome> {
        let surface_texture = match surface.surface.get_current_texture() {
            Ok(t) => t,
            Err(error) => match surface_error_action(&error) {
                SurfaceErrorAction::Retry => return Ok(RenderOutcome::Retry),
                SurfaceErrorAction::Reconfigure => {
                    self.context.resize_surface(surface, w.max(1), h.max(1));
                    return Ok(RenderOutcome::Retry);
                }
                SurfaceErrorAction::Fatal => {
                    return Err(anyhow::Error::new(error).context("acquire render surface"));
                }
            },
        };
        let device_handle = &self.context.devices[surface.dev_id];
        self.renderers
            .get_mut(surface.dev_id)
            .and_then(Option::as_mut)
            .map(|(_, renderer)| renderer)
            .context("renderer was not initialized for the surface device")?
            .render_to_surface(
                &device_handle.device,
                &device_handle.queue,
                scene,
                &surface_texture,
                &RenderParams {
                    base_color: Color::from_rgb8(0x10, 0x12, 0x1B),
                    width: w,
                    height: h,
                    antialiasing_method: AaConfig::Area,
                },
            )
            .context("render vello scene")?;
        surface_texture.present();
        Ok(RenderOutcome::Presented)
    }
}

#[cfg(test)]
mod context_tests {
    use super::{cap_tail, context_dump_path, context_view, ContextState, CONTEXT_MAX_BYTES};
    use std::ffi::OsString;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    #[test]
    fn context_dump_path_ignores_empty_and_relative_xdg_dirs() {
        let path = |xdg: Option<&str>, home: Option<&str>| {
            context_dump_path(xdg.map(OsString::from), home.map(OsString::from))
        };
        assert_eq!(
            path(Some("/state"), Some("/home/u")),
            Some(PathBuf::from("/state/keyb/last_context.txt"))
        );
        for xdg in [None, Some(""), Some("rel")] {
            assert_eq!(
                path(xdg, Some("/home/u")),
                Some(PathBuf::from("/home/u/.local/state/keyb/last_context.txt"))
            );
        }
        assert_eq!(path(Some(""), Some("rel")), None);
        assert_eq!(path(None, None), None);
    }

    #[test]
    fn adaptive_speed_adjustment_never_drops_cap_below_floor() {
        let alphabet = keyb_core::Alphabet::english_v1();
        let n = alphabet.len();
        let params = keyb_core::EngineParams {
            adaptive_speed: true,
            ..Default::default()
        };
        let mut engine =
            keyb_core::Engine::new(alphabet, Box::new(keyb_core::lm::UniformModel(n)), params);
        super::adjust_engine_speed(&mut engine, -10.0);
        assert!(
            engine.params.max_bits_per_sec >= engine.params.min_bits_per_sec,
            "cap {} fell below floor {}",
            engine.params.max_bits_per_sec,
            engine.params.min_bits_per_sec
        );
        assert!(
            engine.speed_bits >= engine.params.min_bits_per_sec
                && engine.speed_bits <= engine.params.max_bits_per_sec
        );
    }

    #[test]
    fn cap_tail_keeps_recent_bytes_on_a_char_boundary() {
        assert_eq!(cap_tail("hello", 16), "hello");
        assert_eq!(cap_tail("abcdefgh", 8), "abcdefgh");
        assert_eq!(cap_tail("abcdefgh", 4), "efgh");
        // "aé" is 1 + 2 bytes; max=2 lands on the start of é.
        assert_eq!(cap_tail("aé", 2), "é");
        // max=1 cannot fit é, so the slice is empty rather than a partial char.
        assert_eq!(cap_tail("aé", 1), "");
        let long = "x".repeat(CONTEXT_MAX_BYTES + 10);
        let kept = cap_tail(&long, CONTEXT_MAX_BYTES);
        assert_eq!(kept.len(), CONTEXT_MAX_BYTES);
        assert!(long.ends_with(kept));
    }

    fn sample(text: &str, trimmed: bool, preview_until: Instant, pinned: bool) -> ContextState {
        ContextState {
            chars: text.chars().count(),
            trimmed,
            text: text.to_string(),
            preview_until,
            pinned,
        }
    }

    #[test]
    fn context_view_hides_everything_when_idle() {
        let v = context_view(&None, &None, false);
        assert!(v.chip.is_none());
        assert!(v.panel.is_none());
    }

    #[test]
    fn context_view_flash_wins_while_live() {
        let context = Some(sample(
            "hello",
            false,
            Instant::now() + Duration::from_secs(10),
            false,
        ));
        let flash = Some((
            "context capture failed",
            "boom".into(),
            Instant::now() + Duration::from_secs(5),
        ));
        let v = context_view(&context, &flash, false);
        assert_eq!(v.chip, Some(5));
        let panel = v.panel.expect("error panel");
        assert!(panel.error);
        assert_eq!(panel.body, "boom");
        assert!(panel.title.contains("failed"));
    }

    #[test]
    fn context_view_expired_flash_falls_through_to_preview() {
        let context = Some(sample(
            "hello",
            false,
            Instant::now() + Duration::from_secs(10),
            false,
        ));
        let flash = Some((
            "context capture failed",
            "boom".into(),
            Instant::now() - Duration::from_secs(1),
        ));
        let v = context_view(&context, &flash, false);
        let panel = v.panel.expect("preview");
        assert!(!panel.error);
        assert_eq!(panel.body, "hello");
        assert!(panel.title.contains("5 chars"));
    }

    #[test]
    fn context_view_transient_hides_while_steering() {
        let context = Some(sample(
            "hello",
            false,
            Instant::now() + Duration::from_secs(10),
            false,
        ));
        let v = context_view(&context, &None, true);
        assert_eq!(v.chip, Some(5));
        assert!(v.panel.is_none(), "steering hides the confirmation");
    }

    #[test]
    fn context_view_pinned_survives_steering_and_expiry() {
        let context = Some(sample(
            "hello",
            true,
            Instant::now() - Duration::from_secs(1),
            true,
        ));
        let v = context_view(&context, &None, true);
        assert_eq!(v.chip, Some(5));
        let panel = v.panel.expect("pinned");
        assert!(!panel.error);
        assert!(panel.title.contains("tail"));
        assert_eq!(panel.body, "hello");
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::{surface_error_action, SurfaceErrorAction};
    use vello::wgpu::SurfaceError;

    #[test]
    fn surface_errors_have_explicit_recovery_actions() {
        assert_eq!(
            surface_error_action(&SurfaceError::Timeout),
            SurfaceErrorAction::Retry
        );
        assert_eq!(
            surface_error_action(&SurfaceError::Outdated),
            SurfaceErrorAction::Reconfigure
        );
        assert_eq!(
            surface_error_action(&SurfaceError::Lost),
            SurfaceErrorAction::Reconfigure
        );
        assert_eq!(
            surface_error_action(&SurfaceError::OutOfMemory),
            SurfaceErrorAction::Fatal
        );
    }
}

/// Which window frontend to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shell {
    /// Wayland layer-shell overlay (never takes keyboard focus).
    Layer,
    /// X11 override-redirect dock strip.
    X11Osk,
    /// Ordinary window (development).
    Window,
}

fn pick_shell() -> Shell {
    match std::env::var("KEYB_SHELL").ok().as_deref() {
        Some("layer") => Shell::Layer,
        Some("x11") => Shell::X11Osk,
        Some("window") => Shell::Window,
        Some(other) => {
            eprintln!("keyb: unknown KEYB_SHELL={other}, using auto");
            pick_shell_auto()
        }
        None => pick_shell_auto(),
    }
}

fn pick_shell_auto() -> Shell {
    if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        Shell::Layer
    } else if std::env::var_os("DISPLAY").is_some() {
        Shell::X11Osk
    } else {
        Shell::Window
    }
}

/// Run the UI until it exits. Takes ownership of the engine; `sink` receives
/// every committed-text change (SPEC §8).
pub fn run(engine: Engine, sink: TextSink) -> Result<()> {
    let core = Core::new(engine, sink)?;
    match pick_shell() {
        Shell::Layer => match layer_shell::run(core) {
            Ok(()) => Ok(()),
            Err(boxed) => {
                let (core, e) = *boxed;
                eprintln!("keyb: layer shell failed ({e:#}); falling back to a window");
                winit_shell::run(core, false)
            }
        },
        Shell::X11Osk => winit_shell::run(core, true),
        Shell::Window => winit_shell::run(core, false),
    }
}
