//! winit frontend: a plain window for development, or an X11
//! override-redirect dock column for OSK use (SPEC §7.3).
//!
//! Override-redirect makes the window unmanaged: the WM never gives it
//! keyboard focus, so clicks steer keyb while keystrokes keep flowing to the
//! target app — the X11 analogue of layer-shell `keyboard_interactivity:
//! none`. `_NET_WM_WINDOW_TYPE_DOCK` keeps compositing WMs from shadowing or
//! animating it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{CursorIcon, Window, WindowId};

use crate::scene::{CursorRole, MIN_CANVAS_W};
use crate::{osk_width, Core, DockSide, Gpu, PressOutcome, HANDLE_H, HANDLE_W, RIBBON_H};

fn cursor_icon(role: CursorRole) -> CursorIcon {
    match role {
        CursorRole::Default => CursorIcon::Default,
        CursorRole::Pointer => CursorIcon::Pointer,
        CursorRole::Crosshair => CursorIcon::Crosshair,
    }
}

/// Idle poll interval while expanded and disengaged so async LM upgrades and
/// transient previews still land without spinning at 100% CPU/GPU.
const IDLE_POLL: Duration = Duration::from_millis(50);

struct RenderState {
    surface: vello::util::RenderSurface<'static>,
    window: Arc<Window>,
}

fn clamp_osk_width(width: u32, monitor_width: u32, scale: f64) -> u32 {
    let min_width = ((MIN_CANVAS_W * scale).ceil() as u32).min(monitor_width);
    width.clamp(min_width, monitor_width)
}

/// Physical X11 window bounds for the logical-size handle, anchored at the
/// docked edge of the expanded column, centered vertically like the layer
/// shell. Nonzero monitor origins are preserved.
fn handle_geometry(
    pos: PhysicalPosition<i32>,
    size: PhysicalSize<u32>,
    scale: f64,
    dock_side: DockSide,
) -> (PhysicalPosition<i32>, PhysicalSize<u32>) {
    let desired: PhysicalSize<u32> =
        LogicalSize::new(HANDLE_W as f64, HANDLE_H as f64).to_physical(scale);
    let handle = PhysicalSize::new(
        desired.width.min(size.width),
        desired.height.min(size.height),
    );
    let x = match dock_side {
        DockSide::Right => pos.x.saturating_add((size.width - handle.width) as i32),
        DockSide::Left => pos.x,
    };
    (
        PhysicalPosition::new(
            x,
            pos.y
                .saturating_add(((size.height - handle.height) / 2) as i32),
        ),
        handle,
    )
}

struct App {
    core: Core,
    gpu: Gpu,
    state: Option<RenderState>,
    error: Option<anyhow::Error>,
    /// Borderless right-edge override-redirect strip instead of a
    /// normal window.
    osk: bool,
    /// Expanded bounds saved before shrinking the X11 dock to its handle.
    expanded_bounds: Option<(PhysicalPosition<i32>, PhysicalSize<u32>)>,
    /// Immediate redraw pending from input/resize/visibility changes.
    dirty: bool,
    /// Next idle wakeup while expanded and disengaged.
    idle_poll_at: Option<Instant>,
    cursor_role: Option<CursorRole>,
}

impl App {
    fn frame(&mut self) -> Result<()> {
        let Some(state) = &mut self.state else {
            return Ok(());
        };
        let size = state.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        self.dirty = false;
        let scale = state.window.scale_factor();
        self.core
            .tick(size.width as f64 / scale, size.height as f64 / scale, scale);
        self.gpu.render(
            &mut state.surface,
            &self.core.scene,
            size.width,
            size.height,
        )?;
        if self.core.needs_continuous_redraw() {
            self.idle_poll_at = None;
        } else if self.core.visible {
            self.idle_poll_at = Some(Instant::now() + IDLE_POLL);
        } else {
            self.idle_poll_at = None;
        }
        Ok(())
    }

    fn resume(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let window = Arc::new(
            event_loop
                .create_window(self.window_attributes(event_loop))
                .context("create window")?,
        );
        let size = window.inner_size();
        let surface = pollster::block_on(self.gpu.context.create_surface(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            vello::wgpu::PresentMode::AutoVsync,
        ))
        .context("create render surface")?;
        self.gpu
            .ensure_renderer(surface.dev_id, surface.format)
            .context("initialize renderer")?;
        self.state = Some(RenderState { surface, window });
        self.dirty = true;
        Ok(())
    }

    fn fail(&mut self, event_loop: &ActiveEventLoop, error: anyhow::Error) {
        self.core.engaged = false;
        self.error = Some(error);
        event_loop.exit();
    }

    fn set_visible(&mut self, visible: bool) {
        if self.core.visible == visible {
            return;
        }
        if self.osk {
            let Some(state) = &self.state else { return };
            if visible {
                if let Some((pos, size)) = self.expanded_bounds.take() {
                    state.window.set_outer_position(pos);
                    let _ = state.window.request_inner_size(size);
                }
            } else {
                let pos = match state.window.outer_position() {
                    Ok(pos) => pos,
                    Err(error) => {
                        eprintln!("keyb: could not read X11 OSK position: {error}");
                        return;
                    }
                };
                let size = state.window.inner_size();
                let (handle_pos, handle_size) = handle_geometry(
                    pos,
                    size,
                    state.window.scale_factor(),
                    self.core.dock_side,
                );
                self.expanded_bounds = Some((pos, size));
                let _ = state.window.request_inner_size(handle_size);
                state.window.set_outer_position(handle_pos);
            }
        }
        self.core.visible = visible;
        self.core.engaged = false;
        self.core.hover = None;
        self.cursor_role = None;
        if !visible {
            self.core.ribbon.clear_interactive();
            self.idle_poll_at = None;
        }
        self.dirty = true;
    }

    fn apply_dock_and_width(&mut self, width_delta_logical: i32) {
        let Some(state) = &self.state else { return };
        let scale = state.window.scale_factor();
        let size = state.window.inner_size();
        let cur_lw = (size.width as f64 / scale).round() as i32;
        if self.osk {
            let monitor = state.window.current_monitor();
            let (mpos, msize) = monitor
                .map(|m| (m.position(), m.size()))
                .unwrap_or((PhysicalPosition::new(0, 0), PhysicalSize::new(1920, 1080)));
            let max_lw = ((msize.width as f64 / scale) * 0.75).max(300.0) as i32;
            let next_lw = (cur_lw + width_delta_logical).clamp(260, max_lw);
            let next_pw = clamp_osk_width((next_lw as f64 * scale).round() as u32, msize.width, scale);
            let next_x = match self.core.dock_side {
                DockSide::Left => mpos.x,
                DockSide::Right => mpos.x + msize.width.saturating_sub(next_pw) as i32,
            };
            let _ = state
                .window
                .request_inner_size(PhysicalSize::new(next_pw, size.height));
            state
                .window
                .set_outer_position(PhysicalPosition::new(next_x, mpos.y));
        } else if width_delta_logical != 0 {
            let next_lw = (cur_lw + width_delta_logical).clamp(260, 1800) as f64;
            let _ = state
                .window
                .request_inner_size(LogicalSize::new(next_lw, size.height as f64 / scale));
        }
        self.dirty = true;
    }

    fn apply_cursor(&mut self, role: CursorRole) {
        if self.cursor_role == Some(role) {
            return;
        }
        self.cursor_role = Some(role);
        if let Some(state) = &self.state {
            state.window.set_cursor(cursor_icon(role));
        }
    }

    /// Left-button press: route via `Core` so behavior matches layer-shell
    /// exactly.
    fn press(&mut self, event_loop: &ActiveEventLoop) {
        let lw = match &self.state {
            Some(state) => state.window.inner_size().width as f64 / state.window.scale_factor(),
            None => return,
        };
        match self.core.handle_left_press(lw) {
            PressOutcome::None => {}
            PressOutcome::Redraw => {
                self.dirty = true;
                let (_, role) = self.core.update_pointer(lw, self.core.cursor);
                self.apply_cursor(role);
            }
            PressOutcome::SetVisible(vis) => self.set_visible(vis),
            PressOutcome::SetDockSide(_) => self.apply_dock_and_width(0),
            PressOutcome::AdjustWidth(delta) => self.apply_dock_and_width(delta),
            PressOutcome::Quit => event_loop.exit(),
        }
    }

    /// Right-button press: clears the context block when the ctx chip is hit
    /// (SPEC §6.8); anywhere else it does nothing.
    fn right_press(&mut self) {
        if self.core.handle_right_press() {
            self.dirty = true;
        }
    }

    fn window_attributes(&self, event_loop: &ActiveEventLoop) -> winit::window::WindowAttributes {
        let attrs = Window::default_attributes().with_title("keyb");
        if !self.osk {
            return attrs
                .with_inner_size(LogicalSize::new(1200.0, 800.0))
                .with_min_inner_size(LogicalSize::new(MIN_CANVAS_W, RIBBON_H));
        }
        // Full-height column on the right edge of the primary monitor.
        let monitor = event_loop
            .primary_monitor()
            .or_else(|| event_loop.available_monitors().next());
        let (msize, mpos, mscale) = monitor
            .map(|m| (m.size(), m.position(), m.scale_factor()))
            .unwrap_or((
                PhysicalSize::new(1920, 1080),
                PhysicalPosition::new(0, 0),
                1.0,
            ));
        // KEYB_WIDTH is logical px; otherwise 1/3 of the monitor. Widths here
        // are physical, so scale the env override and pass the physical monitor
        // width to `osk_width` for the 1/3 default.
        let w = std::env::var("KEYB_WIDTH")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map(|lw| (lw * mscale) as u32)
            .unwrap_or_else(|| osk_width(Some(msize.width)));
        // Keep all four ribbon controls independently clickable even when a
        // smaller KEYB_WIDTH was requested.
        let w = clamp_osk_width(w, msize.width, mscale);
        let attrs = attrs
            .with_inner_size(PhysicalSize::new(w, msize.height))
            .with_position(PhysicalPosition::new(
                mpos.x + msize.width.saturating_sub(w) as i32,
                mpos.y,
            ))
            .with_decorations(false)
            .with_resizable(false);
        #[cfg(all(unix, not(target_os = "macos")))]
        let attrs = {
            use winit::platform::x11::{WindowAttributesExtX11, WindowType};
            attrs
                .with_override_redirect(true)
                .with_x11_window_type(vec![WindowType::Dock])
        };
        attrs
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() || self.error.is_some() {
            return;
        }
        if let Err(error) = self.resume(event_loop) {
            self.fail(event_loop, error);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(state) = &mut self.state {
                    self.gpu.context.resize_surface(
                        &mut state.surface,
                        size.width.max(1),
                        size.height.max(1),
                    );
                    self.dirty = true;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let geom = self.state.as_ref().map(|s| {
                    let scale = s.window.scale_factor();
                    (
                        s.window.inner_size().width as f64 / scale,
                        (position.x / scale, position.y / scale),
                    )
                });
                if let Some((lw, pos)) = geom {
                    let (hover_changed, role) = self.core.update_pointer(lw, pos);
                    if hover_changed {
                        self.dirty = true;
                    }
                    self.apply_cursor(role);
                }
            }
            WindowEvent::CursorLeft { .. } => {
                // No pointer capture yet: a drag that escapes the window
                // would otherwise stay engaged forever.
                self.cursor_role = None;
                if self.core.pointer_left() {
                    self.dirty = true;
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Left => {
                    if state == ElementState::Pressed {
                        self.press(event_loop);
                    } else if self.core.engaged {
                        self.core.engaged = false;
                        self.dirty = true;
                        let lw = self
                            .state
                            .as_ref()
                            .map(|s| s.window.inner_size().width as f64 / s.window.scale_factor());
                        if let Some(lw) = lw {
                            let (_, role) = self.core.update_pointer(lw, self.core.cursor);
                            self.apply_cursor(role);
                        }
                    }
                }
                MouseButton::Right if state == ElementState::Pressed => self.right_press(),
                _ => {}
            },
            WindowEvent::MouseWheel { delta, .. } => {
                if self.core.visible {
                    let lines = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y as f64,
                        MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                    };
                    self.core.adjust_speed(0.25 * lines);
                    self.dirty = true;
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed {
                    match event.logical_key {
                        Key::Named(NamedKey::Escape) => event_loop.exit(),
                        Key::Character(ref c) if (c == "+" || c == "=") && self.core.visible => {
                            self.core.adjust_speed(0.5);
                            self.dirty = true;
                        }
                        Key::Character(ref c) if c == "-" && self.core.visible => {
                            self.core.adjust_speed(-0.5);
                            self.dirty = true;
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.frame() {
                    self.fail(event_loop, error);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(state) = &self.state else {
            return;
        };
        if self.dirty || self.core.needs_continuous_redraw() {
            event_loop.set_control_flow(ControlFlow::Poll);
            state.window.request_redraw();
        } else if let Some(deadline) = self.idle_poll_at {
            if Instant::now() >= deadline {
                event_loop.set_control_flow(ControlFlow::Poll);
                state.window.request_redraw();
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
            }
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

/// Run under winit until the window closes. `osk` selects the
/// override-redirect dock strip (X11 targets).
pub fn run(core: Core, osk: bool) -> Result<()> {
    let event_loop = if osk {
        // The OSK strip is X11-only behavior; force the X11 backend even
        // when a Wayland display is also reachable (KEYB_SHELL=x11).
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            use winit::platform::x11::EventLoopBuilderExtX11;
            EventLoop::builder().with_x11().build()?
        }
        #[cfg(any(not(unix), target_os = "macos"))]
        EventLoop::new()?
    } else {
        EventLoop::new()?
    };
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App {
        core,
        gpu: Gpu::new(),
        state: None,
        error: None,
        osk,
        expanded_bounds: None,
        dirty: true,
        idle_poll_at: None,
        cursor_role: None,
    };
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_osk_width, handle_geometry};
    use crate::DockSide;
    use winit::dpi::{PhysicalPosition, PhysicalSize};

    #[test]
    fn osk_width_preserves_distinct_toolbar_controls() {
        assert_eq!(clamp_osk_width(100, 1920, 1.0), 220);
        assert_eq!(clamp_osk_width(100, 3840, 2.0), 440);
        assert_eq!(clamp_osk_width(100, 80, 1.0), 80);
    }

    #[test]
    fn handle_is_scaled_and_edge_centered() {
        assert_eq!(
            handle_geometry(
                PhysicalPosition::new(100, 50),
                PhysicalSize::new(400, 1000),
                1.0,
                DockSide::Right,
            ),
            (PhysicalPosition::new(472, 495), PhysicalSize::new(28, 110))
        );
        assert_eq!(
            handle_geometry(
                PhysicalPosition::new(100, 50),
                PhysicalSize::new(400, 1000),
                1.0,
                DockSide::Left,
            ),
            (PhysicalPosition::new(100, 495), PhysicalSize::new(28, 110))
        );
        assert_eq!(
            handle_geometry(
                PhysicalPosition::new(-1500, -300),
                PhysicalSize::new(600, 900),
                2.0,
                DockSide::Right,
            ),
            (PhysicalPosition::new(-956, 40), PhysicalSize::new(56, 220))
        );
    }

    #[test]
    fn handle_never_extends_past_small_window() {
        assert_eq!(
            handle_geometry(
                PhysicalPosition::new(10, 20),
                PhysicalSize::new(20, 80),
                1.0,
                DockSide::Right,
            ),
            (PhysicalPosition::new(10, 20), PhysicalSize::new(20, 80))
        );
    }
}
