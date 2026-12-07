//! Non-blocking model provisioning wrapper: lets the keyboard window open
//! immediately on the built-in PPM model while the default GGUF downloads
//! and/or loads in the background, then hot-swaps to the LLM seamlessly.

use crossbeam_channel::{unbounded, Receiver, Sender};
use keyb_core::{Alphabet, LanguageModel, ModelStatus};
use keyb_lm_llama::{LlamaConfig, LlamaLm};
use keyb_lm_ppm::PpmModel;

use crate::model_download::{self, DownloadStatus};

/// Messages sent from the background provisioning thread to [`AsyncProvisionedLm`].
pub enum ProvisionMsg {
    Status(ModelStatus),
    Ready(Box<dyn LanguageModel>),
    Failed,
}

/// A [`LanguageModel`] that serves predictions immediately from a fallback PPM
/// model while a background thread downloads and initializes the LLM. Once the
/// LLM arrives, `poll_upgrades` hot-swaps it in, replays any session learning
/// and auxiliary context block collected during startup, and signals the engine
/// via `take_model_upgraded` to refresh visible boxes smoothly.
pub struct AsyncProvisionedLm {
    active: Box<dyn LanguageModel>,
    rx: Option<Receiver<ProvisionMsg>>,
    loading_status: Option<ModelStatus>,
    upgraded: bool,
    /// Reversible session learning history collected before the LLM swapped in,
    /// so the LLM's internal PPM smoother stays in sync if the user typed
    /// while waiting.
    learn_history: Vec<(Vec<u8>, u8)>,
    /// Active auxiliary context block captured before the LLM swapped in.
    pending_context: Option<String>,
    /// Most recent frame hint so the newly loaded LLM can speculate immediately.
    last_hint: Option<Vec<u8>>,
}

impl AsyncProvisionedLm {
    /// Start serving immediately on `PpmModel::seeded(alphabet)` and spawn a
    /// background thread to download (if needed) and load `LlamaLm`.
    pub fn spawn(
        alphabet: &Alphabet,
        cfg: LlamaConfig,
        managed_default: bool,
        allow_download: bool,
    ) -> Self {
        let fallback: Box<dyn LanguageModel> = Box::new(PpmModel::seeded(alphabet));
        let (tx, rx) = unbounded::<ProvisionMsg>();
        let initial_detail = if managed_default && allow_download && !cfg.model_path.exists() {
            "Downloading LLM".to_string()
        } else {
            "Loading LLM".to_string()
        };
        let initial_status = ModelStatus::Loading {
            detail: initial_detail,
            progress: None,
        };
        let bg_alphabet = alphabet.clone();
        let spawn_result = std::thread::Builder::new()
            .name("keyb-model-init".into())
            .spawn(move || {
                provision_worker(bg_alphabet, cfg, managed_default, allow_download, tx);
            });
        match spawn_result {
            Ok(_) => Self::from_channel(fallback, rx, initial_status),
            Err(error) => {
                eprintln!("keyb: could not spawn model loader ({error}) — running on PPM only");
                AsyncProvisionedLm {
                    active: fallback,
                    rx: None,
                    loading_status: None,
                    upgraded: false,
                    learn_history: Vec::new(),
                    pending_context: None,
                    last_hint: None,
                }
            }
        }
    }

    fn from_channel(
        fallback: Box<dyn LanguageModel>,
        rx: Receiver<ProvisionMsg>,
        initial_status: ModelStatus,
    ) -> Self {
        AsyncProvisionedLm {
            active: fallback,
            rx: Some(rx),
            loading_status: Some(initial_status),
            upgraded: false,
            learn_history: Vec::new(),
            pending_context: None,
            last_hint: None,
        }
    }

    fn drain_provisioning(&mut self) {
        let Some(rx) = self.rx.take() else {
            return;
        };
        loop {
            match rx.try_recv() {
                Ok(ProvisionMsg::Status(status)) => {
                    self.loading_status = Some(status);
                }
                Ok(ProvisionMsg::Ready(mut llm)) => {
                    for (ctx, sym) in self.learn_history.drain(..) {
                        llm.learn(&ctx, sym);
                    }
                    if let Some(ctx) = self.pending_context.as_deref() {
                        llm.set_context(Some(ctx));
                    }
                    if let Some(hint) = self.last_hint.as_deref() {
                        llm.frame_hint(hint);
                    }
                    self.active = llm;
                    self.loading_status = None;
                    self.upgraded = true;
                    return;
                }
                Ok(ProvisionMsg::Failed) => {
                    self.loading_status = None;
                    self.learn_history.clear();
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Empty) => {
                    self.rx = Some(rx);
                    return;
                }
                Err(crossbeam_channel::TryRecvError::Disconnected) => {
                    self.loading_status = None;
                    self.learn_history.clear();
                    return;
                }
            }
        }
    }
}

fn provision_worker(
    alphabet: Alphabet,
    cfg: LlamaConfig,
    managed_default: bool,
    allow_download: bool,
    tx: Sender<ProvisionMsg>,
) {
    if managed_default && allow_download {
        let mut on_status = |st: DownloadStatus| {
            let status = match st {
                DownloadStatus::Downloading { downloaded, total } => {
                    let frac = if total > 0 {
                        (downloaded as f64 / total as f64).clamp(0.0, 1.0) as f32
                    } else {
                        0.0
                    };
                    let pct = (frac * 100.0).round() as u32;
                    ModelStatus::Loading {
                        detail: format!("Downloading {pct}%"),
                        progress: Some(frac),
                    }
                }
                DownloadStatus::Verifying => ModelStatus::Loading {
                    detail: "Verifying LLM".into(),
                    progress: None,
                },
            };
            let _ = tx.send(ProvisionMsg::Status(status));
        };
        if let Err(error) = model_download::ensure_default_model_with_progress(&cfg.model_path, &mut on_status) {
            eprintln!("keyb: model download failed: {error:#} — running on PPM only");
            let _ = tx.send(ProvisionMsg::Failed);
            return;
        }
    }
    if !cfg.model_path.exists() {
        eprintln!(
            "keyb: no model at {} — running on PPM only",
            cfg.model_path.display()
        );
        let _ = tx.send(ProvisionMsg::Failed);
        return;
    }
    let _ = tx.send(ProvisionMsg::Status(ModelStatus::Loading {
        detail: "Loading LLM".into(),
        progress: None,
    }));
    match LlamaLm::new(&alphabet, cfg) {
        Ok(lm) => {
            let _ = tx.send(ProvisionMsg::Ready(Box::new(lm)));
        }
        Err(error) => {
            eprintln!("keyb: {error} — running on PPM only");
            let _ = tx.send(ProvisionMsg::Failed);
        }
    }
}

impl LanguageModel for AsyncProvisionedLm {
    fn predict(&mut self, context: &[u8]) -> Vec<f64> {
        self.active.predict(context)
    }

    fn predict_with_priority(&mut self, context: &[u8], priority: f32) -> Vec<f64> {
        self.active.predict_with_priority(context, priority)
    }

    fn update_priorities(&mut self, priorities: &[(Vec<u8>, f32)]) {
        self.active.update_priorities(priorities);
    }

    fn has_pending_work(&self) -> bool {
        self.active.has_pending_work()
    }

    fn learn(&mut self, context: &[u8], sym: u8) {
        if self.rx.is_some() {
            self.learn_history.push((context.to_vec(), sym));
        }
        self.active.learn(context, sym);
    }

    fn unlearn(&mut self, context: &[u8], sym: u8) {
        if self.rx.is_some()
            && self
                .learn_history
                .last()
                .is_some_and(|(c, s)| c.as_slice() == context && *s == sym)
        {
            self.learn_history.pop();
        }
        self.active.unlearn(context, sym);
    }

    fn note_commit(&mut self, context: &[u8], sym: u8) {
        self.active.note_commit(context, sym);
    }

    fn note_retract(&mut self, context: &[u8], sym: u8) {
        self.active.note_retract(context, sym);
    }

    fn poll_upgrades(&mut self) -> Vec<(Vec<u8>, Vec<f64>)> {
        self.drain_provisioning();
        self.active.poll_upgrades()
    }

    fn frame_hint(&mut self, center_context: &[u8]) {
        if self.rx.is_some() {
            self.last_hint = Some(center_context.to_vec());
        }
        self.active.frame_hint(center_context);
    }

    fn set_context(&mut self, context: Option<&str>) {
        if self.rx.is_some() {
            self.pending_context = context.map(str::to_string);
        }
        self.active.set_context(context);
    }

    fn release(&mut self, context: &[u8]) {
        self.active.release(context);
    }

    fn status_label(&self) -> &'static str {
        if self.loading_status.is_some() {
            "PPM"
        } else {
            self.active.status_label()
        }
    }

    fn status(&self) -> ModelStatus {
        self.loading_status
            .clone()
            .unwrap_or_else(|| self.active.status())
    }

    fn take_model_upgraded(&mut self) -> bool {
        std::mem::take(&mut self.upgraded)
    }

    fn alphabet_len(&self) -> usize {
        self.active.alphabet_len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keyb_core::lm::UniformModel;
    use std::sync::{Arc, Mutex};

    type LearnedLog = Arc<Mutex<Vec<(Vec<u8>, u8)>>>;

    struct SpyLlm {
        n: usize,
        learned: LearnedLog,
        context: Arc<Mutex<Option<String>>>,
    }

    impl LanguageModel for SpyLlm {
        fn predict(&mut self, _context: &[u8]) -> Vec<f64> {
            vec![1.0 / self.n as f64; self.n]
        }

        fn learn(&mut self, context: &[u8], sym: u8) {
            self.learned.lock().unwrap().push((context.to_vec(), sym));
        }

        fn set_context(&mut self, context: Option<&str>) {
            *self.context.lock().unwrap() = context.map(str::to_string);
        }

        fn status_label(&self) -> &'static str {
            "LLM"
        }

        fn alphabet_len(&self) -> usize {
            self.n
        }
    }

    #[test]
    fn swaps_to_ready_llm_replaying_history_and_context() {
        let (tx, rx) = unbounded();
        let mut lm = AsyncProvisionedLm::from_channel(
            Box::new(UniformModel(4)),
            rx,
            ModelStatus::Loading {
                detail: "Loading LLM".into(),
                progress: None,
            },
        );
        assert!(matches!(lm.status(), ModelStatus::Loading { .. }));
        assert!(!lm.take_model_upgraded());

        // User types and captures context while model is downloading.
        lm.learn(&[], 1);
        lm.learn(&[1], 2);
        lm.unlearn(&[1], 2);
        lm.set_context(Some("reply to this"));

        tx.send(ProvisionMsg::Status(ModelStatus::Loading {
            detail: "Downloading 50%".into(),
            progress: Some(0.5),
        }))
        .unwrap();
        let _ = lm.poll_upgrades();
        assert_eq!(
            lm.status(),
            ModelStatus::Loading {
                detail: "Downloading 50%".into(),
                progress: Some(0.5),
            }
        );

        let learned = Arc::new(Mutex::new(Vec::new()));
        let context = Arc::new(Mutex::new(None));
        tx.send(ProvisionMsg::Ready(Box::new(SpyLlm {
            n: 4,
            learned: Arc::clone(&learned),
            context: Arc::clone(&context),
        })))
        .unwrap();

        let _ = lm.poll_upgrades();
        assert_eq!(lm.status(), ModelStatus::Llm);
        assert!(lm.take_model_upgraded());
        assert!(!lm.take_model_upgraded(), "upgrade flag clears after read");
        assert_eq!(*learned.lock().unwrap(), vec![(vec![], 1)]);
        assert_eq!(context.lock().unwrap().as_deref(), Some("reply to this"));
    }

    #[test]
    fn failure_falls_back_cleanly_to_ppm() {
        let (tx, rx) = unbounded();
        let mut lm = AsyncProvisionedLm::from_channel(
            Box::new(UniformModel(4)),
            rx,
            ModelStatus::Loading {
                detail: "Loading LLM".into(),
                progress: None,
            },
        );
        tx.send(ProvisionMsg::Failed).unwrap();
        let _ = lm.poll_upgrades();
        assert_eq!(lm.status(), ModelStatus::Ppm);
        assert!(!lm.take_model_upgraded());
    }
}
