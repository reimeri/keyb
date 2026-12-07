//! Inference worker (SPEC §6.4–6.6): one thread owns the llama.cpp context.
//!
//! Requests are character contexts (absolute alphabet symbols). The worker
//! keeps a tree of KV-cache branches keyed by token sequence: expanding a
//! deeper context copies the longest cached prefix (copy-on-write cells in
//! the unified cache) and decodes only the divergent tail. Each serviced
//! branch stores its full next-token distribution so every intra-token
//! request against it is answered without another forward pass.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use crossbeam_channel::{Receiver, Sender};
use keyb_core::Alphabet;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;

use crate::marginal::VocabIndex;
use crate::{
    LlamaConfig, DEFAULT_SYSTEM_PROMPT, MAX_SYSTEM_PROMPT_BYTES, MAX_SYSTEM_PROMPT_TOKENS,
};

#[derive(Debug)]
pub enum ToWorker {
    /// The engine expanded a node with fallback sizing; compute the real
    /// distribution for this context, prioritized by projected screen area.
    Predict { ctx: Vec<u8>, priority: f32 },
    /// Live screen-area priority refresh for queued contexts as the user steers.
    Priorities { items: Vec<(Vec<u8>, f32)> },
    /// Crosshair moved: the deepest expanded node under the view center.
    /// Drives prioritization and speculative expansion.
    Hint { ctx: Vec<u8> },
    /// The node was evicted; drop pending work for this context.
    Cancel { ctx: Vec<u8> },
    /// Replace the pinned context block (SPEC §6.8): text the user is
    /// replying to, decoded into the prefix between the preamble and the
    /// committed text. `None` restores the preamble-only prefix. `gen` is
    /// the adapter's generation counter — carried in the message (rather
    /// than incremented here) so a shed-and-retried delivery can never
    /// desynchronize the two sides. Every queued request is answered "not
    /// serviced" under the old generation; all branches and computed
    /// distributions are then flushed.
    SetContext { text: Option<String>, gen: u64 },
}

pub struct FromWorker {
    pub ctx: Vec<u8>,
    /// Context generation this answer belongs to (SPEC §6.8): the worker's
    /// generation counter at reply time, bumped by every `SetContext`.
    /// Answers from before the adapter's current generation are stale —
    /// computed under a replaced context block — and must be dropped
    /// without touching in-flight markers.
    pub gen: u64,
    /// Raw LLM char distribution over the alphabet (pre-smoothing). Sums to 1
    /// unless everything was out-of-alphabet (then it is all zeros and the
    /// adapter keeps its fallback). `None` means the request was not serviced
    /// (compute failed, or the queue shed it): the adapter clears its
    /// in-flight marker so a later `predict` may re-request. Every `Predict`
    /// gets exactly one reply — a silently dropped request would strand its
    /// context on fallback sizing forever.
    pub dist: Option<Vec<f64>>,
}

/// A skipped rebuild still has to adopt the adapter's generation: it may
/// have advanced through context changes that were shed before reaching us.
fn same_context_adopt_generation(
    current: &Option<String>,
    current_gen: &mut u64,
    text: &Option<String>,
    gen: u64,
) -> bool {
    if current != text {
        return false;
    }
    *current_gen = gen;
    true
}

/// How much of the healed token mass may end exactly at the current prefix
/// before we pay an extra forward pass to resolve its continuation (§6.2).
const EXACT_MASS_THRESHOLD: f64 = 0.05;
/// Speculative fan-out per node (SPEC §6.6): top-k next symbols.
const SPECULATE_K: usize = 4;
/// Maximum lookahead depth past the crosshair during best-first speculation.
const SPECULATE_DEPTH: usize = 8;
/// Minimum per-step probability required to enqueue a speculative child.
const SPECULATE_MIN_PROB: f64 = 0.02;
/// Maximum number of branches evaluated together in one multi-sequence decode.
const MAX_BATCH_BRANCHES: usize = 4;
/// Maximum zero-forward-pass (intra-token) speculative contexts resolved per loop.
const MAX_CHEAP_SPECULATE: usize = 8;
/// Cap on nodes visited during a single best-first speculation frontier scan.
const MAX_SPECULATE_VISIT: usize = 64;
/// Queue bound: beyond this the lowest-priority requests are shed with an
/// explicit "not serviced" reply (never silently — see `FromWorker::dist`).
const MAX_PENDING: usize = 256;
/// LLM context window over committed symbols. The window start moves in
/// `WINDOW_STEP` jumps so branch prefixes stay shareable between jumps.
const WINDOW: usize = 800;
const WINDOW_STEP: usize = 256;

/// Framing for the captured context block (SPEC §6.8). The block sits in the
/// pinned prefix between the preamble and the committed text, so the user's
/// text continues naturally from what they are replying to. Kept deliberately
/// plain — the small default model follows a transcript far better than a
/// chat template.
const CONTEXT_HEADER: &str = "The writer is replying to the following text:\n";
const CONTEXT_TAIL: &str = "\n\nThe writer's reply:\n";
/// Token budget for the full framed context block. The body is tail-trimmed
/// so the most recent lines survive. Reserved separately from the static prompt.
const CONTEXT_MAX_TOKENS: usize = 1024;

/// Reserve a byte-token worst case for the 800-symbol window plus one healed
/// continuation and some headroom. The static prompt can never take this space
/// or the captured-context block's budget.
fn prompt_token_budget(n_ctx: u32, max_symbol_bytes: usize) -> usize {
    let reserved = CONTEXT_MAX_TOKENS + WINDOW * max_symbol_bytes + 32;
    MAX_SYSTEM_PROMPT_TOKENS.min((n_ctx as usize).saturating_sub(reserved))
}

fn validated_prompt_tokens(
    prompt: &str,
    budget: usize,
    tokenize: impl Fn(&str) -> Result<Vec<LlamaToken>, String>,
) -> Result<Vec<LlamaToken>, String> {
    if prompt.contains('\0') {
        return Err("prompt contains NUL byte".into());
    }
    if prompt.trim().is_empty() {
        return Err("prompt is empty".into());
    }
    if prompt.len() > MAX_SYSTEM_PROMPT_BYTES {
        return Err(format!("prompt exceeds {MAX_SYSTEM_PROMPT_BYTES} bytes"));
    }
    // Preserve user content; only add missing separating newlines. In
    // particular, the default prompt keeps exactly its existing tokenization.
    let mut framed = prompt.to_owned();
    if !framed.ends_with('\n') {
        framed.push('\n');
    }
    if !framed.ends_with("\n\n") {
        framed.push('\n');
    }
    let tokens = tokenize(&framed)?;
    if tokens.is_empty() || tokens.len() > budget {
        return Err(format!(
            "prompt has {} tokens; allowed range is 1–{budget}",
            tokens.len()
        ));
    }
    Ok(tokens)
}

/// The static prompt is already validated and tokenized, and is reused on
/// every context change. Only the captured body is ever tail-trimmed.
fn assemble_prefix(
    prompt: &[LlamaToken],
    context: Option<&str>,
    tokenize: impl Fn(&str) -> Result<Vec<LlamaToken>, String>,
) -> Result<Vec<LlamaToken>, String> {
    let mut tokens = prompt.to_vec();
    if let Some(context) = context {
        let head = tokenize(CONTEXT_HEADER)?;
        let mut body = tokenize(context)?;
        let tail = tokenize(CONTEXT_TAIL)?;
        let budget = CONTEXT_MAX_TOKENS.saturating_sub(head.len() + tail.len());
        if body.len() > budget {
            body.drain(..body.len() - budget);
        }
        tokens.extend(head);
        tokens.extend(body);
        tokens.extend(tail);
    }
    Ok(tokens)
}

/// Decode a sequence in logical-batch-sized chunks, using absolute positions.
/// Only the final token needs logits. This also handles long captured blocks
/// on backends whose n_batch is smaller than the total pinned prefix.
fn decode_tokens(
    ctx: &mut LlamaContext<'_>,
    tokens: &[LlamaToken],
    start: i32,
    seq: i32,
) -> Result<Arc<[f32]>, String> {
    if tokens.is_empty() {
        return Err("cannot decode an empty sequence".into());
    }
    let batch_size = (ctx.n_batch() as usize).max(1);
    for (chunk_index, chunk) in tokens.chunks(batch_size).enumerate() {
        let offset = chunk_index * batch_size;
        let mut batch = LlamaBatch::new(chunk.len(), 1);
        for (i, &token) in chunk.iter().enumerate() {
            batch
                .add(
                    token,
                    start + (offset + i) as i32,
                    &[seq],
                    offset + i + 1 == tokens.len(),
                )
                .map_err(|e| format!("batch add: {e}"))?;
        }
        ctx.decode(&mut batch).map_err(|e| format!("decode: {e}"))?;
    }
    let last_index = ((tokens.len() - 1) % batch_size) as i32;
    Ok(softmax(ctx.get_logits_ith(last_index)).into())
}

struct Branch {
    seq: i32,
    /// softmax over the whole vocab at this branch point.
    probs: Arc<[f32]>,
    last_used: u64,
}

struct Worker<'m> {
    model: &'m LlamaModel,
    ctx: LlamaContext<'m>,
    vocab: VocabIndex,
    alphabet: Alphabet,
    /// Length of the pinned prefix (preamble + optional context block) —
    /// the position offset of every user-text token.
    n_preamble: i32,
    /// Full static prompt, including separator, reused across context rebuilds.
    system_prompt_tokens: Vec<LlamaToken>,
    /// The captured context block as last accepted (`None` = preamble only).
    context_text: Option<String>,
    /// Context generation: bumped per accepted `SetContext`, stamped onto
    /// every reply so the adapter can drop stale answers.
    gen: u64,
    /// Branch budget beyond the pinned prefix (from config); the free list
    /// is rebuilt to this after a context change flushes all branches.
    max_branches: usize,
    /// Branches keyed by user-text token sequence (prefix implicit).
    /// The empty key (prefix only, seq 0) is pinned.
    branches: HashMap<Box<[LlamaToken]>, Branch>,
    free_seqs: Vec<i32>,
    tick: u64,
    /// Char distributions already computed this session, so speculation and
    /// duplicate requests cost nothing.
    computed: HashMap<Vec<u8>, Vec<f64>>,
}

impl<'m> Worker<'m> {
    fn touch(&mut self, key: &[LlamaToken]) {
        self.tick += 1;
        if let Some(b) = self.branches.get_mut(key) {
            b.last_used = self.tick;
        }
    }

    /// Tokenize the pinned prefix: the preamble, then — when a context block
    /// is set — header + tail-trimmed body + tail (SPEC §6.8). The parts are
    /// tokenized separately so the budget trims exactly the body; the
    /// boundaries fall on newlines, where BPE merging is a no-op in practice.
    fn prefix_tokens(&self) -> Result<Vec<LlamaToken>, String> {
        let sanitized = self.context_text.as_deref().map(|t| t.replace('\0', ""));
        assemble_prefix(
            &self.system_prompt_tokens,
            sanitized.as_deref().filter(|t| !t.trim().is_empty()),
            |text| Ok(tokenize(self.model, text)),
        )
    }

    /// Decode the pinned prefix into sequence 0. Release all old KV sequences
    /// first: otherwise branches sharing the old prefix can exhaust capacity
    /// while the new prefix is decoded. Callers must invalidate branch metadata
    /// immediately afterwards, before servicing any new prediction.
    fn rebuild_prefix(&mut self) -> Result<(), String> {
        let toks = self.prefix_tokens()?;
        // A full prefix rebuild also needs to drop recurrent sequence tails.
        self.ctx.clear_kv_cache();
        let probs = decode_tokens(&mut self.ctx, &toks, 0, 0)?;
        self.n_preamble = toks.len() as i32;
        self.tick += 1;
        self.branches.insert(
            Vec::new().into_boxed_slice(),
            Branch {
                seq: 0,
                probs,
                last_used: self.tick,
            },
        );
        Ok(())
    }

    /// Sequence id for `tokens`, creating the branch (prefix copy + decode of
    /// the tail) if needed. Returns the branch's next-token distribution.
    fn ensure_branch(&mut self, tokens: &[LlamaToken]) -> Result<Arc<[f32]>, String> {
        if self.branches.contains_key(tokens) {
            self.touch(tokens);
            return Ok(self.branches[tokens].probs.clone());
        }
        // Longest cached prefix is the copy source (empty key always hits).
        let mut k = tokens.len() - 1;
        while k > 0 && !self.branches.contains_key(&tokens[..k]) {
            k -= 1;
        }
        let src_seq = self.branches[&tokens[..k]].seq;
        let seq = match self.free_seqs.pop() {
            Some(s) => s,
            None => self.evict_lru(src_seq)?,
        };
        // From here this call owns `seq`. Any failure clears partial KV cells
        // on `seq` and evicts LRU branches to reclaim unified KV capacity
        // (which can fill even while `free_seqs` is non-empty) before giving
        // up and handing `seq` back to `free_seqs`.
        loop {
            match self.decode_branch(seq, src_seq, tokens, k) {
                Ok(probs) => {
                    self.tick += 1;
                    self.branches.insert(
                        tokens.into(),
                        Branch {
                            seq,
                            probs: probs.clone(),
                            last_used: self.tick,
                        },
                    );
                    return Ok(probs);
                }
                Err(e) => {
                    let _ = self.ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
                    match self.evict_lru(src_seq) {
                        Ok(victim_seq) => {
                            let _ =
                                self.ctx
                                    .clear_kv_cache_seq(Some(victim_seq as u32), None, None);
                            self.free_seqs.push(victim_seq);
                        }
                        Err(_) => {
                            self.free_seqs.push(seq);
                            return Err(e);
                        }
                    }
                }
            }
        }
    }

    /// Fill `seq` with the KV state for `tokens` (prefix copied from
    /// `src_seq`, tail decoded) and return the next-token distribution.
    fn decode_branch(
        &mut self,
        seq: i32,
        src_seq: i32,
        tokens: &[LlamaToken],
        k: usize,
    ) -> Result<Arc<[f32]>, String> {
        self.ctx
            .clear_kv_cache_seq(Some(seq as u32), None, None)
            .map_err(|e| format!("kv clear: {e}"))?;
        self.ctx
            .copy_kv_cache_seq(
                src_seq,
                seq,
                Some(0),
                Some((self.n_preamble + k as i32) as u32),
            )
            .map_err(|e| format!("kv copy: {e}"))?;
        decode_tokens(&mut self.ctx, &tokens[k..], self.n_preamble + k as i32, seq)
    }

    /// Free the least-recently-used branch (never the pinned preamble at the
    /// empty key, never any seq in `keep`) and hand back its sequence id.
    fn evict_lru_except(&mut self, keep: &[i32]) -> Result<i32, String> {
        let victim = self
            .branches
            .iter()
            .filter(|(k, b)| !k.is_empty() && !keep.contains(&b.seq))
            .min_by_key(|(_, b)| b.last_used)
            .map(|(k, _)| k.clone())
            .ok_or_else(|| "no evictable branch".to_string())?;
        let b = self.branches.remove(&victim).expect("victim exists");
        Ok(b.seq)
    }

    /// Free the least-recently-used branch (never the pinned preamble at the
    /// empty key, never `keep`) and hand back its sequence id.
    fn evict_lru(&mut self, keep: i32) -> Result<i32, String> {
        self.evict_lru_except(&[keep])
    }

    /// Materialize up to `MAX_BATCH_BRANCHES` uncached token branches in a
    /// single multi-sequence `llama_decode` pass so weights are loaded once
    /// across sibling branches (speculation, batched pending requests, and
    /// exact-token continuations). Falls back cleanly to single-branch
    /// `ensure_branch` if the batch fails (e.g. tight KV capacity or a
    /// recurrent architecture rejecting multi-seq batches).
    fn ensure_branches_batch(&mut self, targets: &[Vec<LlamaToken>]) -> Result<(), String> {
        let max_batch = MAX_BATCH_BRANCHES.min((self.max_branches / 2).max(1));
        let mut unique: Vec<Vec<LlamaToken>> = Vec::new();
        for toks in targets {
            if toks.is_empty()
                || self.branches.contains_key(toks.as_slice())
                || unique.iter().any(|u| u == toks)
            {
                continue;
            }
            unique.push(toks.clone());
            if unique.len() >= max_batch {
                break;
            }
        }
        if unique.is_empty() {
            return Ok(());
        }
        if unique.len() == 1 {
            let _ = self.ensure_branch(&unique[0])?;
            return Ok(());
        }

        // Longest cached prefix for each target branch (all copy sources are
        // already resident in `self.branches`, so branches in the batch are
        // completely independent during decode).
        let max_batch_tokens = (self.ctx.n_ubatch().min(self.ctx.n_batch()) as usize).max(1);
        struct Plan {
            tokens: Vec<LlamaToken>,
            k: usize,
            src_seq: i32,
            seq: i32,
            logit_idx: i32,
        }
        let mut plans: Vec<Plan> = Vec::with_capacity(unique.len());
        let mut overflow: Vec<Vec<LlamaToken>> = Vec::new();
        let mut total_tokens = 0usize;
        for tokens in unique {
            let mut k = tokens.len() - 1;
            while k > 0 && !self.branches.contains_key(&tokens[..k]) {
                k -= 1;
            }
            let tail_len = tokens.len() - k;
            if total_tokens + tail_len <= max_batch_tokens {
                let src_seq = self.branches[&tokens[..k]].seq;
                total_tokens += tail_len;
                plans.push(Plan {
                    tokens,
                    k,
                    src_seq,
                    seq: -1,
                    logit_idx: -1,
                });
            } else {
                overflow.push(tokens);
            }
        }
        if plans.len() < 2 {
            for p in plans {
                let _ = self.ensure_branch(&p.tokens)?;
            }
            for tokens in overflow {
                let _ = self.ensure_branch(&tokens)?;
            }
            return Ok(());
        }

        // Protect every copy source and every sequence allocated for this batch
        // from LRU eviction while preparing the batch.
        let mut protected: Vec<i32> = plans.iter().map(|p| p.src_seq).collect();
        let mut allocated: Vec<i32> = Vec::with_capacity(plans.len());
        let mut alloc_ok = true;
        for plan in &mut plans {
            let seq = match self.free_seqs.pop() {
                Some(s) => Ok(s),
                None => self.evict_lru_except(&protected),
            };
            match seq {
                Ok(s) => {
                    plan.seq = s;
                    protected.push(s);
                    allocated.push(s);
                }
                Err(_) => {
                    alloc_ok = false;
                    break;
                }
            }
        }
        if !alloc_ok {
            for seq in allocated {
                self.free_seqs.push(seq);
            }
            for p in plans {
                let _ = self.ensure_branch(&p.tokens)?;
            }
            for tokens in overflow {
                let _ = self.ensure_branch(&tokens)?;
            }
            return Ok(());
        }

        let mut batch = LlamaBatch::new(total_tokens, 1);
        let mut prep_err = false;
        for plan in &mut plans {
            if self
                .ctx
                .clear_kv_cache_seq(Some(plan.seq as u32), None, None)
                .is_err()
                || self
                    .ctx
                    .copy_kv_cache_seq(
                        plan.src_seq,
                        plan.seq,
                        Some(0),
                        Some((self.n_preamble + plan.k as i32) as u32),
                    )
                    .is_err()
            {
                prep_err = true;
                break;
            }
            let tail = &plan.tokens[plan.k..];
            for (i, &tok) in tail.iter().enumerate() {
                let is_last = i + 1 == tail.len();
                if batch
                    .add(
                        tok,
                        self.n_preamble + (plan.k + i) as i32,
                        &[plan.seq],
                        is_last,
                    )
                    .is_err()
                {
                    prep_err = true;
                    break;
                }
                if is_last {
                    plan.logit_idx = batch.n_tokens() - 1;
                }
            }
            if prep_err {
                break;
            }
        }

        let decode_ok = !prep_err && self.ctx.decode(&mut batch).is_ok();
        if decode_ok {
            for plan in plans {
                let probs: Arc<[f32]> = softmax(self.ctx.get_logits_ith(plan.logit_idx)).into();
                self.tick += 1;
                self.branches.insert(
                    plan.tokens.into_boxed_slice(),
                    Branch {
                        seq: plan.seq,
                        probs,
                        last_used: self.tick,
                    },
                );
            }
            for tokens in overflow {
                let _ = self.ensure_branch(&tokens)?;
            }
            Ok(())
        } else {
            // Release partially-populated sequences and retry sequentially so
            // single-branch KV eviction retry and non-batchable models work.
            for seq in allocated {
                let _ = self.ctx.clear_kv_cache_seq(Some(seq as u32), None, None);
                self.free_seqs.push(seq);
            }
            for p in plans {
                let _ = self.ensure_branch(&p.tokens)?;
            }
            for tokens in overflow {
                let _ = self.ensure_branch(&tokens)?;
            }
            Ok(())
        }
    }

    /// Committed-symbol context → windowed text the model sees.
    fn window_text(&self, syms: &[u8]) -> String {
        let start = if syms.len() <= WINDOW {
            0
        } else {
            (syms.len() - WINDOW).div_ceil(WINDOW_STEP) * WINDOW_STEP
        };
        self.alphabet.decode(&syms[start..])
    }

    /// Healed token prefix required to evaluate `ctx` (empty = pinned preamble).
    fn healed_prefix_tokens(&self, ctx: &[u8]) -> Vec<LlamaToken> {
        let text = self.window_text(ctx);
        if text.is_empty() {
            return Vec::new();
        }
        let tokens = tokenize(self.model, &text);
        let token_ids: Vec<u32> = tokens.iter().map(|t| t.0 as u32).collect();
        let (split, _) = self.vocab.healing_suffix(&token_ids);
        tokens[..split].to_vec()
    }

    /// P(next char | ctx) from the LLM alone (SPEC §6.2): roll back to the
    /// earliest token boundary that can heal the current suffix, then resolve
    /// significant exact-token mass through those tokens' actual branches.
    fn compute(&mut self, ctx: &[u8]) -> Result<Vec<f64>, String> {
        if let Some(d) = self.computed.get(ctx) {
            return Ok(d.clone());
        }
        let text = self.window_text(ctx);
        let tokens = if text.is_empty() {
            Vec::new()
        } else {
            tokenize(self.model, &text)
        };
        let token_ids: Vec<u32> = tokens.iter().map(|t| t.0 as u32).collect();
        let (split, s) = self.vocab.healing_suffix(&token_ids);
        let prefix_toks = &tokens[..split];
        let probs_a = self.ensure_branch2(prefix_toks)?;
        let (mut mass, exact) = self.vocab.char_masses(&probs_a, &s);
        let cont: f64 = mass.iter().sum();
        if exact > EXACT_MASS_THRESHOLD * (exact + cont) && !tokens.is_empty() {
            let exact_branches: Vec<(f64, Vec<LlamaToken>)> = self
                .vocab
                .exact_tokens(&s)
                .into_iter()
                .filter_map(|exact_id| {
                    let token_mass = probs_a[exact_id as usize] as f64;
                    if token_mass == 0.0 {
                        return None;
                    }
                    let mut exact_branch = prefix_toks.to_vec();
                    exact_branch.push(LlamaToken(exact_id as i32));
                    Some((token_mass, exact_branch))
                })
                .collect();
            if exact_branches.len() > 1 {
                let to_batch: Vec<Vec<LlamaToken>> =
                    exact_branches.iter().map(|(_, b)| b.clone()).collect();
                let _ = self.ensure_branches_batch(&to_batch);
            }
            for (token_mass, exact_branch) in exact_branches {
                let probs_b = self.ensure_branch2(&exact_branch)?;
                let (root, _) = self.vocab.char_masses(&probs_b, &[]);
                let root_sum: f64 = root.iter().sum();
                if root_sum > 0.0 {
                    for (m, r) in mass.iter_mut().zip(&root) {
                        *m += token_mass * r / root_sum;
                    }
                }
            }
        }
        let sum: f64 = mass.iter().sum();
        if sum > 0.0 {
            for m in mass.iter_mut() {
                *m /= sum;
            }
        }
        self.computed.insert(ctx.to_vec(), mass.clone());
        if self.computed.len() > 16384 {
            // Shed half rather than wiping, so a long session degrades
            // gradually instead of recomputing everything at once.
            let mut keep = false;
            self.computed.retain(|_, _| {
                keep = !keep;
                keep
            });
        }
        Ok(mass)
    }

    /// `ensure_branch` for possibly-empty token slices (empty = preamble).
    fn ensure_branch2(&mut self, tokens: &[LlamaToken]) -> Result<Arc<[f32]>, String> {
        if tokens.is_empty() {
            self.touch(&[]);
            return Ok(self.branches[&[] as &[LlamaToken]].probs.clone());
        }
        self.ensure_branch(tokens)
    }

    /// Best-first batched speculation from `hint` (SPEC §6.6).
    ///
    /// Explores the highest-cumulative-probability uncomputed frontier up to
    /// `SPECULATE_DEPTH` (not only a single argmax chain):
    /// 1. Any frontier contexts whose healed token prefix is already cached in
    ///    `self.branches` are marginalized immediately (zero forward passes).
    /// 2. Otherwise, up to `MAX_BATCH_BRANCHES` distinct uncached branches are
    ///    decoded together in one multi-sequence forward pass.
    ///
    /// Returns `Ok(true)` if any speculative work ran, `Ok(false)` when the
    /// frontier is saturated, or `Err(())` if the UI channel disconnected.
    fn speculate_step(
        &mut self,
        hint: &[u8],
        tx: &Sender<FromWorker>,
    ) -> Result<bool, ()> {
        if !self.computed.contains_key(hint) {
            return Ok(false);
        }
        #[derive(Clone)]
        struct SpecItem {
            prob: f64,
            depth: usize,
            ctx: Vec<u8>,
        }
        impl PartialEq for SpecItem {
            fn eq(&self, other: &Self) -> bool {
                self.prob.to_bits() == other.prob.to_bits()
                    && self.depth == other.depth
                    && self.ctx == other.ctx
            }
        }
        impl Eq for SpecItem {}
        impl PartialOrd for SpecItem {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for SpecItem {
            fn cmp(&self, other: &Self) -> Ordering {
                self.prob
                    .total_cmp(&other.prob)
                    .then_with(|| other.depth.cmp(&self.depth))
            }
        }

        let mut heap = BinaryHeap::new();
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        seen.insert(hint.to_vec());
        heap.push(SpecItem {
            prob: 1.0,
            depth: 0,
            ctx: hint.to_vec(),
        });

        let mut cheap: Vec<Vec<u8>> = Vec::new();
        let mut uncached: Vec<(Vec<u8>, Vec<LlamaToken>)> = Vec::new();
        let mut visited = 0usize;

        while let Some(item) = heap.pop() {
            visited += 1;
            if visited > MAX_SPECULATE_VISIT {
                break;
            }
            if let Some(dist) = self.computed.get(&item.ctx) {
                if item.depth >= SPECULATE_DEPTH {
                    continue;
                }
                let mut order: Vec<usize> = (0..dist.len()).collect();
                order.sort_by(|&a, &b| dist[b].total_cmp(&dist[a]));
                for &sym in order.iter().take(SPECULATE_K) {
                    let step_p = dist[sym];
                    if step_p < SPECULATE_MIN_PROB {
                        break;
                    }
                    let mut child = item.ctx.clone();
                    child.push(sym as u8);
                    if seen.insert(child.clone()) {
                        heap.push(SpecItem {
                            prob: item.prob * step_p,
                            depth: item.depth + 1,
                            ctx: child,
                        });
                    }
                }
            } else {
                let prefix = self.healed_prefix_tokens(&item.ctx);
                if prefix.is_empty() || self.branches.contains_key(prefix.as_slice()) {
                    cheap.push(item.ctx);
                    if cheap.len() >= MAX_CHEAP_SPECULATE {
                        break;
                    }
                } else {
                    uncached.push((item.ctx, prefix));
                    if uncached.len() >= MAX_BATCH_BRANCHES {
                        break;
                    }
                }
            }
        }

        if !cheap.is_empty() {
            for ctx in cheap {
                match self.compute(&ctx) {
                    Ok(d) => {
                        if tx
                            .send(FromWorker {
                                ctx,
                                gen: self.gen,
                                dist: Some(d),
                            })
                            .is_err()
                        {
                            return Err(());
                        }
                    }
                    Err(e) => eprintln!("keyb-lm-llama: speculate: {e}"),
                }
            }
            return Ok(true);
        }

        if !uncached.is_empty() {
            let branches: Vec<Vec<LlamaToken>> = uncached.iter().map(|(_, p)| p.clone()).collect();
            if let Err(e) = self.ensure_branches_batch(&branches) {
                eprintln!("keyb-lm-llama: speculate batch: {e}");
                return Ok(false);
            }
            for (ctx, _) in uncached {
                match self.compute(&ctx) {
                    Ok(d) => {
                        if tx
                            .send(FromWorker {
                                ctx,
                                gen: self.gen,
                                dist: Some(d),
                            })
                            .is_err()
                        {
                            return Err(());
                        }
                    }
                    Err(e) => eprintln!("keyb-lm-llama: speculate: {e}"),
                }
            }
            return Ok(true);
        }

        Ok(false)
    }
}

/// Queued demand prediction request, ranked by projected screen area and
/// proximity to the crosshair hint (SPEC §6.4).
#[derive(Clone, Debug)]
struct PendingReq {
    ctx: Vec<u8>,
    priority: f32,
    seq: u64,
}

/// Priority score for selecting the next queued request: screen area +
/// crosshair-path boost, with arrival sequence as tie-breaker.
fn pending_score(req: &PendingReq, hint: &[u8]) -> (f32, u64) {
    let hint_boost = if req.ctx == hint || hint.starts_with(&req.ctx) {
        10.0
    } else if req.ctx.starts_with(hint) {
        let extra = (req.ctx.len() - hint.len()) as f32;
        4.0 / (1.0 + 0.5 * extra)
    } else {
        0.0
    };
    let area = if req.priority.is_finite() {
        req.priority.max(0.0)
    } else {
        0.0
    };
    (hint_boost + area, req.seq)
}

fn pick_best_pending_batch(pending: &mut Vec<PendingReq>, hint: &[u8], max: usize) -> Vec<Vec<u8>> {
    let n = pending.len().min(max);
    let mut picked = Vec::with_capacity(n);
    for _ in 0..n {
        let best_idx = pending
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                let (sa, qa) = pending_score(a, hint);
                let (sb, qb) = pending_score(b, hint);
                sa.total_cmp(&sb).then_with(|| qa.cmp(&qb))
            })
            .map(|(idx, _)| idx);
        if let Some(idx) = best_idx {
            picked.push(pending.swap_remove(idx).ctx);
        }
    }
    picked
}

fn shed_lowest_priority_pending(pending: &mut Vec<PendingReq>, hint: &[u8]) -> Option<Vec<u8>> {
    let worst_idx = pending
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let (sa, qa) = pending_score(a, hint);
            let (sb, qb) = pending_score(b, hint);
            sa.total_cmp(&sb).then_with(|| qa.cmp(&qb))
        })
        .map(|(idx, _)| idx)?;
    Some(pending.swap_remove(worst_idx).ctx)
}

/// Tokenize plain text without inserting BOS/EOS or interpreting control-token
/// strings (untrusted clipboard context must never inject special tokens).
fn tokenize(model: &LlamaModel, text: &str) -> Vec<LlamaToken> {
    model.vocab().tokenize(text.as_bytes(), false, false)
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    for v in out.iter_mut() {
        *v /= sum;
    }
    out
}

// Shared by production workers and optional real-model unit tests. llama.cpp
// may initialize its backend only once per process.
fn inference_backend() -> Result<&'static LlamaBackend, String> {
    static BACKEND: std::sync::OnceLock<Result<LlamaBackend, String>> = std::sync::OnceLock::new();
    BACKEND
        .get_or_init(|| {
            llama_cpp_2::send_logs_to_tracing(
                llama_cpp_2::LogOptions::default().with_logs_enabled(false),
            );
            LlamaBackend::init().map_err(|e| format!("backend: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn load_model_and_context(
    backend: &LlamaBackend,
    cfg: &LlamaConfig,
    n_gpu_layers: u32,
) -> Result<(LlamaModel, LlamaContextParams), String> {
    let params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
    let model = LlamaModel::load_from_file(backend, &cfg.model_path, &params)
        .map_err(|e| format!("load {}: {e}", cfg.model_path.display()))?;
    let n_seq_max = cfg.max_branches as u32 + 8;
    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(cfg.n_ctx))
        .with_n_seq_max(n_seq_max)
        .with_kv_unified(true)
        .with_n_threads(cfg.n_threads)
        .with_n_threads_batch(cfg.n_threads)
        .with_no_perf(true);
    Ok((model, ctx_params))
}

fn init_worker<'m>(
    model: &'m LlamaModel,
    backend: &'static LlamaBackend,
    ctx_params: LlamaContextParams,
    cfg: &LlamaConfig,
    alphabet: &Alphabet,
) -> Result<Worker<'m>, String> {
    let ctx = model
        .new_context(backend, ctx_params)
        .map_err(|e| format!("context: {e}"))?;

    let n_vocab = model.n_vocab() as u32;
    let vocab = VocabIndex::new(
        (0..n_vocab).map(|t| {
            model
                .vocab()
                .token_to_piece(LlamaToken(t as i32), false, None)
        }),
        alphabet,
    );

    let max_symbol_bytes = (0..alphabet.len())
        .map(|symbol| alphabet.char_of(symbol as u8).len_utf8())
        .max()
        .unwrap_or(1);
    let budget = prompt_token_budget(ctx.n_ctx(), max_symbol_bytes);
    let tokenize_prompt = |text: &str| Ok(tokenize(model, text));
    let system_prompt_tokens = match validated_prompt_tokens(
        &cfg.system_prompt,
        budget,
        tokenize_prompt,
    ) {
        Ok(tokens) => tokens,
        Err(error) => {
            eprintln!("keyb-lm-llama: instructions.txt system prompt: {error} — using default prompt; file left unchanged");
            match validated_prompt_tokens(DEFAULT_SYSTEM_PROMPT, budget, tokenize_prompt) {
                Ok(tokens) => tokens,
                Err(error) => {
                    return Err(format!("default prompt cannot fit context: {error}"));
                }
            }
        }
    };

    let mut w = Worker {
        model,
        ctx,
        vocab,
        alphabet: alphabet.clone(),
        n_preamble: 0,
        system_prompt_tokens,
        context_text: None,
        gen: 0,
        max_branches: cfg.max_branches,
        branches: HashMap::new(),
        free_seqs: (1..cfg.max_branches as i32 + 1).rev().collect(),
        tick: 0,
        computed: HashMap::new(),
    };
    // Warm the pinned prefix branch (seq 0) so the first prediction is one
    // prefix-copy + short decode away. No context block exists at startup.
    w.rebuild_prefix()?;
    Ok(w)
}

fn serve_loop(
    mut w: Worker<'_>,
    rx: Receiver<ToWorker>,
    tx: Sender<FromWorker>,
) {
    // Request state: prioritized by screen area + hint proximity, cancellable.
    let mut pending: Vec<PendingReq> = Vec::new();
    let mut hint: Vec<u8> = Vec::new();
    let mut arrival_seq: u64 = 0;
    let mut spec_idle = false;

    'main: loop {
        // Drain control traffic before every unit of work so cancellation and
        // re-prioritization act between forward passes, not behind them.
        // Only block in recv_timeout when both pending work AND speculation
        // are idle (avoids adding 5 ms dead pauses between speculative batches).
        loop {
            let msg = if pending.is_empty() && spec_idle {
                match rx.recv_timeout(Duration::from_millis(5)) {
                    Ok(m) => Some(m),
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => None,
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break 'main,
                }
            } else {
                match rx.try_recv() {
                    Ok(m) => Some(m),
                    Err(crossbeam_channel::TryRecvError::Empty) => None,
                    Err(crossbeam_channel::TryRecvError::Disconnected) => break 'main,
                }
            };
            match msg {
                Some(ToWorker::Predict { ctx, priority }) => {
                    spec_idle = false;
                    arrival_seq += 1;
                    if let Some(existing) = pending.iter_mut().find(|r| r.ctx == ctx) {
                        existing.priority = existing.priority.max(priority);
                        existing.seq = arrival_seq;
                    } else {
                        pending.push(PendingReq {
                            ctx,
                            priority,
                            seq: arrival_seq,
                        });
                    }
                    // Shed the lowest-priority work rather than growing without
                    // bound; the reply lets the adapter re-request later.
                    while pending.len() > MAX_PENDING {
                        let Some(old) = shed_lowest_priority_pending(&mut pending, &hint) else {
                            break;
                        };
                        if tx
                            .send(FromWorker {
                                ctx: old,
                                gen: w.gen,
                                dist: None,
                            })
                            .is_err()
                        {
                            break 'main;
                        }
                    }
                }
                Some(ToWorker::Priorities { items }) => {
                    for (ctx, priority) in items {
                        if let Some(existing) = pending.iter_mut().find(|r| r.ctx == ctx) {
                            existing.priority = priority;
                        }
                    }
                }
                Some(ToWorker::Hint { ctx }) => {
                    if hint != ctx {
                        hint = ctx;
                        spec_idle = false;
                    }
                }
                Some(ToWorker::Cancel { ctx }) => pending.retain(|r| r.ctx != ctx),
                Some(ToWorker::SetContext { text, gen }) => {
                    let text = text
                        .map(|t| t.replace('\0', ""))
                        .filter(|t| !t.trim().is_empty());
                    if same_context_adopt_generation(&w.context_text, &mut w.gen, &text, gen) {
                        continue;
                    }
                    w.context_text = text;
                    spec_idle = false;
                    // Queued requests belong to the old generation: answer
                    // each "not serviced" stamped with it (preserving
                    // exactly-once) so the adapter drops the replies without
                    // clearing markers for re-issued requests.
                    for old in pending.drain(..) {
                        if tx
                            .send(FromWorker {
                                ctx: old.ctx,
                                gen: w.gen,
                                dist: None,
                            })
                            .is_err()
                        {
                            break 'main;
                        }
                    }
                    w.gen = gen;
                    if let Err(e) = w.rebuild_prefix() {
                        // No valid pinned branch remains after a partial
                        // decode. Exit so the adapter falls back to PPM rather
                        // than reusing logits from the replaced context.
                        eprintln!(
                            "keyb-lm-llama: context prefix rebuild: {e} — running on PPM only"
                        );
                        return;
                    }
                    // Every user-text branch shares prefix cells with seq 0
                    // and every computed distribution was conditioned on the
                    // old context: both are stale now.
                    w.branches.retain(|k, _| k.is_empty());
                    w.free_seqs = (1..w.max_branches as i32 + 1).rev().collect();
                    w.computed.clear();
                }
                None => break,
            }
        }

        // Service highest-priority pending requests (screen area + crosshair
        // hint). Pre-materialize uncached branches in a single batched forward
        // pass when multiple requests are queued.
        if !pending.is_empty() {
            spec_idle = false;
            let batch_ctxs = pick_best_pending_batch(&mut pending, &hint, MAX_BATCH_BRANCHES);
            if batch_ctxs.len() > 1 {
                let prefixes: Vec<Vec<LlamaToken>> = batch_ctxs
                    .iter()
                    .filter(|ctx| !w.computed.contains_key(ctx.as_slice()))
                    .map(|ctx| w.healed_prefix_tokens(ctx))
                    .collect();
                let _ = w.ensure_branches_batch(&prefixes);
            }
            for ctx in batch_ctxs {
                let reply = match w.compute(&ctx) {
                    Ok(dist) => FromWorker {
                        ctx,
                        gen: w.gen,
                        dist: Some(dist),
                    },
                    Err(e) => {
                        eprintln!("keyb-lm-llama: {e}");
                        FromWorker {
                            ctx,
                            gen: w.gen,
                            dist: None,
                        }
                    }
                };
                if tx.send(reply).is_err() {
                    break 'main;
                }
            }
            continue;
        }

        // Idle: best-first batched speculation ahead of the crosshair (SPEC §6.6).
        match w.speculate_step(&hint, &tx) {
            Ok(did_work) => spec_idle = !did_work,
            Err(()) => break 'main,
        }
    }
}

pub fn run(
    cfg: LlamaConfig,
    alphabet: Alphabet,
    rx: Receiver<ToWorker>,
    tx: Sender<FromWorker>,
    ready: Sender<Result<(), String>>,
) {
    let backend = match inference_backend() {
        Ok(b) => b,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let requested_gpu_layers = match cfg.n_gpu_layers {
        Some(n) => n,
        None if backend.supports_gpu_offload() => u32::MAX,
        None => 0,
    };

    // Attempt GPU offload first when requested/supported; fall back cleanly to
    // CPU if model load, context creation, or initial warmup decode fails.
    if requested_gpu_layers > 0 {
        match load_model_and_context(backend, &cfg, requested_gpu_layers) {
            Ok((model, ctx_params)) => {
                match init_worker(&model, backend, ctx_params, &cfg, &alphabet) {
                    Ok(w) => {
                        eprintln!(
                            "keyb-lm-llama: GPU offload active ({})",
                            if requested_gpu_layers == u32::MAX {
                                "all layers".to_string()
                            } else {
                                format!("{requested_gpu_layers} layers")
                            }
                        );
                        let _ = ready.send(Ok(()));
                        serve_loop(w, rx, tx);
                        return;
                    }
                    Err(e) => {
                        eprintln!(
                            "keyb-lm-llama: GPU offload failed ({e}) — falling back to CPU"
                        );
                    }
                }
            }
            Err(e) => {
                eprintln!("keyb-lm-llama: GPU offload failed ({e}) — falling back to CPU");
            }
        }
    }

    let (model, ctx_params) = match load_model_and_context(backend, &cfg, 0) {
        Ok(pair) => pair,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let w = match init_worker(&model, backend, ctx_params, &cfg, &alphabet) {
        Ok(w) => w,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let _ = ready.send(Ok(()));
    serve_loop(w, rx, tx);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_tokens(text: &str) -> Result<Vec<LlamaToken>, String> {
        Ok(text.bytes().map(|byte| LlamaToken(byte as i32)).collect())
    }

    #[test]
    fn default_config_preserves_the_original_prompt_exactly() {
        let cfg = LlamaConfig::default();
        assert_eq!(cfg.system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(
            validated_prompt_tokens(&cfg.system_prompt, 1024, byte_tokens).unwrap(),
            byte_tokens(DEFAULT_SYSTEM_PROMPT).unwrap()
        );
    }

    #[test]
    fn custom_prompt_is_not_prefixed_with_hidden_instructions() {
        for text in ["Use Finnish.", "Use Finnish.\n", "Use Finnish.\n\n"] {
            let tokens = validated_prompt_tokens(text, 1024, byte_tokens).unwrap();
            assert_eq!(tokens, byte_tokens("Use Finnish.\n\n").unwrap());
        }
        let text = "Use Finnish.  \n\n\n";
        assert_eq!(
            validated_prompt_tokens(text, 1024, byte_tokens).unwrap(),
            byte_tokens(text).unwrap()
        );
    }

    #[test]
    fn validation_rejects_empty_oversized_and_untokenizable_prompts() {
        for text in ["", " \t\n"] {
            assert!(validated_prompt_tokens(text, 1024, byte_tokens).is_err());
        }
        let oversized = "a".repeat(MAX_SYSTEM_PROMPT_BYTES + 1);
        assert!(validated_prompt_tokens(&oversized, 1024, |_| panic!(
            "must reject before tokenization"
        ))
        .is_err());
        // With this mock tokenizer the two separating newlines count too.
        assert!(validated_prompt_tokens("abcd", 5, byte_tokens).is_err());
        assert_eq!(
            validated_prompt_tokens("abcd", 6, byte_tokens)
                .unwrap()
                .len(),
            6
        );
        assert!(validated_prompt_tokens("a", 0, byte_tokens).is_err());
        assert!(validated_prompt_tokens("a\0b", 1024, byte_tokens).is_err());
        assert!(validated_prompt_tokens("a", 1024, |_| Ok(vec![])).is_err());
        assert!(validated_prompt_tokens("a", 1024, |_| Err("tokenizer error".into())).is_err());
    }

    #[test]
    fn token_budget_reserves_context_and_worst_case_typed_window() {
        assert_eq!(prompt_token_budget(4096, 1), MAX_SYSTEM_PROMPT_TOKENS);
        assert_eq!(prompt_token_budget(2048, 1), 192);
        assert_eq!(prompt_token_budget(1024, 1), 0);
        assert_eq!(prompt_token_budget(4096, 4), 0);
    }

    #[test]
    fn context_changes_preserve_full_custom_prompt_and_clear_to_it() {
        let prompt = validated_prompt_tokens("My own instructions.", 1024, byte_tokens).unwrap();
        for context in [None, Some("first context"), Some("second context"), None] {
            let actual = assemble_prefix(&prompt, context, byte_tokens).unwrap();
            let mut expected = prompt.clone();
            if let Some(context) = context {
                expected.extend(
                    byte_tokens(&format!("{CONTEXT_HEADER}{context}{CONTEXT_TAIL}")).unwrap(),
                );
            }
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn long_context_trims_only_the_body_not_the_static_prompt() {
        let prompt = validated_prompt_tokens("My own instructions.", 1024, byte_tokens).unwrap();
        let context = format!("{}latest lines", "x".repeat(2048));
        let actual = assemble_prefix(&prompt, Some(&context), byte_tokens).unwrap();
        assert_eq!(&actual[..prompt.len()], &prompt);
        assert_eq!(actual.len(), prompt.len() + CONTEXT_MAX_TOKENS);
        let suffix = byte_tokens(&format!("latest lines{CONTEXT_TAIL}")).unwrap();
        assert!(actual.ends_with(&suffix));
    }

    /// Optional real-model regression: force a much smaller batch limit than
    /// the prefix and compare chunked decoding to explicit reference batches.
    /// Keep batch shapes identical: quantized kernels can produce measurably
    /// different probabilities for different matrix multiplication shapes.
    #[test]
    fn long_prefix_decodes_in_batches_with_correct_positions_and_logits() {
        let cfg = LlamaConfig::default();
        if !cfg.model_path.exists() {
            eprintln!("skipping: no model at {}", cfg.model_path.display());
            return;
        }
        let backend = inference_backend().unwrap();
        let model =
            LlamaModel::load_from_file(backend, &cfg.model_path, &LlamaModelParams::default())
                .unwrap();
        let params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(4096))
            .with_n_batch(32)
            .with_n_ubatch(32)
            .with_n_threads(2)
            .with_n_threads_batch(2);
        let mut ctx = model.new_context(backend, params).unwrap();
        let tokens = tokenize(
            &model,
            &"ordinary English text with punctuation. ".repeat(20),
        );
        assert!(tokens.len() > ctx.n_batch() as usize);
        let chunked = decode_tokens(&mut ctx, &tokens, 0, 0).unwrap();
        let reference_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(4096))
            .with_n_batch(32)
            .with_n_ubatch(32)
            .with_n_threads(2)
            .with_n_threads_batch(2);
        let mut reference_ctx = model.new_context(backend, reference_params).unwrap();
        let mut batch = LlamaBatch::new(32, 1);
        let mut last_index = 0;
        for (position, &token) in tokens.iter().enumerate() {
            last_index = batch.n_tokens();
            batch
                .add(token, position as i32, &[0], position + 1 == tokens.len())
                .unwrap();
            if batch.n_tokens() == 32 || position + 1 == tokens.len() {
                reference_ctx.decode(&mut batch).unwrap();
                batch.clear();
            }
        }
        let reference = softmax(reference_ctx.get_logits_ith(last_index));
        let distance: f64 = chunked
            .iter()
            .zip(reference)
            .map(|(a, b)| (*a as f64 - b as f64).abs())
            .sum();
        assert!(
            distance < 1e-3,
            "chunked decode changed distribution: {distance}"
        );
    }

    #[test]
    fn unchanged_context_adopts_new_generation_without_rebuild() {
        let current = Some("context A".to_owned());
        let mut gen = 1;
        // Context B was shed: the worker still has A when the adapter
        // switches back to A in generation 3.
        assert!(same_context_adopt_generation(
            &current,
            &mut gen,
            &Some("context A".to_owned()),
            3
        ));
        assert_eq!(gen, 3);
        assert!(!same_context_adopt_generation(
            &current,
            &mut gen,
            &Some("context B".to_owned()),
            4
        ));
        assert_eq!(
            gen, 3,
            "changed text must stamp pending replies with the old generation"
        );
    }

    #[test]
    fn unchanged_empty_context_adopts_new_generation() {
        let mut gen = 0;
        assert!(same_context_adopt_generation(&None, &mut gen, &None, 2));
        assert_eq!(gen, 2);
    }

    #[test]
    fn pending_queue_prioritizes_screen_area_and_hint_and_sheds_smallest() {
        let mut pending = vec![
            PendingReq {
                ctx: b"small".to_vec(),
                priority: 0.05,
                seq: 1,
            },
            PendingReq {
                ctx: b"large".to_vec(),
                priority: 1.50,
                seq: 2,
            },
            PendingReq {
                ctx: b"the".to_vec(),
                priority: 0.40,
                seq: 3,
            },
            PendingReq {
                ctx: b"the ".to_vec(),
                priority: 0.80,
                seq: 4,
            },
        ];
        // Hint is "the": exact hint comes first, then hint extension "the ",
        // then largest off-path box "large", while "small" is lowest priority.
        let shed = shed_lowest_priority_pending(&mut pending, b"the").unwrap();
        assert_eq!(shed, b"small");

        let batch = pick_best_pending_batch(&mut pending, b"the", 3);
        assert_eq!(
            batch,
            vec![b"the".to_vec(), b"the ".to_vec(), b"large".to_vec()]
        );
        assert!(pending.is_empty());
    }
}
