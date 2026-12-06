# Prediction model shortlist — 6 December 2026

**Release window:** 6 June–6 December 2026, based on the original checkpoint
release, not the date someone uploaded a quantization. **Control:** the then-shipping
Qwen2.5-0.5B-Instruct Q4_K_M (~491 MB). See the [keyb benchmark results](experiments/2026-12-predictors.md).

Keyb sizes boxes from next-character probabilities. It feeds the model a plain-text
prefix, often ending **mid-word**; it does not ask a chat question. A base model
is therefore worth trying, but it still has to deliver useful probabilities before
the steerer reaches the box. Chat benchmarks and generation tokens/s alone don't
answer either question.

| Trial | Checkpoint and release | Why test it in keyb | Artifact / constraint |
|---|---|---|---|
| 1 — similar capacity | **MORENA 0.5B mini** (base), [18 Sep](https://vambo.ai/papers/MORENA.pdf) | A 503M-parameter distilled continuation model. Its authors report lower bits/byte than our Qwen on their African-language corpus; the useful question is whether that transfers to keyb’s held-out English. | Publisher’s [llama-architecture Q4_K_M](https://huggingface.co/vamboai/morena-0.5b-mini-gguf), 326 MB. First trial on the current build. |
| 2 — smaller and potentially faster | **LFM2.5-230M** (post-trained), [25 Jun](https://www.liquid.ai/blog/lfm2-5-230m) | At less than a third of the default download, could it return predictions sooner without costing typing speed? Test it without a chat template, like the default. | Publisher’s [Q4_K_M](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/tree/main), 153 MB. The pinned backend recognizes LFM2; verify keyb’s branch copying and token healing, not just model load. |
| 3 — more capacity | **LFM3-1.7B-Base**, [27 Oct](https://www.liquid.ai/blog/lfm3) | Tests whether a larger pretrained text model gives enough extra probability to the intended character to offset slower updates. | [Community base GGUF](https://huggingface.co/mradermacher/LFM3-1.7B-Base-GGUF), roughly 1.2 GB at Q4_K_M. Requires [LFM3 backend support](https://github.com/ggml-org/llama.cpp/pull/31252), absent from the original benchmark lock. Re-run Qwen on the same backend if testing this. |
| Watchlist — similar capacity | **Olmicro-450M-Base**, [30 Nov](https://allenai.org/blog/olmicro) | A near-size-matched general base model; the [810M sibling](https://huggingface.co/allenai/olmicro-810m-base) offers a follow-up with the same training recipe. | [450M weights](https://huggingface.co/allenai/olmicro-450m-base). No working GGUF verified for keyb’s pinned backend; confirm support for its recurrent/attention architecture before budgeting an oracle run. |

## First comparison

Run Qwen, MORENA and LFM2.5 on the same machine and release build with the same
thread, offload and context settings. The app accepts `KEYB_MODEL`, but the tests
and oracle example use the default filename. Point them at each candidate via
a temporary data directory so the managed model is never overwritten:

```sh
(
  set -eu
  model=/absolute/path/to/candidate.gguf
  test -f "$model"
  export XDG_DATA_HOME="$(mktemp -d)"
  trap 'rm -rf "$XDG_DATA_HOME"' EXIT
  mkdir -p "$XDG_DATA_HOME/keyb/models"
  ln -s "$model" "$XDG_DATA_HOME/keyb/models/LFM3-1.7B-Base.Q4_K_M.gguf"
  cargo test --release -p keyb-lm-llama --test real_model -- --test-threads=1 --show-output
  cargo run --release -p keyb-app --example bench_oracle -- score
  cargo run --release -p keyb-app --example bench_oracle -- both 90
)
```

Check that the file exists: the real-model tests can skip without one. Compare
completion on all five held-out sentences and mean oracle WPM against Qwen and
PPM. Record p95 prediction latency (target ≤80 ms) and delivered
upgrades per predict call alongside WPM (not a frame-level fallback rate). A better distribution is little help if it
routinely arrives after a box has been sized. For a close result, repeat the
runs and compare bits per character on held-out typing prefixes, not perplexity
per token across different tokenizers.
