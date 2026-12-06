# Local predictor experiment, 6 December 2026

**Question:** does replacing the shipping Q4_K_M model improve typing in keyb?
The baseline is the local Qwen GGUF, not a result copied from a leaderboard.

**Subsequent rollout:** LFM3 is now the managed default, with the experimental
bindings pin and full cache reset below. “Shipping” and “pin” in the experiment
refer to the Qwen build at the time. The replay patches are for that older source,
not for the current checkout.

## Results

| Backend | Model | Mean oracle WPM ↑ | Finished | Bits/char ↓ | Upgrade p95 (ms) ↓ | Real-model suite |
|---|---|---:|---:|---:|---:|---|
| — | Seeded PPM only | 23.0 | 5/5 | 3.139 | — | not applicable |
| pin | Qwen2.5-0.5B-Instruct | 42.9 | 4/5 | 1.135 | 96.6 | 7/7 |
| pin | MORENA 0.5B mini | 0.1 | 0/5 | 1.419 | 61.7 | 7/7 |
| pin | LFM2.5-230M | 32.6 | 5/5 | 1.969 | 18.5 | aborted on captured context; latency tested separately |
| exp | Qwen2.5-0.5B-Instruct | 44.6 | 4/5 | 1.135 | 92.6 | 7/7 |
| exp | **LFM3-1.7B-Base** | **54.6** | **5/5** | **1.115** | 129.5 | 5/7; two captured-context failures |

**Keep Qwen as the default; take LFM3 forward for a larger trial.** On the same
experimental backend LFM3 gained 10.0 mean WPM over Qwen, but most of the gap
came from finishing the museum sentence. On the four both completed, LFM3
averaged 56.2 WPM vs Qwen’s 54.6. Its character probabilities were slightly
better, but its download is 2.2× larger and its sampled latency was higher.

MORENA returned timely, nonuniform predictions and passed every integration
test, yet committed just one character per sentence before timing out. Do not
infer a tokenizer bug from that result alone. LFM2.5 completed everything at
a lower speed and had the best sampled latency. Its captured-context test
aborted the process in llama.cpp’s recurrent-memory assertion, not a Rust test
assertion. For LFM3, rebuilding the prefix when the context changed returned
a decode error; the worker fell back to PPM and no LLM upgrade arrived.

These results describe one desktop and five short English sentences without
captured context. They are not a general model ranking. Before changing the
default, repeat with more unseen typing targets, mixed case/punctuation and
captured replies, and more latency samples on target hardware.

## Captured-context follow-up

In a second isolated build, [this one-line cache-reset change](recurrent-reset.patch)
cleared the full model memory before rebuilding a prefix, instead of removing
all token ranges by sequence. With this change, **LFM3 passed all 7/7
real-model tests**, including changing and clearing a captured reply and
restoring custom instructions. Qwen and LFM2.5 also passed 7/7 on this build. LFM3’s sampled p95 was
129.6 ms, still over the 80 ms target. Apply this patch *after* the backend
patch to replay the follow-up. The table above measures the first build;
we did not substitute post-fix test passes into the original benchmark.

## Method

- One Linux desktop, Ryzen 7 5800X3D, CPU inference, eight inference threads.
  Release builds in the repository’s Nix development shell. Jobs ran serially.
  Production defaults: 4096 shared context cells, 32 branches, built-in English
  prompt, flat English alphabet, 5% PPM blend. No captured reply or personal model in the WPM and bits/character runs.
- **Oracle WPM:** unmodified steering and timing, five existing held-out English
  sentences, same seeds, fresh model per sentence, online learning enabled.
  The same 90 simulated seconds per sentence applies to all rows (the example’s
  optional timeout; default is still 600). A pilot Qwen run stalled on the
  museum sentence for the full 600 s; 90 s still allows even the longest
  sentence to finish at ~10 WPM. The pilot is excluded from the comparison.
  Incomplete attempts keep their actual partial-progress WPM in the mean.
  WPM counts five characters per word; this is a simulated steerer, not user
  typing speed. See the [per-sentence measurements](2026-12-oracle.csv).
- **Quality without the deadline:** the example’s `score` mode takes the
  probability actually assigned to each of the 352 intended characters,
  waits for an upgrade, and averages `-log2(p)` (lower is better). This is
  the *deployed blend*, including PPM smoothing, not raw token perplexity.
  No steering, learning or chat template in this measurement.
- **Latency:** the existing real-model test’s request-to-upgrade p95, i.e.
  the slowest of eight sequential requests with 2 ms polling. This is a small
  diagnostic, not a production latency percentile; the spec target is 80 ms
  and the test allows 160 ms. The CSV's upgrades/predict column counts
  delivered upgrades divided by all predict calls, including lookahead. It is
  **not** the percentage of frames served from fallback.
- **Two builds:** `pin` = Cargo.lock’s llama-cpp-2 / sys 0.1.150;
  `exp` = [Rust bindings feebf11b](https://github.com/utilityai/llama-cpp-rs/commit/feebf11b8f06f7bdac44a101bc226cb785920b66)
  with [llama.cpp cd959bae](https://github.com/ggml-org/llama.cpp/commit/cd959bae99ff4bed22bef2604f45241c09bbb8c8).
  LFM3 failed to load on `pin`. The experiment used an isolated build with
  the tokenizer API ported to the new bindings. To reproduce that build,
  apply [the replay patch](lfm3-backend.patch) in a scratch checkout before
  running the [shortlist commands](../prediction-model-shortlist.md#first-comparison).
  The experiment itself did not change the default.

## Inputs

All model sizes below are on-disk bytes, not runtime memory. The three
candidate downloads were SHA-256 checked against their publishers’ GGUF file
metadata. Use the existing managed Qwen file for the control.

| Model | Q4_K_M artifact | Bytes | SHA-256 |
|---|---|---:|---|
| Qwen2.5-0.5B-Instruct | managed default | 491400032 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| MORENA 0.5B mini | [vamboai, 6ad2206d](https://huggingface.co/vamboai/morena-0.5b-mini-gguf/blob/6ad2206dc745203a630e2ca8fb7d0a893a0a26bd/morena-0.5b-mini-Q4_K_M.gguf) | 326191040 | `05225b3f228773b0bcce33d8b95ae0a5ce926d7623589640218b90ea80f8ce77` |
| LFM2.5-230M | [LiquidAI, 03502067](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/blob/03502067c64ce32ac4fe87b0cec0310a1a13d3e9/LFM2.5-230M-Q4_K_M.gguf) | 153406304 | `7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062` |
| LFM3-1.7B-Base | [mradermacher, d38a4ad4](https://huggingface.co/mradermacher/LFM3-1.7B-Base-GGUF/blob/d38a4ad4d8c96fe96100848c5bc0cc058c4f298b/LFM3-1.7B-Base.Q4_K_M.gguf) | 1099627936 | `516b249424778cf3ab61dca89fd12a8da7cea6ba5fa863c6b07a7be68a2d6884` |

**Olmicro-450M-Base:** not benchmarked. [Ai2’s checkpoint](https://huggingface.co/allenai/olmicro-450m-base)
is not GGUF. The Hub search for Olmicro with the GGUF filter returned no models,
and neither tested backend registers that hybrid architecture. Missing runtime
support is not a quality result.
