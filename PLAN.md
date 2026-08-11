# whackamole — v0 plan (harness-state probes)

*Goal of v0: one confusion matrix. Everything else is conditional on what it shows.*

## What you're building (one sentence)

A pipeline that runs scripted agent trajectories through a small open-weights model, caches residual-stream activations, and trains linear probes to predict the Nerode class of the history — no agent autonomy, no generation, no monitor yet.

## Key realization that makes v0 cheap

For the probe experiment, the model never needs to *act*. You script the trajectories (legal and illegal event sequences rendered as realistic tool-use transcripts), and you only need **forward passes (prefill)** — no token generation. Prefill is fast even on a laptop, and `output_hidden_states=True` in HuggingFace transformers gives you every layer's residual stream in one pass. Generation only enters at Phase 4 (witnesses), which is conditional.

## Stack

- Python + `uv`, PyTorch with MPS backend, `transformers`, `scikit-learn`, `matplotlib`.
- Model: **Qwen2.5-1.5B-Instruct** (fp16 ≈ 3 GB) as default. If your M1 has 8 GB RAM, drop to Llama-3.2-1B or Qwen2.5-0.5B; if 16 GB, Qwen2.5-3B is comfortable. You do NOT need a big model — 1–3B is the interesting regime anyway (more likely to show conflations).
- No TransformerLens needed for v0; plain HF hooks / hidden_states are enough. (nnsight later if you want patching.)
- Escape hatch: if MPS is painful, the whole heavy pass fits in a free Colab T4 session.

## Repo structure

```
whackamole/
  protocol.py   # DFA definition + Nerode labeler (source of truth for labels)
  gen.py        # trajectory generator → rendered transcripts + state labels
  cache.py      # forward passes, residual caching (per event-boundary token)
  probe.py      # linear probes per layer, eval, confusion matrices
tests/          # leakage grep, DFA unit tests, split integrity, balance
# witness experiments (phase 4, conditional) get a module only if phase 4 opens
```

## Phases & realistic time (part-time, evenings/weekends)

**Phase 0 — environment (1 evening).** uv env, torch-MPS sanity check, model downloads, one forward pass with hidden states.

**Phase 1 — protocol + generator (0.5–1 day).** Define the DFA in code (the auth protocol: unauthenticated/failed-counts, authenticated, locked — 4–6 states). Write the labeler: run any event sequence through the DFA → state per position. Render events as realistic transcripts (tool-call JSON, results) **without ever printing the state** — this is the one thing to be paranoid about. Vary surface forms (paraphrases, distractor events) so the probe can't cheat on lexical cues. Generate ~3–5k trajectories, 10–25 events each, balanced across states.

**Phase 2 — activation caching (0.5 day code; hours of compute).** Batch prefill all trajectories; save the residual vector at each *event boundary* token (not every token), at ~6 evenly spaced layers (not all layers). Disk math: 5k traj × 20 events × 6 layers × 1536 dims (Qwen2.5-1.5B hidden size; 3B would be 2048) × fp16 ≈ **1.8 GB** — fine. (All layers × all tokens would be ~50× that; don't.) M1 prefill for a 1.5B model runs roughly a few hundred tokens/sec. Realistic tool-call renderings run ~40–80 tokens/event, so the corpus is ~3–8M tokens, not ~1M → naively **2–7 hours**. Phase 1 must measure tokens/event empirically, record it in dataset metadata, and size the corpus (trajectory count × length) so prefill stays under the 4 h local-compute budget (CLAUDE.md); trim trajectory count before trimming per-state balance. *Measured 2026-08-11 (base M1, 16 GB): 4,000 trajectories = 3.37M tokens (50.7 tokens/position, median 798/trajectory), prefill 418 tok/s at batch 4 when cold → 2.24 h projected, but the full pass sustained only ~124 tok/s (thermal throttling) → ~7.5 h actual; budget future full passes at ~150 tok/s sustained, not the cold burst rate. 66,536 probe positions × 6 layers × 1536 fp16 ≈ 1.2 GB on disk.*

**Phase 3 — probes + the plot (0.5–1 day).** Logistic regression per layer on cached vectors (sklearn, trains in minutes). Outputs: accuracy-by-layer curve, confusion matrix, accuracy vs. trajectory position (does it degrade with length?), and the cheat-check: a probe trained on a bag-of-words baseline of the transcript — if the text baseline matches the activation probe, your state is leaking lexically and Phase 1 needs fixing.

**Phase 4 — conditional branches.**
- Confusions exist → witness experiments: for each conflated state pair, compute distinguishing suffixes from the DFA (product construction), steer the model down them with generation, measure violation rates. Generation on M1 at 1–3B ≈ 20–50 tok/s; a few hundred short rollouts = **an evening of compute**, 1–2 days of work.
- Probe near-perfect → stress until it breaks: longer trajectories (50–100 events), heavier distractors, a protocol needing counting (mod-3 states) or the locked-counter pushed higher.

**Total to first confusion matrix: ~1 focused week part-time.** Weekend if you go hard. Witnesses add another few days *if* they're on the table.

## M1 verdict

Yes, comfortably, for the v0 as scoped: 1–3B model, fp16, prefill-dominant workload, `torch.no_grad()`, small batches (4–8). What the M1 *can't* do well: 7B+ with full activation caching, or thousands of long generation rollouts — by the time you need that, use Colab or a cheap cloud GPU for a day.

## Definition of done for v0

One figure: per-layer probe accuracy + confusion matrix on held-out trajectories, with the lexical-baseline control passing. That figure decides everything downstream. Do not build the monitor, the VPA, or the dashboard before it exists.
