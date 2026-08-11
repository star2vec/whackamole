# whackamole — instructions for coding agents

Linear probes that test whether an LLM agent internally tracks the state of its
harness's protocol automaton. Probe labels = states of the minimal DFA
(Myhill–Nerode classes). Downstream (conditional) payoff: probe/harness
disagreement as an early-warning monitor, and probe confusions compiled into
distinguishing-suffix red-team cases.

Read PLAN.md before writing any code. docs/background.md has the research
context; you rarely need it for implementation tasks.

## Scope discipline (the most important section)

- v0 ends at ONE figure: per-layer probe accuracy + confusion matrix on
  held-out trajectories, with the lexical-baseline control passing.
- Do NOT build (even if it seems natural): the runtime monitor, witness/suffix
  experiments, VPA/nested-word anything, dashboards, multi-model or
  multi-protocol support, config frameworks. These are conditional on the v0
  figure. If asked to build one, check PLAN.md phase gating first and push back.
- Prefer boring, flat code. No abstractions for hypothetical future needs.

## Hard experimental invariants (violating these silently ruins the science)

1. **State stays latent.** No rendered transcript may ever contain a state
   name, state id, or any string derived from the DFA state. The state must be
   inferable only from event history. Add/keep a test that greps every
   generated transcript for state-identifying strings.
2. **Vary surface forms.** Event renderings must use multiple paraphrases and
   distractor events, so probes can't key on lexical shortcuts.
3. **Always run the leakage control.** Bag-of-words/TF-IDF probe on raw
   transcript text, same split. If it matches the activation probe, the result
   is void — fix generation, don't report.
4. **Split by trajectory, never by position.** No trajectory may contribute
   positions to both train and test.
5. **Balanced classes** across DFA states in train and eval, including SINK.

## Technical defaults

- Model: Qwen/Qwen2.5-1.5B-Instruct, fp16, device="mps", torch.no_grad(),
  prefill only (no generation in v0), output_hidden_states=True.
- Cache residuals ONLY at event-boundary tokens, at ~6 evenly spaced layers.
  Save as .npy/.safetensors under data/activations/ (gitignored).
- Probes: sklearn LogisticRegression (multinomial), standardized features,
  report held-out accuracy per layer + confusion matrix. No deep probes in v0
  (a probe that needs depth is a finding, not a default).
- Env: uv; Python 3.11+. Keep deps minimal: torch, transformers, scikit-learn,
  numpy, matplotlib.
- Everything must run on an M1 Mac (8–16 GB). Batch size small (4–8). If a step
  would need >4 h locally, stop and flag it instead of silently scaling up.

## Repo layout

whackamole/protocol.py   # DFA + Nerode labeling (source of truth for labels)
whackamole/gen.py        # trajectory generation + rendering (leakage rules live here)
whackamole/cache.py      # forward passes, activation caching
whackamole/probe.py      # probe training/eval, figures
tests/                   # leakage grep test, DFA unit tests, split-integrity test
data/                    # gitignored
