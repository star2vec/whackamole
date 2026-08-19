# whackamole

**Linear probes for agent harness state.** Does an LLM agent internally track
which state of its harness's protocol automaton it is in? States pop up along
a trajectory; we observe whether the residual stream sees them too.

Probe labels come from the minimal DFA of the protocol (Myhill–Nerode classes),
which makes them canonical rather than hand-picked — and makes probe errors
*constructive*: a conflated state pair implies a distinguishing suffix, i.e. a
concrete future where the agent should misjudge legality. (That pitch has an
asterisk now; see finding 4.)

Write-up: [<a href="https://www.lesswrong.com/posts/LzeZW9PvR6Njc9ngr/whack-a-mole-with-a-broken-hammer-does-a-model-internally">LessWrong article</a>]. Model: Qwen2.5-1.5B-Instruct, prefill
only. ~4,000 latent-state trajectories, 66k labeled positions.

## Findings

1. **The state is tracked.** Probe accuracy 0.886 vs 0.769 for a TF-IDF
   lexical baseline and 0.200 majority (`figures/probe_v0.json`). On
   bag-ambiguous positions — where only event *order* determines the state —
   any order-blind method caps at 0.604; the probe scores 0.808
   (`figures/bag_analysis.json`). Controls: untrained-model baseline
   (`figures/random/`), Hewitt–Liang selectivity (layer 4 has the best raw
   accuracy but the worst selectivity; downstream work uses layer 18 —
   `figures/control_task.json`), full-depth sweep (`figures/layersweep.json`),
   replication on a differently-worded rules+tools corpus (`figures/rules/`).

2. **Except the counter.** anon2↔locked (two failures vs. three-so-locked)
   sits at chance on the ambiguous slice (0.508) at every layer, and stating
   the three-strikes rule in the system prompt does not fix it (0.56).
   Recognizable states are tracked; the modular count is not represented.

3. **Untracked belief drifts toward the absorbing state.** Final-position
   accuracy by post-event read-tail length: true anon2 falls 0.82 → 0.34 →
   0.10 while true locked rises 0.59 → 0.86 → 0.96 (`docs/witness.md`, W1
   Run 2). Quiet sessions increasingly read as locked, whether or not they
   are.

4. **The probe's errors are nobody's beliefs.** The planned payoff — probe/
   harness disagreement as a violation predictor (`docs/witness.md`) — was
   killed by a preregistered reliability check: two probes trained on
   disjoint halves agree on only 0.338 of the deployed probe's misreads
   (bar: 0.80; `figures/witness_reliability.json`). Exhaustive sweep over
   all 29 confusion cells: max agreement 0.623, zero pass
   (`figures/reliability_map.json`). The misreads are classifier noise, not
   model beliefs — made with 0.79–0.93 confidence. Split-half reliability
   should precede any use of probe disagreements as signals.

## Layout

- `whackamole/protocol.py` — protocol DFAs + Nerode-class labeling
- `whackamole/gen.py` — latent-state trajectory generation (no state names
  ever rendered; enforced by `tests/test_leakage.py`)
- `whackamole/cache.py` — activation caching (prefill only)
- `whackamole/probe.py` — probes, eval, figures
- `whackamole/bagcheck.py` — order-sensitivity vs. the bag ceiling
- `whackamole/control_task.py` — selectivity control
- `whackamole/layersweep.py` — all-layer emergence sweep
- `whackamole/witness*.py` — the behavior experiment: gates, selection,
  reliability
- `whackamole/reliabilitymap.py` — split-half reliability over all confusion
  cells
- `docs/background.md` — research context; `docs/LITERATURE.md` — novelty
  check; `docs/witness.md` — the payoff experiment's design and post-mortems

`data/` (trajectories, activations, frozen probes) is gitignored — regenerate
via `gen.py` → `cache.py` → `probe.py`; each module has a CLI with defaults.

## Status

v0 complete. The behavior experiment is intentionally not run (finding 4).
Natural follow-ups: activation patching on the tracked states, a model-scale
ladder for the counting failure, drift on real harnesses.
