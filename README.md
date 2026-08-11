# whackamole

**Linear probes for agent harness state.** Does an LLM agent internally track
which state of its harness's protocol automaton it is in? States pop up along
a trajectory; we observe whether the residual stream sees them too.

Probe labels come from the minimal DFA of the protocol (Myhill–Nerode classes),
which makes them canonical rather than hand-picked — and makes probe errors
*constructive*: a conflated state pair implies a distinguishing suffix, i.e. a
concrete future where the agent should misjudge legality.

Status: v0 in progress — target is a single figure (per-layer probe accuracy +
confusion matrix, with lexical-leakage control). See `PLAN.md`.

## Layout

- `whackamole/protocol.py` — protocol DFAs + Nerode-class labeling
- `whackamole/gen.py` — latent-state trajectory generation
- `whackamole/cache.py` — activation caching (prefill only)
- `whackamole/probe.py` — probes, eval, figures
- `docs/background.md` — research context and related work
