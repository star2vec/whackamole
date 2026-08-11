# Automata × Agent Harnesses: The Full Map

*A deep-dive for someone with a formal languages background asking: is there anything left to do here?*

---

## 0. The one-paragraph version

There are four distinct ways an automaton can relate to an LLM agent system, and they have wildly different maturity levels: **inside the decoder** (solved, production-grade), **as the harness skeleton** (saturated engineering, no interesting theory left), **watching the agent from outside** (active research, 2025–26 papers, real gaps), and **inside the model's activations** (active interp research on toy languages, essentially untouched for real harnesses). The composition of the last two — probing whether the model internally tracks the harness's automaton state, and using that as a monitor — is where I could not find direct prior work, and it's where your specific skill set (automata theory + mech interp) is an actual edge.

---

## 1. Quadrant A: Automata inside the decoder (constrained decoding)

**The idea.** At each generation step, the LLM produces logits over ~100k tokens. If you want output guaranteed to match a regex or grammar, you compile the spec into an automaton, track which state you're in, and mask out every token that would leave the language. Regex → **DFA**; JSON Schema → regex → DFA; full context-free grammars (SQL, code) → **pushdown automaton**, since CFGs need a stack.

**The subtlety that made it hard** (and why it's now solved): the automaton is defined over *characters* but the model emits *tokens*, which are arbitrary multi-character chunks that don't align with automaton transitions. XGrammar's contribution was splitting tokens into context-*independent* (accept/reject decidable from the top stack symbol alone, precomputable and cached) vs. context-*dependent* (need the full stack at runtime), plus a persistent tree-structured stack. Result: near-zero overhead PDA-constrained generation, now shipped inside vLLM and most serving stacks.

**Verdict: dead horse.** Your "even PDAs" instinct was right — and a systems team already executed it well. There is polishing work (semantic constraints beyond syntax, whether masking hurts distribution quality — see the guided-decoding-in-RAG literature), but nothing where an individual outsider wins.

## 2. Quadrant B: Automata as the harness skeleton (FSM orchestration)

**The idea.** Model the agent workflow itself as a state machine: states = phases (plan → act → reflect → done), the LLM's output picks transitions, tools hang off states. Statecharts (Harel) add hierarchy and history states. This is literally what LangGraph is, and there are a dozen open-source variants (fsm_llm, LLM-State-Machine, AgenticStateMachines) plus endless blog posts.

**Why it's saturated:** the automaton here is doing nothing theoretically interesting — it's a config format. Nobody proves anything about these FSMs; they're just tidier if/else. Building framework #13 teaches you engineering, not research, and gets zero attention.

**Verdict: dead horse** for research purposes. (Fine to *use* one as infrastructure for the directions below.)

## 3. Quadrant C: Automata watching the agent (runtime enforcement)

**The idea.** Don't constrain the tokens, don't structure the loop — instead, observe the *trace* of actions (tool calls, file writes, sub-agent spawns) and run it through a monitor automaton compiled from safety rules. Block or reroute when the monitor rejects. This imports the classical **runtime verification** field (LTL → monitor automata) into agents.

**State of the art, honestly assessed:**

- **AgentSpec (ICSE 2026)** — a DSL of trigger/check/enforce rules over agent events. Effective, but the rule language is essentially *regular*: per-event predicates plus simple sequencing.
- **ProbGuard (2025)** — *predictive*: models the agent as a probabilistic transition system and uses probabilistic model checking to estimate the chance a safety violation is reachable in the next k steps, intervening before the bad action. The most theoretically ambitious of the bunch.
- Classical adjacent work: **SafeTree** does tree-structured policies for microservice call graphs; **symbolic visibly pushdown automata** (D'Antoni & Alur, CAV'14) handle nested words over infinite alphabets — built for XML/program traces, never applied to agent traces.

**The real gap you're positioned for:** agent traces are *nested*, not flat. A sub-agent spawns, does things, returns; a tool call opens, produces a result, closes; skills load and unload. That's call/return structure — precisely what regular languages provably cannot capture (pumping lemma, unbounded nesting depth). The theoretically correct object is a **nested word / visibly pushdown automaton**: make spawn/call the push letters, return the pop letters, and you get properties like *"no network egress anywhere inside the dynamic scope of an untrusted-input sub-agent, at any nesting depth"* — inexpressible for a finite-state monitor, trivially expressible for a VPA, and VPAs keep the closure properties and decidable inclusion that full PDAs lose (so you can compose policies and check them against each other). Nobody I can find has built this for LLM agent harnesses. Related-but-different: the **process mining** community (Petri nets, conformance checking, van der Aalst school) is just starting to touch agent logs ("agentic process mining", PMAx 2026) — they mine models *from* traces rather than enforcing hand-written policies, and they come from BPM, not agents.

**Verdict: alive.** Young papers, no dominant tool, and the nesting observation is a real, defensible wedge that rewards actually knowing the Chomsky hierarchy.

## 4. Quadrant D: Automata inside the model (the interp side)

This is the quadrant that intersects your mech interp interest, so here's the fuller picture:

- **Transformers Learn Shortcuts to Automata (Liu et al., ICLR 2023).** Simulating a T-step automaton seems to need depth T (recurrence), but transformers are parallel. Via Krohn–Rhodes decomposition, they show O(log T)-depth "shortcut" solutions exist, transformers find them — and these shortcuts are statistical and brittle out-of-distribution. Moral: models *represent* automaton state but not the way an automaton computes it, and the representation degrades on longer/weirder sequences.
- **Belief state geometry (Shai et al., NeurIPS 2024).** Train on HMM output; the residual stream linearly embeds the geometry of the *belief simplex* — the model tracks not just the state but a probability distribution over states, including fractal structure of the belief-update map. This is the strongest evidence that "the model internally runs an automaton-like tracker" is a well-posed, probeable claim.
- **FSAs inside transformers with CoT (2025)** — extracts explicit automaton structure from models doing state tracking with chain-of-thought.
- **The 2026 near-neighbors** (important for the novelty question): one paper predicts *tool-calling hallucinations* from internal activations in the generation forward pass (86% accuracy, real-time) — internals-as-monitor, but the target is "will this tool call be wrong", not automaton state. Another does representational evaluation of an LLM agent in a grid world — probes spatial/goal encodings, not workflow state. A third ("just-in-time task representations") shows in-context task state is encoded *sporadically at key tokens* and fades over long generations — highly relevant supporting evidence that harness-state tracking might be fragile, and fragile is exactly what makes a monitor useful.
- Meanwhile, **activation probes as safety monitors** generally is a hot, crowded area: Anthropic's sleeper-agent probes, deception probes, and ICLR 2026 work showing *obfuscated activations can bypass latent-space monitors*. So "probe activations to monitor agents" is emphatically not novel in itself.

## 5. So: has *your* idea been done?

The specific composition — **an agent running under a harness whose legal behavior is an explicit automaton; probes trained to decode the current automaton state from the residual stream; probe/harness disagreement used as a predictor of imminent protocol violations** — I could not find after searching from five angles (interp, agent safety, runtime verification, process mining, task-representation probing). The nearest neighbors each miss a piece: hallucination-from-internals has the monitor but no automaton; belief-state geometry has the automaton but toy processes and no agent; grid-world probing has the agent but spatial state; deception probes have the safety framing but a different target.

**Honest caveats, because you asked for brutal:**

1. **I cannot prove a negative.** Web search ≠ exhaustive lit review. Before investing weeks, spend 30 minutes on Semantic Scholar / arXiv with queries like *"probing workflow state agent"*, *"protocol state residual stream"*, *"activation monitor tool use state machine"*, and check citations of the Shai and tool-hallucination papers. Set an arXiv alert.
2. **The delta from existing work is modest, not revolutionary.** A reviewer could say "probing task state, but for harnesses" is incremental over the grid-world and hallucination papers. As a *hackathon/portfolio project* this doesn't matter — the composition and the monitor payoff are compelling. As a *paper*, you'd need the money result (disagreement → violation prediction) to actually land.
3. **The trivial-positive trap is the main scientific risk.** If the harness state is literally printed in the prompt ("STATE: AWAITING_AUTH"), probing it is meaningless — you're reading the context window, not a computation. The design must make state *latent*: derivable from history but never stated. Your automata background is load-bearing here — Myhill–Nerode gives you the canonical answer to "what should the probe classes be": the states of the *minimal* DFA are exactly the equivalence classes of histories, so probing them is well-posed, and the interesting failure prediction is "the model conflates two histories the Nerode congruence distinguishes."
4. **The field moves fast.** Latent-space monitoring is trendy; the window on this composition is maybe 6–12 months. That's an argument for doing the small version now, not the perfect version later.

## 6. Directions, ranked for you

**D1 — Probe the protocol state (best fit; hackathon-scale start).**
Take an open-weights model (Qwen/Llama class) in a scaffolded loop with an explicit workflow DFA where state is implicit (e.g., an auth-then-act tool protocol, or a multi-step form-filling flow). Log residual stream per turn/layer. Train linear probes → predict the harness's current state. Measure: decodability by layer, degradation with trajectory length (the shortcuts paper predicts degradation!), OOD transfer to unseen tasks over the same automaton, and the headline: does probe/harness *disagreement* predict protocol violations a step early, and at what ROC? Deliverable: a monitor that costs one matrix multiply. Every follow-up (which heads carry the state, does the belief-simplex geometry appear, do violations look like "shortcut" failures) is a paper-shaped extension if you ever want one.

**D2 — VPA monitors for nested agent traces (systems flavor).**
Define the visibly pushdown alphabet over harness events (spawn/return, call/result), write 5–10 scoped policies that are provably inexpressible as regular monitors, implement the monitor over real harness logs (MCP traces, agent frameworks), compare expressiveness and overhead against AgentSpec-style rules. Contribution: "agent trace safety needs exactly visibly-pushdown power — here's why regular is too weak and context-free is undecidable-for-composition." Smaller audience, but a clean, defensible claim.

**D3 — Conformance checking on agent logs (data-mining flavor).**
Mine automata/Petri nets from thousands of agent runs (e.g., SWE-bench trajectories), then flag runs that diverge from the mined model and test whether divergence predicts task failure. Bridges process mining and agents; the BPM community is just arriving, so a fast mover wins. Least dependent on interp skills.

**D4 — Belief-state geometry in agentic settings (most academic).**
Extend Shai et al. from HMM emissions to an agent's observation stream. Beautiful if it works, highest risk, longest timeline — and it's another paper, which you said you didn't want.

## 7. Bottom line

Not a dead horse — a horse with two dead legs (quadrants A and B) and two live ones (C and D). Avoid anything that generates tokens or orchestrates loops; those races are over. The live edge is automata as *specifications checked against agent behavior* — externally (VPA monitors, conformance) or internally (probes against the minimal DFA). Do D1 small and fast: one automaton, one model, one plot showing probe-harness disagreement predicts violations. If that plot is real, you have the rare project that is simultaneously a hackathon demo, a safety tool, and an interp result — and if it's null, that's cheap to learn and D2 is waiting.
