# Literature: novelty check + methodology sources

*Compiled 2026-08-11. Every arXiv ID below was resolved and read (abstract at
minimum; full text where marked). Citation walks covered the 2025–2026 papers
citing each anchor.*

The novelty question decomposes into three ingredients:

- **(a)** probe labels = states of an explicit protocol/workflow automaton
  (Nerode classes),
- **(b)** an LLM agent/harness setting where the state is latent in the
  transcript (inferable only from event history),
- **(c)** probe/harness disagreement used to predict violations, or probe
  confusions compiled into distinguishing-suffix red-team cases.

## Verdict: ADJACENT — not scooped, but the neighborhood is dense

No single work found with (a)+(b)+(c). The must-cite-and-differentiate set is
below. The space is moving fast: roughly a dozen 2026 preprints probe agent
internals for safety-relevant signals; none uses an explicit automaton as the
probe target, and none has the disagreement-monitor or distinguishing-suffix
payoff.

**Risk note we carry into the science:** the closest work (2607.11953,
Appendix E, verified in full text) found *frozen* Qwen2.5-3B/7B probe at
near-chance (0.03–0.51) for hidden-automaton state — but on synthetic mod-k /
group automata whose alphabet was deliberately relabeled to arbitrary tokens.
whackamole's bet is that a naturalistic, pretraining-familiar protocol
(login/logout/read/write) is tracked where semantics-stripped automata are
not. A null result is possible and informative; a lexically-leaky positive
would be worse than an honest null, which is why the leakage controls are
non-negotiable.

## Closest neighbors (must cite, must differentiate)

- **Allchin, "When Does Reward Teach State? A Hidden-Automaton Instrument and
  a Group-Language Warning Signal," arXiv:2607.11953 (2026, single-author
  preprint; full text verified).** Linear probes test whether RL policies
  (GRU/transformer) track a hidden finite automaton's state; a transition-table
  property (permutation/group structure) predicts state-learning failure;
  Appendix E ports the instrument to frozen + LoRA'd Qwen2.5-3B/7B with no-CoT
  natural-language tool I/O over a relabeled alphabet, probing the residual
  stream at action tokens. **(a) yes; (b) partial (appendix-only, synthetic
  automaton, semantics-stripped alphabet); (c) no** — no Nerode/minimal-DFA
  framing, no monitoring, no red-teaming (confirmed by full-text search).
  *Delta: we probe a frozen production-style LLM over a naturalistic harness
  protocol with paraphrase/distractor leakage discipline, label with minimal-DFA
  Nerode classes, and build the (c) payoffs they lack.*
- **Vafa, Chen, Kleinberg, Mullainathan, Rambachan, "Evaluating the World
  Model Implicit in a Generative Model," NeurIPS 2024, arXiv:2406.03689.**
  Myhill–Nerode-inspired *behavioral* metrics for whether a generative model
  has recovered a DFA world model. **(a) partial (Nerode framing, behavioral
  only); (b) no; (c) no.** *Delta: we move the Nerode construction from output
  behavior into activation probes, in an agent harness.*
- **Li, Guo, Andreas, "(How) Do Language Models Track State?"
  arXiv:2503.02854 (2025).** Probes LMs for the latent state of permutation
  composition. **(a) yes (group state); (b) no agent/harness; (c) no.**
  *Delta: harness protocol vs. algebraic toy task; monitor/red-team payoffs.*
- **Li, Hopkins, Bau, Viégas, Pfister, Wattenberg, "Emergent World
  Representations" (Othello-GPT), ICLR 2023, arXiv:2210.13382.** Probes decode
  latent board state at move boundaries from a move-sequence model; causal
  edits validate. **(a) partial (board, not automaton); (b) latent-state
  analogue, no agent; (c) no.** *The closest published template for our
  design: probe at event boundaries, causal edit as the post-v0 upgrade.*
- **Healy, Srinivasan, Madathil, Wu, "Internal Representations as Indicators
  of Hallucinations in Agent Tool Selection," arXiv:2601.05214 (2026).**
  Single-forward-pass internal-representation detector for tool-selection/
  parameter/bypass hallucinations (≤86.4%). **(a) no automaton; (b) yes;
  (c) partial (per-call error detection, no harness-state disagreement).**
  *Delta: our labels are history-dependent protocol states, not per-call
  error categories.*
- **Wang, Poskitt, Wei, Sun, "ProbGuard," ASE 2026, arXiv:2508.00500.**
  Abstracts agent executions into symbolic states, learns a DTMC, intervenes
  when P(remain safe) drops. **(a) partial (external behavioral model);
  (b) no internals; (c) yes, but from traces, not activations.** *Delta: our
  monitor reads the model's internal state estimate; disagreement with the
  harness is the signal — the activation-side complement of ProbGuard.*
- **Wang, Poskitt, Sun, "AgentSpec," ICSE 2026, arXiv:2503.18666.** DSL of
  trigger/predicate/enforcement rules over agent events; external, rule-based.
  **(a) no; (b) setting only; (c) no (reactive enforcement).** *Cite as the
  harness-side enforcement baseline our monitor would sit beside.*

## The 2026 "probe agent internals for safety signals" cluster

All have (b) and a partial (c)-flavor; none has (a). Cite as the baseline
family that establishes feasibility of activation monitoring in agent settings.

- **arXiv:2605.06890** "Beyond the Black Box: Interpretability of Agentic AI
  Tool Use" — SAE features + probes for tool necessity / next-action risk.
- **arXiv:2605.27690** "TRACES" — learned trajectory-risk states from hidden
  representations of an observer LLM; proactive violation flagging. *Nearest
  on the (c) side; differentiate: learned risk latents vs. explicit DFA
  labels, observer model vs. the agent's own residual stream.*
- **arXiv:2608.02657** — linear probes detect indirect-prompt-injection
  exposure (>90% AUROC); probe-gated defense.
- **arXiv:2605.25310** — tool-call dependency graphs linearly decodable in
  agent residual streams (uses Hewitt–Liang controls).
- **arXiv:2605.07990** — tool-calling readable/steerable as an activation
  direction.
- **arXiv:2608.00218** "PRISMS" — sparse MLP neurons flag tool misuse
  pre-generation.
- **arXiv:2607.06503** — probe cascade aborts doomed agent episodes early.
- **arXiv:2511.00554** — red-teams activation probes themselves (inverted
  (c): attacks the probe rather than compiling probe confusions into cases).

## Foundations (the automaton-in-transformer line)

- **Shai, Marzen, Teixeira, Oldenziel, Riechers, "Transformers represent
  belief state geometry in their residual stream," NeurIPS 2024,
  arXiv:2405.15943.** Residual stream linearly embeds the belief simplex over
  a synthetic HMM's hidden states. **(a) partial; (b) latency only; (c) no.**
  *The theoretical ancestor: makes "the model runs a latent state tracker" a
  well-posed linear-probe claim.*
- **Liu, Ash, Goel, Krishnamurthy, Zhang, "Transformers Learn Shortcuts to
  Automata," ICLR 2023, arXiv:2210.10749.** Shallow transformers simulate
  FSAs via O(log T) shortcuts that are brittle OOD. *Predicts our
  probe-accuracy-vs-trajectory-length degradation; capacity result, no
  probing of pretrained LLMs.*
- **Zhang, Du, Jin, Fu, Jin, "Finite State Automata Inside Transformers with
  Chain-of-Thought," arXiv:2502.20129 (2025).** Maps late-layer MLP neurons
  to FSA states on synthetic state tracking with CoT. **(a) yes; (b) no
  (CoT externalizes state; no harness); (c) no.**
- **Li, Campbell, Chan, Lampinen, "Just-in-time and distributed task
  representations in language models," arXiv:2509.04466 (2025).** In-context
  task representations come online sporadically at key tokens. *Supports the
  event-boundary-token caching choice; also a warning that state signals may
  be temporally local.*
- **arXiv:2603.21399** — Myhill–Nerode theorem for bounded interaction
  (POMDP quotients); theory only, no probing. Background citation for the
  Nerode framing.

## Methodology to steal

- **Hewitt & Liang, "Designing and Interpreting Probes with Control Tasks,"
  EMNLP 2019, arXiv:1909.03368.** Pair the real probe task with a control
  task (labels from a fixed random mapping of input identity; learnable only
  by memorization); report *selectivity* = real − control accuracy; linear
  probes maximize selectivity. **For us:** control = fixed random map from
  surface event rendering (event type × paraphrase variant) → state label
  with the true label marginals, same trajectory-grouped split, per layer.
  Second, project-specific control: relabel trajectories with a *different
  random same-size DFA over the same alphabet* — if that decodes equally
  well, the probe is computing state from retrievable event history rather
  than reading a state the model tracks.
- **Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances,"
  Computational Linguistics 48(1) 2022, arXiv:2102.12452.** Decodability ≠
  use; probe capacity and dataset size confound; demand baselines. **For
  us:** add an untrained (random-init) Qwen baseline with identical probes
  and split next to the TF-IDF control.
- **Alain & Bengio, arXiv:1610.01644.** Linear probes per layer; the layer
  profile *is* the finding. **For us:** the per-layer accuracy curve as the
  primary figure format.
- **Voita & Titov, "Information-Theoretic Probing with MDL," EMNLP 2020,
  arXiv:2003.12298.** MDL folds probe capacity into the metric. **For us:**
  the stock answer to "why only linear probes"; cheap upgrade if pushed.
- **Elazar, Ravfogel, Jacovi, Goldberg, "Amnesic Probing," TACL 2021,
  arXiv:2006.00995.** High probe accuracy with zero behavioral role is
  common. **For us:** v0 claims only "linearly decodable"; any "the agent
  *uses* this" claim needs the ablation follow-up (post-v0).
- **Poliak et al., "Hypothesis Only Baselines in NLI," *SEM 2018,
  arXiv:1805.01042** (companion: Gururangan et al., NAACL 2018,
  arXiv:1803.02324). Surface-only baselines expose artifact leakage. **For
  us:** the BoW/TF-IDF control is exactly this; publish the baseline in the
  same table; baseline-too-strong → fix generation, never report.
- **Saeb, Lonini, Jayaraman, Mohr, Kording, GigaScience 2017** (general
  form: **Kaufman, Rosset, Perlich, ACM TKDD 2012**). Record-wise CV inflates
  accuracy via subject identity shortcuts. **For us:** the citation for
  trajectory-wise splitting (sklearn `GroupShuffleSplit` on trajectory id).
- **MacDiarmid et al., "Simple probes can catch sleeper agents," Anthropic
  Alignment Science blog, 2024.** Linear defection probes on middle-layer
  residuals. **For us:** mid-layer default matches the ~6-evenly-spaced-layers
  plan; borrow their caveat that scripted-condition validation may not
  transfer to natural conditions.
- **Goldowsky-Dill, Chughtai, Heimersheim, Hobbhahn, "Detecting Strategic
  Deception with Linear Probes," ICML 2025, arXiv:2502.03407.** AUROC
  0.96–0.999 on-distribution, worse off-distribution; thresholds calibrated
  at 1% FPR on benign data. **For us:** hold out entire *paraphrase
  templates*, not just trajectories, as the off-distribution eval.
- **Bailey et al., "Obfuscated Activations Bypass LLM Latent-Space
  Defenses," ICLR 2026, arXiv:2412.09565.** Adversarial pressure drives
  monitor recall to zero while retaining attack success. **For us:** frame
  the (conditional) monitor as early-warning-with-known-failure-modes, never
  as a defense.

## Search coverage (honest gaps)

Citation walks completed via Semantic Scholar for all anchors (Shai 69 citing,
AgentSpec 158, ProbGuard ~19, FSA-CoT 13, 2509.04466 ~40, 2601.05214 11,
2602.08964 0). S2 *keyword* search endpoint was rate-limited throughout and
never succeeded; arXiv API queries hit title/abstract metadata only (not full
text); Google Scholar/OpenReview reached only via general web search. Four
targeted queries returned zero arXiv-metadata results ("protocol state" +
"residual stream", "activation" + "tool use" + "state machine", "latent
state" + monitoring + "LLM agent", "dialogue state" + probing + activations).
2607.11953's Appendix E details were verified against the full HTML text;
its single-author attribution comes from the arXiv abs page.
