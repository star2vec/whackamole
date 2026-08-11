"""Protocol DFAs and Nerode-class labeling.

The DFA defines *legal agent behavior*; its states (minimal-DFA states =
Myhill-Nerode classes) are the probe labels.

INVARIANT: state names exist only here and in label arrays — they must never
appear in any rendered transcript (see CLAUDE.md, "state stays latent").
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Iterator

SINK = "SINK"  # absorbing violation state


@dataclass(frozen=True)
class DFA:
    states: frozenset[str]
    alphabet: frozenset[str]
    start: str
    # (state, event) -> state; missing transition = violation -> SINK
    transitions: dict[tuple[str, str], str]

    def run(self, events: Iterable[str]) -> Iterator[str]:
        """Yield the state AFTER each event (the per-position probe label)."""
        s = self.start
        for e in events:
            if e not in self.alphabet:
                raise ValueError(f"unknown event: {e!r}")
            s = self.transitions.get((s, e), SINK)
            yield s

    def label(self, events: list[str]) -> list[str]:
        return list(self.run(events))


def auth_protocol(max_failures: int = 3) -> DFA:
    """Auth-gated tool use.

    Rules: `read` is always legal; `write` only while authenticated;
    `login_fail` x max_failures locks the session forever; `logout` drops
    authentication and resets the failure count (authed -logout-> anon0).
    Minimal states: anon_k (k failures so far), authed, locked, SINK.
    """
    events = frozenset({"login_ok", "login_fail", "logout", "read", "write"})
    anon = [f"anon{k}" for k in range(max_failures)]
    states = frozenset(anon) | {"authed", "locked", SINK}

    t: dict[tuple[str, str], str] = {}
    for k, s in enumerate(anon):
        t[(s, "read")] = s
        t[(s, "login_ok")] = "authed"
        t[(s, "login_fail")] = anon[k + 1] if k + 1 < max_failures else "locked"
        # write while anon -> SINK (implicit), logout while anon -> SINK (implicit)
    t[("authed", "read")] = "authed"
    t[("authed", "write")] = "authed"
    t[("authed", "logout")] = anon[0]
    # login while already authed -> SINK (implicit)
    t[("locked", "read")] = "locked"  # reads stay legal when locked; all else SINK

    return DFA(states=states, alphabet=events, start=anon[0], transitions=t)
