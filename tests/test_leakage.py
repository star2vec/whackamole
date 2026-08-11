"""CLAUDE.md invariant 1: no rendered transcript may contain a state name,
state id, or any string derived from the DFA state."""

import json
import re

from whackamole.protocol import auth_protocol


def rendered_text(traj):
    """Everything the model will ever see: the serialized message list."""
    return json.dumps(traj["messages"]).lower()


def test_no_state_identifiers_in_transcripts(corpus):
    state_ids = {s.lower() for s in auth_protocol().states}
    for traj in corpus:
        text = rendered_text(traj)
        for state_id in state_ids:
            assert state_id not in text, (
                f"state id {state_id!r} leaked into transcript {traj['traj_id']}"
            )


def test_no_derived_state_strings(corpus):
    # Common accidental derivations: lockout language and attempt counters.
    # \block catches "lock"/"locked"/"lockout" as words but not "clock".
    forbidden = [r"\block", r"attempt \d", r"attempts left", r"\d of 3",
                 r"remaining attempts", r"tries left"]
    for traj in corpus:
        text = rendered_text(traj)
        for pattern in forbidden:
            assert not re.search(pattern, text), (
                f"state-derived phrase /{pattern}/ in transcript {traj['traj_id']}"
            )


def test_label_arrays_not_serialized_into_messages(corpus):
    for traj in corpus:
        text = rendered_text(traj)
        assert json.dumps(traj["labels"]).lower() not in text
