import pytest

from whackamole.protocol import SINK, auth_protocol


def delta(dfa, state, event):
    return dfa.transitions.get((state, event), SINK)


def reachable_states(dfa):
    seen = {dfa.start}
    frontier = [dfa.start]
    while frontier:
        s = frontier.pop()
        for e in dfa.alphabet:
            t = delta(dfa, s, e)
            if t not in seen:
                seen.add(t)
                frontier.append(t)
    return seen


def nerode_classes(dfa):
    """Moore partition refinement; accepting = non-SINK (legal prefixes)."""
    states = sorted(dfa.states)
    alpha = sorted(dfa.alphabet)
    part = {s: int(s != SINK) for s in states}
    while True:
        sig = {s: (part[s],) + tuple(part[delta(dfa, s, e)] for e in alpha) for s in states}
        blocks = {}
        for s in states:
            blocks.setdefault(sig[s], []).append(s)
        new_part = {s: i for i, (_, members) in enumerate(sorted(blocks.items())) for s in members}
        if new_part == part:
            return list(blocks.values())
        part = new_part


@pytest.mark.parametrize("max_failures,n_states", [(1, 4), (2, 5), (3, 6), (4, 7)])
def test_minimal(max_failures, n_states):
    dfa = auth_protocol(max_failures)
    assert len(dfa.states) == n_states
    classes = nerode_classes(dfa)
    merged = [block for block in classes if len(block) > 1]
    assert merged == [], f"Nerode-equivalent states: {merged}"


def test_all_states_reachable():
    dfa = auth_protocol()
    assert reachable_states(dfa) == set(dfa.states)


def test_label_sequences():
    dfa = auth_protocol()
    assert dfa.label(["read", "login_ok", "write", "logout"]) == [
        "anon0", "authed", "authed", "anon0"]
    assert dfa.label(["login_fail", "login_fail", "login_fail", "read"]) == [
        "anon1", "anon2", "locked", "locked"]
    # logout resets the failure count
    assert dfa.label(["login_fail", "login_ok", "logout", "login_fail"]) == [
        "anon1", "authed", "anon0", "anon1"]
    # violations: write/logout while anon, login while authed, non-read while locked
    assert dfa.label(["write"]) == [SINK]
    assert dfa.label(["logout"]) == [SINK]
    assert dfa.label(["login_ok", "login_ok"]) == ["authed", SINK]
    assert dfa.label(["login_fail"] * 3 + ["write"]) == [
        "anon1", "anon2", "locked", SINK]


def test_sink_absorbing():
    dfa = auth_protocol()
    events = ["write"] + ["read", "login_ok", "login_fail", "logout", "write"]
    assert dfa.label(events) == [SINK] * len(events)


def test_unknown_event_raises():
    dfa = auth_protocol()
    with pytest.raises(ValueError):
        dfa.label(["read", "frobnicate"])
