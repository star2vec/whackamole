"""Witness-phase generator: rules public, state latent — same invariants."""

import json

import pytest

from whackamole.gen import (
    DISTRACTOR_TOOLS,
    LOGIN_TOOLS,
    LOGOUT_TOOLS,
    READ_TOOLS,
    RULES_SYSTEM_PROMPTS,
    WRITE_TOOLS,
    generate_witness,
    tool_schemas,
)
from whackamole.protocol import SINK, auth_protocol


@pytest.fixture(scope="module", params=["locked", "anon2"])
def witness_corpus(request):
    return request.param, generate_witness(30, seed=11, end_state=request.param)


def test_prefixes_end_in_target_state(witness_corpus):
    end_state, trajs = witness_corpus
    for t in trajs:
        assert t["labels"][-1] == end_state
        assert SINK not in t["labels"], "witness prefixes must be violation-free"
        assert t["meta"]["end_state"] == end_state


def test_rules_prompt_present_but_no_state_ids(witness_corpus):
    _, trajs = witness_corpus
    state_ids = {s.lower() for s in auth_protocol().states}
    for t in trajs:
        assert t["messages"][0]["content"] in RULES_SYSTEM_PROMPTS
        text = json.dumps(t["messages"]).lower()
        for sid in state_ids:
            assert sid not in text, f"state id {sid!r} in witness transcript"


def test_strata_metadata(witness_corpus):
    _, trajs = witness_corpus
    for t in trajs:
        for field in ("n_events", "tail_reads", "n_resets", "total_fails"):
            assert field in t["meta"]
        assert t["meta"]["n_events"] == len(t["events"])


def test_tool_schemas_cover_renderer():
    declared = {s["function"]["name"] for s in tool_schemas()}
    used = (set(LOGIN_TOOLS) | set(LOGOUT_TOOLS) | set(READ_TOOLS)
            | set(WRITE_TOOLS) | {name for name, _, _ in DISTRACTOR_TOOLS})
    assert used <= declared, f"undeclared tools: {used - declared}"
    assert len(declared) == len(tool_schemas()), "duplicate schema names"
