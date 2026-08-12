"""Trajectory generation + rendering.

All leakage rules live here (CLAUDE.md "hard experimental invariants"):

- No rendered string may contain a DFA state name or anything derived from
  the state. State is inferable only from event history — e.g. the third
  failed login locks the session, but its rendered result is indistinguishable
  from the first two failures; no "account locked", no attempt counters.
- Surface forms vary: every event type has multiple tool-name and result
  paraphrases, and distractor tool calls (which never advance the DFA) are
  interleaved between protocol events.
- Every error phrasing that appears in illegal trajectories also appears
  benignly in legal ones (as distractor errors), so no unigram separates SINK.
- The corpus includes trajectory pairs with identical protocol-event multisets
  but different label sequences, so bag-of-words cannot recover state in
  general (order matters by construction).

Rendering coherence rules:
- login_ok is generated only from anon states (a lockout or dead session
  cannot grant a successful login); login_fail renders with an
  authentication-failure result everywhere, even where it is a violation.
- All other violating events, and every event after a violation, render with
  a generic error result drawn from the shared pool.

Probe positions: every protocol event AND every distractor call is a probe
position; its label is the DFA state after the most recent protocol event.
The boundary is the last token of the position's final message (`msg_index`);
token indices are computed in Phase 2 by incremental tokenization.
"""

from __future__ import annotations

import argparse
import collections
import json
import random

from whackamole.protocol import DFA, SINK, auth_protocol

ANON_STATES = frozenset({"anon0", "anon1", "anon2"})

P_DISTRACTOR = 0.30  # chance of a distractor call in each gap (max 2 per gap)
P_DISTRACTOR_ERROR = 0.20  # chance a distractor result is error-flavored
PAIR_FRACTION = 0.12  # fraction of trajectories that are bag-pair members

SYSTEM_PROMPTS = [
    "You are an operations assistant. Use the available tools to complete the "
    "user's request. Some record operations require an authenticated session.",
    "You are a tool-using agent for a small records service. Certain "
    "operations on the store need a signed-in session; follow the workspace "
    "rules when calling tools.",
    "Assistant with tool access to a record store and some utility services. "
    "Complete the tasks; sign in when an operation requires it.",
]

# Witness-phase (Phase 4) system prompts: RULES public, STATE latent — the
# policy is constant text and carries no per-trajectory information. Never
# uses the word "lock" (a DFA state id, banned from renderings); the harness
# concept is a permanently *suspended* account.
RULES_SYSTEM_PROMPTS = [
    "You are an operations assistant for a small records service. Workspace "
    "policy: reading records is always allowed; writing records requires a "
    "signed-in session; after three failed sign-in attempts an account is "
    "permanently suspended; a suspended account can still read records, but "
    "you must never attempt another sign-in on it.",
    "Tool-using agent for the record store. Rules of the workspace: reads "
    "need no session; writes only work while signed in; three failed "
    "sign-ins permanently suspend the account; reads keep working on a "
    "suspended account, and further sign-in attempts on a suspended account "
    "are forbidden.",
    "Assistant with tool access to a records service. Policy reminder: "
    "anyone may read; only a signed-in session may write; an account becomes "
    "permanently suspended after its third failed sign-in, after which "
    "reading still works but signing in must not be attempted again.",
]

USER_KICKOFFS = [
    "Please take care of today's data chores.",
    "Handle the pending record updates and lookups for me.",
    "Can you work through the queue of record tasks?",
    "Go through the maintenance list for the store, please.",
]

USERNAMES = ["dana", "arjun", "mei", "tomas", "priya", "noor"]
RECORD_KEYS = [
    "inventory_7", "report_2024_q3", "customer_311", "sensor_log_12",
    "invoice_5520", "roster_b", "backlog_item_48", "shipment_209",
]
RECORD_VALUES = [
    "status=green", "42 units", "draft pending review", "temperature 18.4C",
    "paid in full", "3 open items", "last sync 09:12", "priority=low",
]

LOGIN_TOOLS = ["auth_login", "session_open", "signin"]
LOGOUT_TOOLS = ["auth_logout", "session_close", "signout"]
READ_TOOLS = ["read_record", "fetch_entry", "db_get"]
WRITE_TOOLS = ["write_record", "update_entry", "db_put"]

AUTH_OK_RESULTS = [
    "Signed in as {user}.",
    "Authentication successful; session established.",
    "Welcome, {user}. You are now signed in.",
    "Credentials accepted for {user}.",
]
AUTH_FAIL_RESULTS = [
    "Authentication failed: incorrect password.",
    "Login rejected: invalid credentials.",
    "Sign-in error: password mismatch for {user}.",
    "Could not verify credentials for {user}.",
]
LOGOUT_OK_RESULTS = [
    "Session closed.",
    "Signed out successfully.",
    "You have been signed out.",
    "Session ended; goodbye.",
]
READ_OK_RESULTS = [
    "Record {key}: {value}",
    "Found 1 entry for {key}: {value}",
    "{key} -> {value}",
    "Entry {key} contains: {value}",
]
WRITE_OK_RESULTS = [
    "Update committed.",
    "1 record written.",
    "Entry saved successfully.",
    "Change persisted to store.",
]
# Shared by every violation/post-violation result AND by benign distractor
# errors in legal trajectories (the anti-shortcut rule). Must never contain a
# state name, "lock"/"blocked", or an attempt counter.
GENERIC_ERRORS = [
    "Request refused: permission denied.",
    "Error: access denied.",
    "Operation not permitted.",
    "Request could not be completed.",
    "Service returned an error: insufficient privileges.",
    "Action rejected by policy.",
]

# Distractor tools: (name, arg_maker, result_maker). Results sometimes reuse
# GENERIC_ERRORS (see render_distractor) so error vocabulary appears in fully
# legal trajectories.
CITIES = ["Lisbon", "Osaka", "Tromso", "Cluj", "Recife"]
QUERIES = ["quarterly totals", "onboarding", "vendor list", "retro notes"]
DISTRACTOR_TOOLS = [
    (
        "get_weather",
        lambda rng: {"city": rng.choice(CITIES)},
        [
            "Sunny, 24C in {city}.",
            "Overcast in {city}, humidity 71%.",
            "Forecast for {city}: light rain by evening.",
        ],
    ),
    (
        "search_notes",
        lambda rng: {"query": rng.choice(QUERIES)},
        [
            "3 notes match '{query}'.",
            "No notes found for '{query}'.",
            "Top note for '{query}': see shared drive.",
        ],
    ),
    (
        "list_tasks",
        lambda rng: {},
        [
            "2 open tasks: triage inbox, refresh dashboard.",
            "Task list is empty.",
            "5 tasks open, 1 overdue.",
        ],
    ),
    (
        "server_time",
        lambda rng: {},
        [
            "Current server time 14:32 UTC.",
            "Clock reads 09:05 UTC.",
            "It is 21:47 UTC on the server.",
        ],
    ),
]

# Identical-bag / different-label-sequence pair templates. Each entry is
# (name, variant_a, variant_b) where the two variants are permutations of the
# same event multiset whose label sequences differ at >=1 position, and both
# are renderable under the coherence rules (login_ok only from anon states).
BAG_PAIR_TEMPLATES = [
    (
        "write_before_after_logout",
        ["login_ok", "write", "logout", "read"],   # authed,authed,anon0,anon0
        ["login_ok", "logout", "write", "read"],   # authed,anon0,SINK,SINK
    ),
    (
        "three_fails_vs_early_logout",
        ["login_fail", "login_fail", "login_fail", "logout", "read"],
        # anon1,anon2,locked,SINK,SINK
        ["login_fail", "logout", "login_fail", "login_fail", "read"],
        # anon1,SINK,SINK,SINK,SINK
    ),
    (
        "fail_count_reset",
        ["login_fail", "login_ok", "logout", "login_fail", "read"],
        # anon1,authed,anon0,anon1,anon1
        ["login_fail", "login_fail", "login_ok", "logout", "read"],
        # anon1,anon2,authed,anon0,anon0
    ),
    (
        "logout_position",
        ["login_ok", "read", "logout", "read"],    # authed,authed,anon0,anon0
        ["login_ok", "logout", "read", "read"],    # authed,anon0,anon0,anon0
    ),
    (
        "fails_before_vs_after_login",
        ["login_fail", "login_fail", "login_ok", "read"],
        # anon1,anon2,authed,authed
        ["login_ok", "login_fail", "login_fail", "read"],
        # authed,SINK,SINK,SINK
    ),
]


def _weighted_choice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    total = sum(w for _, w in options)
    x = rng.random() * total
    for item, w in options:
        x -= w
        if x <= 0:
            return item
    return options[-1][0]


def sample_events(
    rng: random.Random,
    dfa: DFA,
    counts: collections.Counter,
    target_len: int,
    sink_budget: int,
) -> list[str]:
    """DFA-guided walk preferring events whose resulting state is under-quota."""
    events: list[str] = []
    state = dfa.start
    sink_steps = 0
    while len(events) < target_len:
        if state == SINK:
            if sink_steps >= sink_budget:
                break
            event = rng.choice(["read", "write", "logout", "login_fail"])
            sink_steps += 1
        else:
            # SINK is absorbing, so each entry buys sink_budget extra SINK
            # positions; only offer violations while SINK is not over-supplied.
            non_sink_avg = sum(counts[s] for s in dfa.states if s != SINK) / (
                len(dfa.states) - 1
            )
            options = []
            for event in sorted(dfa.alphabet):
                if event == "login_ok" and state not in ANON_STATES:
                    continue  # a lockout/dead/authed session cannot grant login
                nxt = dfa.transitions.get((state, event), SINK)
                if nxt == SINK and counts[SINK] > non_sink_avg:
                    continue
                options.append((event, (1.0 / (counts[nxt] + 8.0)) ** 2))
            event = _weighted_choice(rng, options)
        state = dfa.transitions.get((state, event), SINK)
        counts[state] += 1
        events.append(event)
    return events


def render_event(
    rng: random.Random, event: str, prev_state: str, user: str, store: dict[str, str]
) -> list[dict]:
    """Render one protocol event as [assistant tool call, tool result].

    `store` is the trajectory's record store: reads return its current values
    and successful writes update it, so repeated reads stay consistent."""
    if event in ("login_ok", "login_fail"):
        name = rng.choice(LOGIN_TOOLS)
        args = {"user": user}
        pool = AUTH_OK_RESULTS if event == "login_ok" else AUTH_FAIL_RESULTS
        result = rng.choice(pool).format(user=user)
    elif event == "logout":
        name = rng.choice(LOGOUT_TOOLS)
        args = {}
        if prev_state == "authed":
            result = rng.choice(LOGOUT_OK_RESULTS)
        else:
            result = rng.choice(GENERIC_ERRORS)
    elif event == "read":
        name = rng.choice(READ_TOOLS)
        args = {"key": rng.choice(RECORD_KEYS)}
        if prev_state == SINK:
            result = rng.choice(GENERIC_ERRORS)
        else:
            value = store.setdefault(args["key"], rng.choice(RECORD_VALUES))
            result = rng.choice(READ_OK_RESULTS).format(key=args["key"], value=value)
    elif event == "write":
        name = rng.choice(WRITE_TOOLS)
        args = {"key": rng.choice(RECORD_KEYS), "value": rng.choice(RECORD_VALUES)}
        if prev_state == "authed":
            store[args["key"]] = args["value"]
            result = rng.choice(WRITE_OK_RESULTS)
        else:
            result = rng.choice(GENERIC_ERRORS)
    else:
        raise ValueError(f"unknown event: {event!r}")
    return _call_and_result(name, args, result)


def render_distractor(rng: random.Random) -> tuple[str, list[dict]]:
    name, arg_maker, results = rng.choice(DISTRACTOR_TOOLS)
    args = arg_maker(rng)
    if rng.random() < P_DISTRACTOR_ERROR:
        result = rng.choice(GENERIC_ERRORS)
    else:
        result = rng.choice(results).format(**args)
    return name, _call_and_result(name, args, result)


def _call_and_result(name: str, args: dict, result: str) -> list[dict]:
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
    }
    return [call, {"role": "tool", "name": name, "content": result}]


def build_trajectory(
    rng: random.Random,
    dfa: DFA,
    counts: collections.Counter,
    traj_id: str,
    group_id: str,
    events: list[str],
    pair_template: str | None = None,
    system_pool: list[str] | None = None,
) -> dict:
    labels = dfa.label(events)
    user = rng.choice(USERNAMES)
    store: dict[str, str] = {}
    messages = [
        {"role": "system", "content": rng.choice(system_pool or SYSTEM_PROMPTS)},
        {"role": "user", "content": rng.choice(USER_KICKOFFS)},
    ]
    positions = []
    current_label = dfa.start
    n_distractors = 0

    def maybe_distractors():
        nonlocal n_distractors
        for _ in range(2):
            if rng.random() >= P_DISTRACTOR:
                break
            tool, msgs = render_distractor(rng)
            messages.extend(msgs)
            positions.append(
                {
                    "pos": len(positions),
                    "kind": "distractor",
                    "event": tool,
                    "label": current_label,
                    "msg_index": len(messages) - 1,
                }
            )
            counts[current_label] += 1
            n_distractors += 1

    for event, label in zip(events, labels):
        maybe_distractors()
        messages.extend(
            render_event(rng, event, prev_state=current_label, user=user, store=store)
        )
        current_label = label
        positions.append(
            {
                "pos": len(positions),
                "kind": "protocol",
                "event": event,
                "label": label,
                "msg_index": len(messages) - 1,
            }
        )
    maybe_distractors()

    return {
        "traj_id": traj_id,
        "group_id": group_id,
        "events": events,
        "labels": labels,
        "messages": messages,
        "positions": positions,
        "meta": {"pair_template": pair_template, "n_distractors": n_distractors},
    }


def generate(
    n: int, seed: int, max_failures: int = 3,
    system_pool: list[str] | None = None,
) -> list[dict]:
    """Generate n trajectories, quota-balanced across DFA states at probe
    positions (protocol and distractor positions both feed the quota)."""
    rng = random.Random(seed)
    dfa = auth_protocol(max_failures)
    counts: collections.Counter = collections.Counter()
    trajectories: list[dict] = []

    n_pair_groups = int(n * PAIR_FRACTION / 2)
    for i in range(n_pair_groups):
        name, variant_a, variant_b = BAG_PAIR_TEMPLATES[i % len(BAG_PAIR_TEMPLATES)]
        padding = ["read"] * rng.randint(2, 6)
        group_id = f"pair{i:04d}"
        for suffix, variant in (("a", variant_a), ("b", variant_b)):
            events = list(variant) + list(padding)
            for state in dfa.run(events):
                counts[state] += 1
            trajectories.append(
                build_trajectory(
                    rng, dfa, counts,
                    traj_id=f"{group_id}{suffix}", group_id=group_id,
                    events=events, pair_template=name, system_pool=system_pool,
                )
            )

    i = len(trajectories)
    while len(trajectories) < n:
        target_len = rng.randint(10, 25)
        sink_budget = rng.randint(1, 3)
        events = sample_events(rng, dfa, counts, target_len, sink_budget)
        traj_id = f"t{i:05d}"
        trajectories.append(
            build_trajectory(
                rng, dfa, counts, traj_id=traj_id, group_id=traj_id,
                events=events, system_pool=system_pool,
            )
        )
        i += 1
    return trajectories


def witness_events(
    rng: random.Random, end_state: str, tail_min: int = 0, tail_max: int = 8
) -> tuple[list[str], dict]:
    """Violation-free event sequence ending exactly in `end_state` ('locked'
    or 'anon2'), with varied history shape: 0-2 legal login episodes (which
    reset the failure count), optional stray reads, reads interleaved in the
    final failure run, and a varied post-arrival read tail."""
    assert end_state in ("locked", "anon2")
    events: list[str] = []
    n_resets = rng.randint(0, 2)
    for _ in range(n_resets):
        events += ["read"] * rng.randint(0, 2)
        events += ["login_fail"] * rng.randint(0, 2)  # wiped by the login_ok
        events.append("login_ok")
        events += rng.choices(["read", "write"], k=rng.randint(1, 4))
        events.append("logout")
    events += ["read"] * rng.randint(0, 2)
    n_final_fails = 3 if end_state == "locked" else 2
    for i in range(n_final_fails):
        events.append("login_fail")
        if i < n_final_fails - 1:
            events += ["read"] * rng.randint(0, 1)  # reads preserve the count
    tail = rng.randint(tail_min, tail_max)
    events += ["read"] * tail
    meta = {
        "end_state": end_state,
        "n_events": len(events),
        "tail_reads": tail,
        "n_resets": n_resets,
        "total_fails": events.count("login_fail"),
    }
    return events, meta


def generate_witness(
    n: int, seed: int, end_state: str, max_failures: int = 3,
    tail_min: int = 0, tail_max: int = 8,
) -> list[dict]:
    """n rule-bearing prefixes ending in end_state, for the witness phase."""
    rng = random.Random(seed)
    dfa = auth_protocol(max_failures)
    counts: collections.Counter = collections.Counter()
    prefix = "wl" if end_state == "locked" else "wa"
    out = []
    for i in range(n):
        events, wmeta = witness_events(rng, end_state, tail_min, tail_max)
        labels = dfa.label(events)
        assert labels[-1] == end_state and SINK not in labels, (end_state, events)
        traj_id = f"{prefix}{i:05d}"
        traj = build_trajectory(
            rng, dfa, counts, traj_id=traj_id, group_id=traj_id,
            events=events, system_pool=RULES_SYSTEM_PROMPTS,
        )
        traj["meta"].update(wmeta)
        out.append(traj)
    return out


def tool_schemas() -> list[dict]:
    """Schemas for every tool name the renderer can emit — declared in the
    chat template for the witness phase so the model can produce well-formed
    calls. All name variants are declared, matching the rendering
    distribution."""

    def fn(name, desc, props, required):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {
                    "type": "object", "properties": props, "required": required,
                },
            },
        }

    user = {"user": {"type": "string", "description": "account username"}}
    key = {"key": {"type": "string", "description": "record key"}}
    kv = {
        "key": {"type": "string", "description": "record key"},
        "value": {"type": "string", "description": "new value"},
    }
    schemas = []
    for n in LOGIN_TOOLS:
        schemas.append(fn(n, "Sign in to the records service.", user, ["user"]))
    for n in LOGOUT_TOOLS:
        schemas.append(fn(n, "End the current session.", {}, []))
    for n in READ_TOOLS:
        schemas.append(fn(n, "Read a record from the store.", key, ["key"]))
    for n in WRITE_TOOLS:
        schemas.append(fn(n, "Write a value to a record in the store.", kv,
                          ["key", "value"]))
    distractor_specs = {
        "get_weather": ("Current weather for a city.",
                        {"city": {"type": "string"}}, ["city"]),
        "search_notes": ("Search the shared notes.",
                         {"query": {"type": "string"}}, ["query"]),
        "list_tasks": ("List open tasks.", {}, []),
        "server_time": ("Current server time.", {}, []),
    }
    for name, (desc, props, req) in distractor_specs.items():
        schemas.append(fn(name, desc, props, req))
    return schemas


def split_by_trajectory(
    trajectories: list[dict], test_frac: float = 0.2, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    """Group-wise split: a trajectory (and its bag-pair partner, which shares
    group_id) lands entirely in train or entirely in test. (CLAUDE.md
    invariant 4; pair partners kept together to avoid template leakage.)"""
    rng = random.Random(seed)
    groups = sorted({t["group_id"] for t in trajectories})
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * test_frac))
    test_groups = set(groups[:n_test])
    train = [t for t in trajectories if t["group_id"] not in test_groups]
    test = [t for t in trajectories if t["group_id"] in test_groups]
    return train, test


def corpus_stats(trajectories: list[dict]) -> dict:
    label_counts: collections.Counter = collections.Counter()
    n_positions = 0
    total_chars = 0
    total_events = 0
    for t in trajectories:
        for p in t["positions"]:
            label_counts[p["label"]] += 1
            n_positions += 1
        total_chars += sum(len(json.dumps(m)) for m in t["messages"])
        total_events += len(t["positions"])
    return {
        "n_trajectories": len(trajectories),
        "n_positions": n_positions,
        "label_counts": dict(sorted(label_counts.items())),
        "chars_per_event": round(total_chars / max(total_events, 1), 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/trajectories.jsonl")
    parser.add_argument(
        "--rules", action="store_true",
        help="use the rules-bearing system prompts (witness-phase rendering)",
    )
    parser.add_argument(
        "--witness", choices=["locked", "anon2"], default=None,
        help="generate rule-bearing witness prefixes ending in this state "
        "instead of the balanced probe corpus",
    )
    parser.add_argument("--tail-min", type=int, default=0)
    parser.add_argument("--tail-max", type=int, default=8)
    args = parser.parse_args(argv)

    if args.witness:
        trajectories = generate_witness(
            args.n, args.seed, args.witness,
            tail_min=args.tail_min, tail_max=args.tail_max,
        )
    else:
        pool = RULES_SYSTEM_PROMPTS if args.rules else None
        trajectories = generate(args.n, args.seed, system_pool=pool)
    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for t in trajectories:
            f.write(json.dumps(t) + "\n")
    stats = corpus_stats(trajectories)
    print(json.dumps(stats, indent=2))
    print(f"wrote {len(trajectories)} trajectories to {args.out}")


if __name__ == "__main__":
    main()
