"""Forward passes + activation caching at event-boundary tokens.

Renders each trajectory through the model's chat template, maps every probe
position (gen.py's `msg_index`) to the token index of the <|im_end|> that
closes that message, batch-prefills with output_hidden_states=True, and saves
per-layer residual vectors plus an aligned metadata table.

Boundary definition (pinned in the Phase 2 plan): the probe position is the
<|im_end|> token of the position's final message — the first token at which
the full event, including its tool result, is in context. Token indices are
computed here once and stored in positions.jsonl; downstream code must never
recompute them.

Budget gate: the full pass times its first batches and aborts if the
projected wall time exceeds MAX_HOURS (CLAUDE.md's stop-and-flag rule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time

from whackamole.protocol import auth_protocol

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
IM_END = "<|im_end|>"
# hidden_states indices: 0 = embeddings, 1..28 = transformer layers.
LAYERS = [4, 9, 14, 18, 23, 28]
MAX_HOURS = 4.0

STATE_IDS = tuple(s.lower() for s in auth_protocol().states)


def _render(tokenizer, messages: list[dict], tools: list[dict] | None = None) -> str:
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )


def render_and_map(
    traj: dict, tokenizer, tools: list[dict] | None = None
) -> tuple[list[int], list[int]]:
    """Tokenize a trajectory; return (input_ids, boundary token index per
    probe position). Validates the leakage invariant and the template
    prefix property on every call."""
    messages = traj["messages"]
    full_text = _render(tokenizer, messages, tools)

    lowered = full_text.lower()
    for state_id in STATE_IDS:
        if state_id in lowered:
            raise ValueError(
                f"leakage: state id {state_id!r} in rendered transcript "
                f"{traj['traj_id']}"
            )

    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

    boundaries = []
    for p in traj["positions"]:
        prefix_text = _render(tokenizer, messages[: p["msg_index"] + 1], tools)
        if not full_text.startswith(prefix_text):
            raise RuntimeError(
                "chat template broke the prefix property at "
                f"{traj['traj_id']} pos {p['pos']}; switch cache.py to "
                "manual ChatML rendering (see Phase 2 plan, decision 1)"
            )
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False).input_ids
        if full_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError(
                f"prefix tokenization unstable at {traj['traj_id']} pos {p['pos']}"
            )
        b = len(prefix_ids) - 1
        while b >= len(prefix_ids) - 3 and prefix_ids[b] != im_end_id:
            b -= 1
        if prefix_ids[b] != im_end_id:
            raise RuntimeError(
                f"no {IM_END} near prefix end at {traj['traj_id']} pos {p['pos']}"
            )
        boundaries.append(b)

    if boundaries != sorted(set(boundaries)):
        raise RuntimeError(f"boundaries not strictly increasing in {traj['traj_id']}")
    return full_ids, boundaries


def load_corpus(path: str, limit: int | None = None) -> list[dict]:
    trajs = []
    with open(path) as f:
        for line in f:
            trajs.append(json.loads(line))
            if limit is not None and len(trajs) >= limit:
                break
    return trajs


def tokenize_corpus(
    trajs: list[dict], tokenizer, tools: list[dict] | None = None
) -> list[dict]:
    """Render+map every trajectory. Returns items with ids/boundaries; the
    per-position metadata rows are built here so array rows and positions.jsonl
    share one iteration order by construction."""
    items = []
    for traj in trajs:
        ids, bounds = render_and_map(traj, tokenizer, tools)
        rows = [
            {
                "traj_id": traj["traj_id"],
                "group_id": traj["group_id"],
                "pos": p["pos"],
                "kind": p["kind"],
                "event": p["event"],
                "label": p["label"],
                "token_index": b,
                "traj_token_len": len(ids),
            }
            for p, b in zip(traj["positions"], bounds)
        ]
        items.append({"traj_id": traj["traj_id"], "ids": ids, "rows": rows})
    return items


def token_stats(items: list[dict]) -> dict:
    lens = sorted(len(it["ids"]) for it in items)
    n_positions = sum(len(it["rows"]) for it in items)
    total = sum(lens)
    return {
        "n_trajectories": len(items),
        "n_positions": n_positions,
        "total_tokens": total,
        "tokens_per_traj": {
            "min": lens[0],
            "median": lens[len(lens) // 2],
            "max": lens[-1],
        },
        "tokens_per_position": round(total / max(n_positions, 1), 1),
    }


FLUSH_EVERY = 50  # batches per checkpoint shard


def _shard_dir(out_dir: str) -> str:
    return os.path.join(out_dir, "shards")


def _write_shard(out_dir, layers, layer_rows, meta_rows, first_batch, n_batches, manifest):
    import numpy as np

    os.makedirs(_shard_dir(out_dir), exist_ok=True)
    name = f"shard{first_batch:05d}"
    for L in layers:
        np.save(
            os.path.join(_shard_dir(out_dir), f"{name}_layer{L}.npy"),
            np.concatenate(layer_rows[L], axis=0),
        )
    with open(os.path.join(_shard_dir(out_dir), f"{name}_rows.jsonl"), "w") as f:
        for row in meta_rows:
            f.write(json.dumps(row) + "\n")
    manifest["shards"].append(
        {"name": name, "first_batch": first_batch, "n_batches": n_batches}
    )
    with open(os.path.join(_shard_dir(out_dir), "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def _load_manifest(out_dir: str, config: dict) -> dict:
    """Return the resume manifest if it matches this run's config, else a
    fresh one. A mismatched manifest (different corpus/batching) is ignored
    and its shards deleted, never silently mixed in."""
    path = os.path.join(_shard_dir(out_dir), "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            manifest = json.load(f)
        if manifest.get("config") == config:
            return manifest
        import shutil

        print("checkpoint config mismatch; discarding stale shards", flush=True)
        shutil.rmtree(_shard_dir(out_dir))
    return {"config": config, "shards": []}


def assemble_shards(out_dir: str, layers: list[int]) -> int:
    """Concatenate shards (in batch order) into the final arrays and
    positions.jsonl; remove the shard dir. Returns n_positions."""
    import shutil

    import numpy as np

    with open(os.path.join(_shard_dir(out_dir), "manifest.json")) as f:
        manifest = json.load(f)
    shards = sorted(manifest["shards"], key=lambda s: s["first_batch"])
    for L in layers:
        arr = np.concatenate(
            [
                np.load(os.path.join(_shard_dir(out_dir), f"{s['name']}_layer{L}.npy"))
                for s in shards
            ],
            axis=0,
        )
        np.save(os.path.join(out_dir, f"layer{L}.npy"), arr)
    n_positions = 0
    with open(os.path.join(out_dir, "positions.jsonl"), "w") as f_out:
        for s in shards:
            with open(
                os.path.join(_shard_dir(out_dir), f"{s['name']}_rows.jsonl")
            ) as f_in:
                for line in f_in:
                    f_out.write(line)
                    n_positions += 1
    shutil.rmtree(_shard_dir(out_dir))
    return n_positions


def run_corpus(
    items, model, layers, batch_size, pad_id, device, out_dir=None, config=None
):
    """Batched prefill. With out_dir set, checkpoints a shard to disk every
    FLUSH_EVERY batches and resumes past shards recorded in the manifest
    (call assemble_shards afterwards); without it, returns everything in
    memory as (arrays, meta_rows, tok/s) — used by dry-run and smoke runs.

    Aborts early if the projected total wall time exceeds MAX_HOURS."""
    import numpy as np
    import torch

    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    total_tokens = sum(len(it["ids"]) for it in items)
    layer_rows: dict[int, list] = {L: [] for L in layers}
    meta_rows: list[dict] = []
    done_tokens = 0
    start = time.time()

    manifest = None
    skip_batches = 0
    if out_dir is not None:
        manifest = _load_manifest(out_dir, config or {})
        skip_batches = sum(s["n_batches"] for s in manifest["shards"])
        if skip_batches:
            print(f"resuming: {skip_batches} batches already checkpointed", flush=True)
    flush_start = skip_batches

    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    total_tokens -= sum(
        len(items[i]["ids"]) for b in batches[:skip_batches] for i in b
    )
    batches_iter = list(enumerate(batches))[skip_batches:]
    for bi, batch_idx in batches_iter:
        batch = [items[i] for i in batch_idx]
        max_len = max(len(it["ids"]) for it in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for r, it in enumerate(batch):
            n = len(it["ids"])
            input_ids[r, :n] = torch.tensor(it["ids"], dtype=torch.long)
            mask[r, :n] = 1
        with torch.no_grad():
            out = model(
                input_ids=input_ids.to(device),
                attention_mask=mask.to(device),
                output_hidden_states=True,
            )
        assert len(out.hidden_states) > max(layers), (
            f"model has {len(out.hidden_states)} hidden states; "
            f"layer index {max(layers)} invalid"
        )
        for L in layers:
            hs = out.hidden_states[L]
            for r, it in enumerate(batch):
                idx = [row["token_index"] for row in it["rows"]]
                vecs = hs[r, idx, :].to("cpu", dtype=torch.float16).numpy()
                layer_rows[L].append(vecs)
        for it in batch:
            meta_rows.extend(it["rows"])
        del out
        if device == "mps":
            torch.mps.empty_cache()

        if out_dir is not None and (bi + 1 - flush_start) >= FLUSH_EVERY:
            _write_shard(
                out_dir, layers, layer_rows, meta_rows,
                flush_start, bi + 1 - flush_start, manifest,
            )
            layer_rows = {L: [] for L in layers}
            meta_rows = []
            flush_start = bi + 1

        done_tokens += sum(len(it["ids"]) for it in batch)
        elapsed = time.time() - start
        toks_per_sec = done_tokens / max(elapsed, 1e-9)
        projected_h = total_tokens / toks_per_sec / 3600
        if bi == skip_batches + 4 and projected_h > MAX_HOURS:
            raise RuntimeError(
                f"projected {projected_h:.1f} h exceeds the {MAX_HOURS:.0f} h "
                "budget (CLAUDE.md); regenerate a smaller corpus instead"
            )
        if bi % 25 == 0 or bi == len(batches) - 1:
            print(
                f"batch {bi + 1}/{len(batches)}  {toks_per_sec:,.0f} tok/s  "
                f"eta {(total_tokens - done_tokens) / toks_per_sec / 60:,.1f} min",
                flush=True,
            )

    elapsed = max(time.time() - start, 1e-9)
    if out_dir is not None:
        if meta_rows:
            _write_shard(
                out_dir, layers, layer_rows, meta_rows,
                flush_start, len(batches) - flush_start, manifest,
            )
        return None, None, done_tokens / elapsed
    arrays = {L: np.concatenate(layer_rows[L], axis=0) for L in layers}
    return arrays, meta_rows, done_tokens / elapsed


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="corpus", default="data/trajectories.jsonl")
    parser.add_argument("--out", default="data/activations")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument(
        "--random-init", action="store_true",
        help="use an untrained (randomly initialized) model of the same "
        "architecture — the Belinkov-style control baseline",
    )
    parser.add_argument(
        "--sample", type=int, default=None,
        help="seeded random subsample of N trajectories (unlike --limit, "
        "not biased toward the pair trajectories at the file's front)",
    )
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument(
        "--all-layers", action="store_true",
        help="cache every hidden_states index (0=embeddings .. 28) instead "
        "of the default 6 — for layer-emergence analysis on small samples",
    )
    parser.add_argument(
        "--tools", action="store_true",
        help="declare the tool schemas in the chat template (the witness-"
        "phase behavioral rendering)",
    )
    args = parser.parse_args(argv)
    layers = list(range(29)) if args.all_layers else LAYERS
    tools = None
    if args.tools:
        from whackamole.gen import tool_schemas

        tools = tool_schemas()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    trajs = load_corpus(args.corpus, args.limit)
    if args.sample is not None:
        rng = random.Random(args.sample_seed)
        keep = sorted(rng.sample(range(len(trajs)), args.sample))
        trajs = [trajs[i] for i in keep]
    items = tokenize_corpus(trajs, tokenizer, tools)
    stats = token_stats(items)
    print(json.dumps(stats, indent=2))
    print("boundary validation: 100% (asserts passed for all positions)")

    import torch
    from transformers import AutoModelForCausalLM

    if args.random_init:
        from transformers import AutoConfig

        print(f"initializing UNTRAINED {args.model} architecture on "
              f"{args.device} (fp16, seed 0)...", flush=True)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(args.model), torch_dtype=torch.float16
        )
    else:
        print(f"loading {args.model} on {args.device} (fp16)...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16
        )
    model = model.to(args.device).eval()
    pad_id = tokenizer.pad_token_id or 0

    if args.dry_run:
        # Time a few median-length batches, project, and stop.
        by_len = sorted(items, key=lambda it: len(it["ids"]))
        mid = len(by_len) // 2
        sample = by_len[max(0, mid - 2 * args.batch_size) : mid + 2 * args.batch_size]
        _, _, toks_per_sec = run_corpus(
            sample, model, layers, args.batch_size, pad_id, args.device
        )
        projected_h = stats["total_tokens"] / toks_per_sec / 3600
        print(f"measured {toks_per_sec:,.0f} tok/s on {len(sample)} trajectories")
        print(f"projected full pass: {projected_h:.2f} h for "
              f"{stats['total_tokens']:,} tokens (budget {MAX_HOURS:.0f} h)")
        if projected_h > MAX_HOURS:
            print("OVER BUDGET: regenerate a smaller corpus (fewer trajectories).")
            raise SystemExit(1)
        return

    os.makedirs(args.out, exist_ok=True)
    config = {
        "corpus_sha256": sha256_file(args.corpus),
        "model_id": args.model,
        "layers": layers,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "n_items": len(items),
        "random_init": args.random_init,
        "sample": args.sample,
        "sample_seed": args.sample_seed,
        "tools": args.tools,
    }
    _, _, toks_per_sec = run_corpus(
        items, model, layers, args.batch_size, pad_id, args.device,
        out_dir=args.out, config=config,
    )
    n_positions = assemble_shards(args.out, layers)
    assert n_positions == stats["n_positions"], (
        f"assembled {n_positions} rows, expected {stats['n_positions']}"
    )
    meta = {
        "model_id": args.model,
        "random_init": args.random_init,
        "sample": args.sample,
        "sample_seed": args.sample_seed,
        "tools": args.tools,
        "layers": layers,
        "corpus_path": args.corpus,
        "corpus_sha256": config["corpus_sha256"],
        "batch_size": args.batch_size,
        "tokens_per_sec": round(toks_per_sec),
        **stats,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {n_positions} positions x {len(layers)} layers to {args.out}")


if __name__ == "__main__":
    main()
