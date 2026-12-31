"""Run the jobs of a .jsonl file (one JSON object per line) in one process, so the model loads once.
Finished outputs are skipped. ``kind`` selects the job: ``clean`` samples suffixes from the unmasked model,
``cell`` evaluates a mask on 32 held-out and on newly generated suffixes, ``setA`` / ``setB`` / ``setC``
evaluate it on one set of recorded suffixes. ``--shard`` and ``--num_shards`` split the file over processes.

Usage:
    uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
        --manifest configs/jobs/gpqa8b_p08_s80_eval.jsonl
"""
import argparse
import json
import os
import time
import traceback
from argparse import Namespace

from expts.direct_answer_circuit_discovery.eval_onpolicy_kl import build_clean_rollouts, run_cell
from expts.direct_answer_circuit_discovery.eval_onpolicy_setB import run_setA, run_setB, run_setC
from utils.utils import clear_cuda


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--n_rollouts", type=int, default=32)
    ap.add_argument("--gen_batch", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output_suffix", default="", help="appended before .json")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.manifest) if l.strip()]
    n = len(tasks)
    lo, hi = (n * args.shard) // args.num_shards, (n * (args.shard + 1)) // args.num_shards
    mine = tasks[lo:hi][: args.limit]
    print(f"[shard {args.shard}/{args.num_shards}] tasks {lo}:{hi} ({len(mine)} to run)", flush=True)
    ctx, t0 = {}, time.time()
    done = skip = fail = 0
    for i, t in enumerate(mine):
        out = t["output"]
        if args.output_suffix:
            out = out[: -len(".json")] + args.output_suffix + ".json"
        if os.path.exists(out) and os.path.getsize(out) > 0:
            skip += 1
            continue
        t = dict(t)
        if args.output_suffix and t.get("clean_path"):
            t["clean_path"] = t["clean_path"][: -len(".json")] + args.output_suffix + ".json"
        ns = Namespace(**{k: v for k, v in t.items() if k not in ("kind", "group", "output")}, output=out,
                       n_rollouts=args.n_rollouts, gen_batch=args.gen_batch, max_new_tokens=args.max_new_tokens,
                       temperature=args.temperature, seed=args.seed, alpha=args.alpha)
        ts = time.time()
        print(f"\n[{i + 1}/{len(mine)}] {t['kind']} {t['group']} {os.path.basename(out)}", flush=True)
        try:
            {"clean": build_clean_rollouts, "cell": run_cell, "setA": run_setA, "setB": run_setB, "setC": run_setC}[t["kind"]](ns, ctx)
            done += 1
        except Exception:
            fail += 1
            print(f"FAILED {out}\n{traceback.format_exc()}", flush=True)
            clear_cuda()
        print(f"  [{time.time() - ts:.0f}s; shard elapsed {time.time() - t0:.0f}s]", flush=True)
    print(f"\n[shard {args.shard}] done={done} skipped={skip} failed={fail} in {time.time() - t0:.0f}s")
    raise SystemExit(1 if fail else 0)


if __name__ == "__main__":
    main()
