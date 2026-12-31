"""Select prompts + analysis points from a frozen-prompt KL_max scan, with the
rule of the paper: keep analysis
step 50 when its frozen ceiling (k = 5) clears the threshold, else the scanned
step with the largest ceiling; drop prompts that never clear it; keep at most
--max_prompts ranked by ceiling. Output: [{prompt, step, klmax}].

Usage: uv run python -m expts.direct_answer_circuit_discovery.select_frozen_prompts \
    --scan_dir results/prefix_selection/mmlu32b \
    --output results/prefix_selection/mmlu32b.json
"""
import argparse
import glob
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--preferred_step", type=int, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max_prompts", type=int, default=25)
    args = ap.parse_args()

    sel, dropped = [], []
    files = sorted(glob.glob(f"{args.scan_dir}/p*.json"))
    if not files:
        sys.exit(f"no scan outputs in {args.scan_dir}")
    for f in files:
        d = json.load(open(f))
        p = d["prompt_index"]
        rows = [r for r in d["rows"] if r.get("status") == "ok"
                and r["treatment"] == "frozen" and r["k"] == args.k]
        by_step = {r["analysis_sentence_step"]: r["kl_max"] for r in rows}
        if not by_step:
            dropped.append((p, "no usable analysis step"))
            continue
        if by_step.get(args.preferred_step, -1) >= args.threshold:
            step = args.preferred_step
        else:
            step = max(by_step, key=by_step.get)
        if by_step[step] < args.threshold:
            dropped.append((p, f"max klmax {by_step[step]:.4f} at step {step}"))
            continue
        sel.append({"prompt": f"p{p}", "step": step, "klmax": by_step[step],
                    "steps_ok": sorted(s for s, v in by_step.items() if v >= args.threshold)})
    sel.sort(key=lambda r: -r["klmax"])
    sel = sel[:args.max_prompts]
    for r in sel:
        print(f"{r['prompt']:>4} step {r['step']:>3} klmax {r['klmax']:.4f}  steps clearing: {r['steps_ok']}")
    for p, why in dropped:
        print(f"dropped p{p}: {why}")
    print(f"{len(sel)} selected of {len(files)} scanned ({len(dropped)} dropped)")
    with open(args.output, "w") as fh:
        json.dump([{k: v for k, v in r.items() if k != "steps_ok"} for r in sel], fh, indent=1)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
