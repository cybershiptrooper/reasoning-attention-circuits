"""Evaluate every MATH mask of one prompt and one arm (Figure 3 metrics, open-ended answers).

Arms: ``answer_preservation`` and ``correct_answer`` (one trained mask per
sparsity), ``matryoshka`` and ``local_connection`` (one set of scores,
thresholded at 12 sparsities), ``random`` (3 random masks per sparsity over
the same pool).
Each (mask, target sparsity) is binarised with top-k over the eligible pool
(frozen prompt sentences, sentence gap 1) and scored on:

- ``fixed``: the stored five-sentence suffix + probe suffix; candidate-bank
  cluster distribution, P(gold), reward gap and KL(clean || masked), with the
  all-zero ceiling (``eval_candidate_bank.py`` readout);
- ``sets``: answer-distribution KL and P(gold) per continuation on the clean
  candidate rollout bank, sets A, B (training) and C (``build_candidate_rollout_bank.py``);
- ``rollouts``: 32 continuations (``--n_rollouts``) of at most 200 tokens sampled from the masked
  model (temperature 0.7, seed shared with the unmasked rollouts), probe
  suffix, then the cluster distribution with the mask on: P(gold) and
  KL(q_clean of the stored trace || q_masked).

Writes one JSON per (arm, mask, sparsity[, random sample]) under
``results/math/<arm>/eval_math/``; existing files are skipped.

Usage: uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm answer_preservation

Other directories: ``--mask_dir`` selects the mask files, ``--out_dir`` puts their results elsewhere, and ``--n_rollouts 0`` skips the sampled continuations
(the ``rollouts`` block is then null).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from expts.direct_answer_circuit_discovery.candidate_rollouts import bank_paths, path_logprobs, cluster_probs, kl
from expts.direct_answer_circuit_discovery.eval_log_alpha import (
    _scores_to_log_alpha, _build_binary_mask, _binary_to_per_layer_masks, _all_zero_mask,
)
from expts.direct_answer_circuit_discovery.eval_masked_rollouts import _install_mask_on_model, _clear_mask_from_model
from expts.direct_answer_circuit_discovery.eval_onpolicy_kl import (
    _get_model, _prefix_and_sentences, _sample_continuations, _filters, _token_to_sent, _write,
)
from utils.masks import NodeMask
from utils.utils import clear_cuda

DATA = "data/collection/qwen3_8b/math_open_filtered.json"
ROOT = "results/math"
SP12 = [0.01, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
ARM_DIRS = {
    "answer_preservation": f"{ROOT}/answer_preservation",
    "correct_answer": f"{ROOT}/correct_answer",
    "local_connection": f"{ROOT}/local_connection",
    "matryoshka": f"{ROOT}/matryoshka",
    "random": f"{ROOT}/random",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--arm", choices=sorted(ARM_DIRS), required=True)
    ap.add_argument("--selection", default="configs/math/prompts.json")
    ap.add_argument("--data_path", default=DATA)
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--n_rollouts", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rows_per_forward", type=int, default=8)
    ap.add_argument("--mask_dir", default=None, help="directory of the trained masks (default <arm dir>/masks)")
    ap.add_argument("--out_dir", default=None, help="default <arm dir>/eval_math")
    args = ap.parse_args()

    sel = next(r for r in json.load(open(args.selection)) if r["prompt"] == f"p{args.prompt}")
    step = sel["step"]
    key = f"p{args.prompt:02d}_s{step}"
    bank = json.load(open(sel["answer_bank"]))
    rbank = json.load(open(sel["rollout_bank"]))
    suffix, paths, cluster_ids = bank_paths(bank)
    assert paths == rbank["candidate_paths"]
    cids, nc, gold = torch.tensor(cluster_ids), int(bank["num_clusters"]), int(bank["target_cluster"])

    # (label, NodeMask or None for random, target sparsity, random sample, mask file)
    jobs = []
    d = ARM_DIRS[args.arm]
    if args.arm in ("answer_preservation", "correct_answer"):
        mask_dir = args.mask_dir or f"{d}/masks"
        for f in sorted(glob.glob(f"{mask_dir}/{key}_tsp*.json")):
            nm = NodeMask.from_json(f)
            jobs.append((Path(f).stem, nm, float(nm.metadata["target_sparsity"]), None, f))
    elif args.arm == "matryoshka":
        # Matryoshka attribution: one ordering per prompt, thresholded at every sparsity of the grid
        f = f"{args.mask_dir or d + '/masks'}/{key}.json"
        nm = NodeMask.from_json(f)
        jobs = [(f"{key}_tsp{round(s * 100):02d}", nm, s, None, f) for s in SP12]
    elif args.arm == "local_connection":
        nm = NodeMask.from_json(sel["ta_mask"])
        jobs = [(f"{key}_tsp{round(s * 100):02d}", nm, s, None, sel["ta_mask"]) for s in SP12]
    else:
        jobs = [(f"{key}_tsp{round(s * 100):02d}_r{r}", None, s, r, None)
                for s in SP12 for r in range(args.n_random)]
    out_dir = args.out_dir or f"{d}/eval_math"
    jobs = [j for j in jobs if not os.path.exists(f"{out_dir}/{j[0]}.json")]
    print(f"{len(jobs)} cells to evaluate")
    if not jobs:
        return

    ctx = {}
    model, tokenizer = _get_model("Qwen/Qwen3-8B", ctx)
    model.eval()
    device = next(model.parameters()).device
    layers = list(range(model.config.num_hidden_layers))
    num_heads = model.config.num_attention_heads
    prefix0, sentences, _, n_prompt = _prefix_and_sentences(tokenizer, args.data_path, args.prompt, step, 0)
    prefix5, _, _, _ = _prefix_and_sentences(tokenizer, args.data_path, args.prompt, step, 5)
    assert int(prefix0.shape[-1]) == rbank["prefix_len"]
    num_sents = len(sentences)
    combined, _ = _filters({"num_frozen_prompt_sentences": n_prompt}, num_sents, 1, "prefix", True, n_prompt, device)
    valid = ~combined.bool()
    n_valid = int(valid.sum().item())
    t2s = _token_to_sent(sentences, max(prefix5.shape[-1], prefix0.shape[-1] + 220) + len(suffix)
                         + max(len(p) for p in paths) + 5, device)
    suffix_t = torch.tensor([suffix], dtype=torch.long, device=device)
    p0, p5 = prefix0.to(device), prefix5.to(device)

    def dist(context):
        return cluster_probs(path_logprobs(model, context, paths, args.rows_per_forward), cids, nc)

    def install(binary):
        _install_mask_on_model(model, layers, _binary_to_per_layer_masks(binary, layers, num_heads), t2s, combined, True)

    fixed_ctx = torch.cat([p5, suffix_t], dim=-1)
    q_fixed_clean = dist(fixed_ctx)
    install(_all_zero_mask(num_sents, len(layers), num_heads, device))
    kl_max_fixed = float(kl(q_fixed_clean, dist(fixed_ctx)))
    _clear_mask_from_model(model, layers)
    # unmasked rollouts with the seed every masked rollout uses
    clean_rolls = (_sample_continuations(model, tokenizer, prefix0, args.n_rollouts, 200, 0.7, args.seed, 16)
                   if args.n_rollouts else [])
    clean_roll_q = [dist(torch.cat([p0, torch.tensor([t], device=device), suffix_t], -1)) for t in clean_rolls]

    for label, nm, tsp, r, mpath in jobs:
        if nm is None:
            g = torch.Generator().manual_seed(args.seed * 1_000_003 + args.prompt * 1009 + round(tsp * 100) * 31 + r)
            la = torch.rand(num_sents, num_sents, generator=g).to(device)
        else:
            la = _scores_to_log_alpha(nm.scores, nm.score_readout).to(device)
            assert la.shape == (num_sents, num_sents), (label, la.shape, num_sents)
        binary = _build_binary_mask(la, "top_k", tsp, valid)
        n_removed = int(((binary == 0) & valid).sum().item())
        install(binary)
        q_fixed = dist(fixed_ctx)
        sets = {}
        for name in ("A", "B", "C"):
            rows = []
            for roll in rbank["sets"][name]["rollouts"]:
                qm = dist(torch.cat([p0, torch.tensor([roll["tokens"]], device=device), suffix_t], -1))
                rows.append({"kl": float(kl(torch.tensor(roll["clean_cluster_probs"]), qm)), "kl_max": roll["kl_max"],
                             "p_gold": float(qm[gold])})
            sets[name] = {"kl": [x["kl"] for x in rows], "kl_max": [x["kl_max"] for x in rows],
                          "kl_median": float(np.median([x["kl"] for x in rows])),
                          "kl_mean": float(np.mean([x["kl"] for x in rows])),
                          "p_gold": [x["p_gold"] for x in rows]}
        rolls = (_sample_continuations(model, tokenizer, prefix0, args.n_rollouts, 200, 0.7, args.seed, 16)
                 if args.n_rollouts else [])
        roll_q = [dist(torch.cat([p0, torch.tensor([t], device=device), suffix_t], -1)) for t in rolls]
        _clear_mask_from_model(model, layers)
        clear_cuda()
        out = {
            "arm": args.arm, "label": label, "mask_path": mpath,
            "random_sample": r, "prompt_index": args.prompt, "analysis_sentence_step": step,
            "target_sparsity": tsp, "n_removed": n_removed, "n_valid": n_valid,
            "achieved_sparsity": n_removed / n_valid, "answer_bank": sel["answer_bank"],
            "rollout_bank": sel["rollout_bank"], "gold_cluster": gold,
            "fixed": {"clean_cluster_probs": q_fixed_clean.tolist(), "masked_cluster_probs": q_fixed.tolist(),
                      "p_gold_clean": float(q_fixed_clean[gold]), "p_gold": float(q_fixed[gold]),
                      "reward_gap": float(q_fixed[gold] - max([q_fixed[c] for c in range(nc) if c != gold], default=0.0)),
                      "kl": float(kl(q_fixed_clean, q_fixed)), "kl_max": kl_max_fixed},
            "sets": sets,
            "rollouts": {"n": args.n_rollouts, "max_new_tokens": 200, "temperature": 0.7, "seed": args.seed,
                         "texts": [tokenizer.decode(t) for t in rolls],
                         "masked_cluster_probs": [q.tolist() for q in roll_q],
                         "p_gold": [float(q[gold]) for q in roll_q],
                         "p_gold_median": float(np.median([float(q[gold]) for q in roll_q])),
                         "kl_vs_trace": [float(kl(q_fixed_clean, q)) for q in roll_q],
                         "unmasked_texts": [tokenizer.decode(t) for t in clean_rolls],
                         "unmasked_cluster_probs": [q.tolist() for q in clean_roll_q],
                         "unmasked_p_gold_median": float(np.median([float(q[gold]) for q in clean_roll_q]))}
                        if args.n_rollouts else None,
        }
        _write(f"{out_dir}/{label}.json", out)
        print(f"{label}: sp {out['achieved_sparsity']:.3f} fixed KL {out['fixed']['kl']:.4f} "
              f"P(gold) {out['fixed']['p_gold']:.3f} | set A median KL {sets['A']['kl_median']:.4f} "
              + (f"| rollouts P(gold) median {out['rollouts']['p_gold_median']:.3f}" if args.n_rollouts else ""))


if __name__ == "__main__":
    main()
