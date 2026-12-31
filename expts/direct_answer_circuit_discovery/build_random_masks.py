"""Random masks as NodeMask files, so that the evaluations of a learned mask also run on the random baseline.

``eval_random_masks.py`` scores random masks on the stored suffix but saves no masks. The held-out and
generated suffixes need a mask file, which this script writes (score 1 on kept cells, 0 elsewhere,
``raw_score`` readout). The top-k at the file's sparsity is exactly the kept set, and the kept set is
sample 0 of ``eval_random_masks.py`` (same RNG seed tuple and the same learnable pool).

Metadata (prompt, analysis step, frozen prompt sentences, letters, target letter, rollout bank) is copied
from one learned mask of the same prompt, so every evaluator sees the same settings.

Usage:
  uv run python -m expts.direct_answer_circuit_discovery.build_random_masks \\
      --template_mask results/answer_preservation/masks/gpqa8b_p08_s80_tsp40.json \\
      --sparsities 0.2,0.4,0.6,0.8 --output_dir results/random/masks --file_name gpqa8b_p08_s80
Writes <output_dir>/<file_name>_tsp<NN>.json, one mask per sparsity. Existing files are kept.
"""
import argparse
import copy
import json
import os

import numpy as np

from utils.masks import (build_gap_filter, build_mode_filter, build_causal_filter, build_combined_filter,
                         build_prompt_filter)

SEED = 42


def load(p):
    with open(p) as f:
        return json.load(f)


def pool(md, num_sents):
    """Flat indices of the learnable cells, in the order eval_random_masks.py samples from."""
    num_frozen = int(md.get("num_frozen_prompt_sentences", 0) or 0)
    combined = build_combined_filter(
        build_gap_filter(num_sents, md["sentence_gap"]),
        build_mode_filter(num_sents, num_sents, md["mask_mode"]),
        build_causal_filter(num_sents),
        build_prompt_filter(num_frozen, num_sents) if num_frozen else None)
    return (~combined.bool()).flatten().nonzero(as_tuple=True)[0].numpy()


def random_mask(template, s):
    """NodeMask dict for sample 0 of eval_random_masks.py at sparsity s."""
    md = template["metadata"]
    n = len(template["sentences"])
    valid_idx = pool(md, n)
    n_keep = max(0, int(round((1.0 - s) * len(valid_idx))))
    rng = np.random.default_rng((SEED, md["prompt_index"], int(round(s * 1000)), 0))
    keep = rng.choice(valid_idx, size=n_keep, replace=False)
    scores = np.zeros(n * n)
    scores[keep] = 1.0
    out = copy.deepcopy(template)
    out["algorithm"] = "random_mask"
    out["scores"] = scores.reshape(n, n).tolist()
    keep_md = ["mode", "objective", "data_path", "prompt_index", "base_answer_type", "analysis_sentence_step",
               "sentences_after_prefix", "sentence_gap", "mask_mode", "mask_granularity", "num_prefix_sentences",
               "num_frozen_prompt_sentences", "num_prompt_sentences", "freeze_prompt_sentences", "learnable_region",
               "probe_suffix", "probe_suffix_token_ids", "prefix_len", "answer_letters", "answer_token_ids",
               "answer_logit_position", "answer_probs_clean", "correct_answer", "target_answer_id", "target_letter",
               "rollout_bank", "num_heads", "attention_backend"]
    out["metadata"] = {k: md[k] for k in keep_md if k in md}
    out["metadata"].update(score_readout="raw_score", target_sparsity=s, random_seed_tuple=[SEED, md["prompt_index"],
                           int(round(s * 1000)), 0], n_valid=int(len(valid_idx)), n_keep=n_keep,
                           template_mask=template["_path"])
    return out, len(valid_idx)


def write_mask(path, d):
    d = {k: v for k, v in d.items() if k != "_path"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(d, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template_mask", required=True, help="a learned mask of the same prompt")
    ap.add_argument("--sparsities", default="0.01,0.05,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--file_name", required=True)
    args = ap.parse_args()
    template = load(args.template_mask)
    template["_path"] = args.template_mask
    for s in [float(x) for x in args.sparsities.split(",")]:
        d, _ = random_mask(template, s)
        path = f"{args.output_dir}/{args.file_name}_tsp{int(round(s * 100)):02d}.json"
        write_mask(path, d)
        print("wrote", path)


if __name__ == "__main__":
    main()
