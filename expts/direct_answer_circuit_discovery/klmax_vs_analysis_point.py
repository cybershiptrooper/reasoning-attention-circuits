"""KL_max as a function of analysis point and post-analysis context k.

For one prompt, computes the all-learnable-edges-ablated ceiling
KL(P_clean || P_all_ablated) over the answer letters — the same
``kl_max`` row `eval_log_alpha.py` writes — at a grid of analysis
sentence steps and k values, under a chosen prompt treatment (frozen or
maskable). One model load per invocation; one output JSON per prompt.

Motivated by the Qwen3-32B GPQA finding that the frozen-prompt KL_max is
tiny (median 0.053) at the default analysis point (sentence 50, k = 5):
is that true at every point in the chain of thought, or did the default
land somewhere insensitive?

Usage:
  uv run python -m expts.direct_answer_circuit_discovery.klmax_vs_analysis_point \
      --model_name Qwen/Qwen3-32B \
      --data_path data/collection/qwen3_32b/gpqa_filtered.json \
      --prompt_index 3 \
      --analysis_steps 30,50,70,90,110,130 \
      --ks 5 --extra_k_sweep_at 50 --extra_ks 0,2,10 \
      --output results/prefix_selection/gpqa32b/p03.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from utils.masks import (
    build_gap_filter,
    build_mode_filter,
    build_causal_filter,
    build_combined_filter,
    build_prompt_filter,
)
from utils.circuit_eval import install_clean_sdpa_forward, remove_handles
from utils.utils import set_seed, clear_cuda
from expts.direct_answer_circuit_discovery.probe import (
    answer_probs_from_logits, build_answer_probe, DEFAULT_SUFFIX,
    DEFAULT_ANSWER_LETTERS,
)
from expts.direct_answer_circuit_discovery.learn import (
    _build_prefix, load_model_eager,
)
from expts.direct_answer_circuit_discovery.eval_log_alpha import (
    _evaluate_mask, _all_zero_mask, _kl,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--prompt_index", type=int, required=True)
    ap.add_argument("--analysis_steps", type=str, default="30,50,70,90,110,130")
    ap.add_argument("--ks", type=str, default="5",
                    help="k values evaluated at every analysis step")
    ap.add_argument("--extra_k_sweep_at", type=int, default=None,
                    help="One analysis step at which to additionally sweep "
                    "--extra_ks")
    ap.add_argument("--extra_ks", type=str, default="0,2,10")
    ap.add_argument("--treatments", type=str, default="frozen",
                    help="Comma list of prompt treatments to scan: "
                    "'frozen' (prompt edges pinned at 1.0, ablate only "
                    "reasoning-to-reasoning attention) and/or 'maskable' "
                    "(prompt edges ablated too)")
    ap.add_argument("--sentence_gap", type=int, default=1)
    ap.add_argument("--answer_letters", type=str, default=None)
    ap.add_argument("--probe_suffix", type=str, default=DEFAULT_SUFFIX,
                    help="Answer-probe suffix (default the thinking-model suffix; non-reasoning models "
                    "need one without </think>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    set_seed(args.seed)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if args.answer_letters:
        answer_letters = [s for s in args.answer_letters.split(",")]
    else:
        answer_letters = list(DEFAULT_ANSWER_LETTERS)
    probe = build_answer_probe(
        tokenizer, suffix=args.probe_suffix, answer_letters=answer_letters,
    )

    model, _ = load_model_eager(args.model_name, device=args.device)
    target_device = next(model.parameters()).device
    sdpa_handles = install_clean_sdpa_forward(model)
    layers = list(range(model.config.num_hidden_layers))
    num_heads = model.config.num_attention_heads

    treatments = [t.strip() for t in args.treatments.split(",") if t.strip()]
    for t in treatments:
        if t not in ("frozen", "maskable"):
            raise ValueError(f"unknown treatment {t!r}")
    cells = []
    for treatment in treatments:
        for step in [int(s) for s in args.analysis_steps.split(",")]:
            for k in [int(s) for s in args.ks.split(",")]:
                cells.append((treatment, step, k))
        if args.extra_k_sweep_at is not None:
            for k in [int(s) for s in args.extra_ks.split(",")]:
                cells.append((treatment, args.extra_k_sweep_at, k))

    rows = []
    for treatment, step, k in cells:
        try:
            (
                prefix_ids, sentences, _, correct_answer, _,
                num_prompt_sentences,
            ) = _build_prefix(
                tokenizer=tokenizer,
                prompt=None,
                data_path=args.data_path,
                prompt_index=args.prompt_index,
                base_answer_type="stored",
                analysis_timestep=None,
                analysis_sentence_step=step,
                sentences_after_prefix=k,
                min_sentence_length=10,
                sentence_chunk=1,
            )
        except (ValueError, AssertionError) as e:
            rows.append({
                "treatment": treatment,
                "analysis_sentence_step": step, "k": k,
                "status": f"skipped: {e}",
            })
            continue

        num_sents = len(sentences)
        prefix_len = prefix_ids.shape[-1]
        input_ids = prefix_ids.to(target_device)
        continuation = probe.make_continuation(target_device)
        full_input = torch.cat([input_ids, continuation], dim=-1)
        full_len = full_input.shape[-1]

        gap_filter = build_gap_filter(
            num_sents, args.sentence_gap, device=target_device,
        )
        mode_filter = build_mode_filter(
            num_sents, num_sents, "prefix", device=target_device,
        )
        causal_filter = build_causal_filter(num_sents, device=target_device)
        prompt_filter = (
            build_prompt_filter(
                num_prompt_sentences, num_sents, device=target_device,
            )
            if treatment == "frozen" else None
        )
        combined_filter = build_combined_filter(
            gap_filter, mode_filter, causal_filter, prompt_filter
        )
        n_learnable = int((~combined_filter.bool()).sum().item())

        token_to_sent = torch.full(
            (full_len,), -1, dtype=torch.long, device=target_device,
        )
        for idx, sent in enumerate(sentences):
            token_to_sent[sent.start: sent.end + 1] = idx

        with torch.no_grad():
            clean_logits = model(full_input).logits
        clean_p = answer_probs_from_logits(clean_logits, probe, prefix_len).cpu()
        del clean_logits
        clear_cuda()

        p_zero = _evaluate_mask(
            model, layers, num_heads, full_input, prefix_len, probe,
            _all_zero_mask(num_sents, len(layers), num_heads, target_device),
            token_to_sent, combined_filter, target_device,
            True, "sdpa",
        )
        kl_max = _kl(clean_p, p_zero)

        target_id = None
        if correct_answer is not None:
            stripped = [l.strip() for l in probe.answer_letters]
            if correct_answer.strip() in stripped:
                target_id = stripped.index(correct_answer.strip())
        rows.append({
            "treatment": treatment,
            "analysis_sentence_step": step,
            "k": k,
            "status": "ok",
            "kl_max": kl_max,
            "num_sentences": num_sents,
            "num_prompt_sentences": num_prompt_sentences,
            "n_learnable_edges": n_learnable,
            "prefix_len": prefix_len,
            "clean_answer_probs": clean_p.tolist(),
            "ablated_answer_probs": p_zero.tolist(),
            "clean_p_correct": (
                float(clean_p[target_id]) if target_id is not None else None
            ),
            "ablated_p_correct": (
                float(p_zero[target_id]) if target_id is not None else None
            ),
        })
        print(f"  [{treatment}] step={step} k={k}: kl_max={kl_max:.4f} "
              f"(S={num_sents}, prompt sents={num_prompt_sentences})")

    remove_handles(sdpa_handles)
    out = {
        "model_name": args.model_name,
        "data_path": args.data_path,
        "prompt_index": args.prompt_index,
        "treatments": treatments,
        "sentence_gap": args.sentence_gap,
        "answer_letters": probe.answer_letters,
        "probe_suffix": args.probe_suffix,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
