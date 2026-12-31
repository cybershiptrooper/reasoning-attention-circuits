"""Answer banks and the all-edges-removed KL on MATH at every candidate cut point.

The paper's answer-distribution prompt filter (Appendix "Datasets and prompt
selection"): compute L_KL(0), the KL between the unmasked and the all-zero-mask
answer distributions with the stored five-sentence suffix, at the cut points
{20, 35, 50, 65, 80, 100, 120} (sentence indices counting prompt sentences),
keep 50 when L_KL(0) >= 0.1 there and otherwise the cut with the largest
L_KL(0), and drop prompts below 0.1 everywhere.

MATH has no answer letters, so the answer distribution is over the clusters of
a candidate answer bank (Appendix "Open-ended answers"): a bank is built at each
cut point with ``build_answer_bank.build_bank_for_prompt`` (16 completions of
the forced ``\\boxed{`` at temperature 1.0, wrong answers of the 16 collection
traces, the gold answer; exact match, then two LLM judges). The cluster
probabilities are the softmax over candidate sequence log-probabilities summed
per cluster, the same readout as ``eval_candidate_bank.py``. The all-zero mask
uses the training pool of every mask: frozen prompt sentences, sentence gap 1,
prefix mode.

Judge verdicts are cached across cut points (the collection answers recur at
every cut). Banks already on disk are reused, so a requeued task resumes.

Output (one JSON per prompt, rows in the format of
``select_frozen_prompts.py``):
  {"prompt_index", "rows": [{"analysis_sentence_step", "k", "treatment",
    "status", "kl_max", "bank_path", "no_wrong_candidates", ...}]}

Usage:
  uv run python -m expts.direct_answer_circuit_discovery.scan_klmax_banks --prompt_index 3
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from dotenv import load_dotenv
from openai import OpenAI

import expts.direct_answer_circuit_discovery.build_answer_bank as bab
from expts.direct_answer_circuit_discovery.answer_bank_utils import flatten_bank_candidates
from expts.direct_answer_circuit_discovery.eval_candidate_bank import (
    _candidate_logprobs, _masked_candidate_logprobs, _cluster_probs,
)
from expts.direct_answer_circuit_discovery.eval_log_alpha import _all_zero_mask, _binary_to_per_layer_masks
from expts.direct_answer_circuit_discovery.learn import _build_prefix, load_model_eager
from utils.circuit_eval import install_clean_sdpa_forward
from utils.masks import (
    build_gap_filter, build_mode_filter, build_causal_filter, build_combined_filter, build_prompt_filter,
)
from utils.utils import clear_cuda

DATA = "data/collection/qwen3_8b/math_merged_filtered.json"


def cached_judge(judge_fn):
    """Memoise judge verdicts on (question, gold, answer, model); retry API errors."""
    cache = {}

    @functools.wraps(judge_fn)
    def wrapped(question, ground_truth, model_answer, client, model):
        key = (question, ground_truth, model_answer, model)
        if key not in cache:
            for attempt in range(6):
                try:
                    cache[key] = judge_fn(question=question, ground_truth=ground_truth,
                                          model_answer=model_answer, client=client, model=model)
                    break
                except Exception as e:  # network / rate limit
                    if attempt == 5:
                        raise
                    print(f"  judge error ({e!r}); retry {attempt + 1}")
                    time.sleep(5 * 2 ** attempt)
        return cache[key]
    return wrapped


def kl(pc, pm):
    eps = 1e-12
    pc, pm = pc.clamp_min(eps), pm.clamp_min(eps)
    return float((pc * (pc.log() - pm.log())).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Qwen/Qwen3-8B")
    ap.add_argument("--data_path", default=DATA)
    ap.add_argument("--prompt_index", type=int, required=True)
    ap.add_argument("--steps", default="20,35,50,65,80,100,120")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sentence_gap", type=int, default=1)
    ap.add_argument("--bank_root", default="results/math_paper/answer_banks")
    ap.add_argument("--output_dir", default="results/math_paper/klmax_scan")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_path = f"{args.output_dir}/p{args.prompt_index:02d}.json"
    load_dotenv()
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    bab.judge_answer = cached_judge(bab.judge_answer)

    model, tokenizer = load_model_eager(args.model_name, device="cuda")
    model.eval()
    install_clean_sdpa_forward(model)
    device = next(model.parameters()).device
    layers = list(range(model.config.num_hidden_layers))
    num_heads = model.config.num_attention_heads

    rows = []
    for step in [int(s) for s in args.steps.split(",")]:
        row = {"analysis_sentence_step": step, "k": args.k, "treatment": "frozen",
               "sentence_gap": args.sentence_gap}
        try:
            prefix_ids, sentences, _, gold, _, n_prompt = _build_prefix(
                tokenizer=tokenizer, prompt=None, data_path=args.data_path,
                prompt_index=args.prompt_index, base_answer_type="stored", analysis_timestep=None,
                analysis_sentence_step=step, sentences_after_prefix=args.k,
                min_sentence_length=10, sentence_chunk=1)
        except ValueError as e:
            rows.append({**row, "status": "too_short", "reason": str(e)})
            print(f"[s{step}] too short: {e}")
            continue
        num_sents = len(sentences)
        gap = build_gap_filter(num_sents, args.sentence_gap, device=device)
        mode = build_mode_filter(num_sents, num_sents, "prefix", device=device)
        causal = build_causal_filter(num_sents, device=device)
        prompt_f = build_prompt_filter(n_prompt, num_sents, device=device) if n_prompt else None
        combined = build_combined_filter(gap, mode, causal, prompt_f)
        n_pool = int((~combined.bool()).sum().item())

        bank_path = f"{args.bank_root}/s{step}/p{args.prompt_index:02d}.json"
        if os.path.exists(bank_path):
            bank = json.load(open(bank_path))
            print(f"[s{step}] reusing bank {bank_path}")
        else:
            bank = bab.build_bank_for_prompt(
                model=model, tokenizer=tokenizer, data_path=args.data_path,
                prompt_index=args.prompt_index, analysis_sentence_step=step,
                sentences_after_prefix=args.k, n_samples=16, temperature=1.0, max_new_tokens=64,
                judge_client=client, judge_model="meta-llama/llama-3.1-8b-instruct",
                confirm_judge_model="meta-llama/llama-3.3-70b-instruct", seed=args.seed, device=device)
            os.makedirs(os.path.dirname(bank_path), exist_ok=True)
            with open(bank_path + ".tmp", "w") as f:
                json.dump(bank, f, indent=2)
            os.replace(bank_path + ".tmp", bank_path)

        token_lists, cluster_ids, _ = flatten_bank_candidates(bank)
        answer_ids = torch.tensor(cluster_ids)
        nc = int(bank["num_clusters"])
        conts = [torch.tensor([ids], device=device) for ids in token_lists]
        pre = prefix_ids.to(device)
        t2s = torch.full((pre.shape[-1] + max(c.shape[-1] for c in conts),), -1, dtype=torch.long, device=device)
        for i, s in enumerate(sentences):
            t2s[s.start: s.end + 1] = i
        lp_clean = _candidate_logprobs(model, pre, conts, device)
        zero = _binary_to_per_layer_masks(_all_zero_mask(num_sents, len(layers), num_heads, device), layers, num_heads)
        lp_zero = _masked_candidate_logprobs(model, layers, zero, t2s, combined, True, "sdpa", pre, conts, device)
        pc, pz = _cluster_probs(lp_clean, answer_ids, nc), _cluster_probs(lp_zero, answer_ids, nc)
        row.update({
            "status": "ok", "kl_max": kl(pc, pz), "bank_path": bank_path, "num_sentences": num_sents,
            "num_prompt_sentences": n_prompt, "n_pool": n_pool, "prefix_len": int(pre.shape[-1]),
            "num_clusters": nc, "num_candidates": len(bank["candidates"]),
            "no_wrong_candidates": bool(bank["no_wrong_candidates"]),
            "clean_cluster_probs": pc.tolist(), "zero_cluster_probs": pz.tolist(),
            "clean_p_gold": float(pc[int(bank["target_cluster"])]),
            "bank_clean_fraction_correct": bank.get("clean_fraction_correct"),
        })
        rows.append(row)
        print(f"[s{step}] pool {n_pool}, clusters {nc}, KL(0) {row['kl_max']:.4f}, "
              f"clean P(gold) {row['clean_p_gold']:.3f}, no_wrong {row['no_wrong_candidates']}")
        clear_cuda()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"model_name": args.model_name, "data_path": args.data_path,
                   "prompt_index": args.prompt_index, "rows": rows}, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
