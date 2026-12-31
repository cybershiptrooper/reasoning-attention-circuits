# Guiding Attention Circuit Discovery with Reasoning Outcomes

Code for the paper. We find small sets of attention connections between sentences that are enough for a reasoning model to reach a given outcome, such as the same final answer.

## Overview

We cut a reasoning trace after a chosen sentence.

- The **prefix** is the question and the reasoning before the cut.
- A **suffix** is a continuation after the cut. The **stored suffix** is the next five sentences of the original trace.
- A **connection** is the attention from one reasoning sentence in the prefix to an earlier one, in all layers and heads.
- A **mask** removes a fraction of the connections. This fraction is the **sparsity**.
- The **answer distribution** is the model's probability of each answer option right after the text `</think> I think the answer is`.

For each prefix, we train a mask that removes a target fraction of the connections while the model still meets an objective:

| Task | The masked model should |
|---|---|
| Answer preservation | keep its answer distribution |
| Correct answer | give the correct answer more probability |
| Shortening | finish its reasoning sooner |

We compare trained masks with two baselines: **random masks** and a **local-connection baseline**, adapted from [Thought Anchors](https://arxiv.org/abs/2506.19143), which keeps the connections that most affect the next token.

## Setup

You need Linux, [uv](https://docs.astral.sh/uv/), and one 80 GB NVIDIA GPU for Qwen3-8B or two for Qwen3-32B.

```bash
git clone https://github.com/cybershiptrooper/reasoning-attention-circuits.git
cd reasoning-attention-circuits
uv sync
uv run hf auth login
```

The login is for two gated Hugging Face repositories. Accept the terms of [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) and of [Llama 3.2 1B Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), which extracts final answers from the traces.

The MATH experiments and the sentence labels also call LLMs through [OpenRouter](https://openrouter.ai). For these, put `OPENROUTER_API_KEY=<key>` in a `.env` file in the repository root.

## Quick start

These steps train and evaluate one answer-preservation mask for Qwen3-8B on one GPQA question at 40% sparsity. Run all commands from the repository root.

**1. Sample reasoning traces.** This samples 16 traces per question and keeps the questions that the model answers correctly 25–75% of the time.

```bash
uv run python -m expts.forking_paths.data_collection_new \
    --model_name Qwen/Qwen3-8B --dataset_names GPQA --num_examples 198 --shuffle \
    --num_paths 16 --max_new_tokens 50000 --return_alternate_texts

uv run python -m expts.analyse_collected_data \
    --data data/collection/qwen3_8b/gpqa.json \
    --filtered-output data/collection/qwen3_8b/gpqa_filtered.json
```

The next steps use question 8 of the filtered file (counting from 0), cut after sentence 80. Sampled traces differ between runs, so your question 8 may be another question. If its trace is too short, pick another question or an earlier cut, as described [below](#other-questions-and-sparsities).

**2. Score the local connections.** The scores serve as a baseline and as the starting point for training. This takes about 40 minutes on an H100.

```bash
uv run python -m expts.direct_answer_circuit_discovery.thought_anchors_compat \
    --config configs/local_connection/gpqa8b_p08_s80.yaml
```

**3. Sample suffixes.** This samples 32 suffixes for training and 32 held-out suffixes from the unmasked model.

```bash
uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
    --manifest configs/jobs/gpqa8b_p08_s80_suffixes.jsonl
```

**4. Train the mask.** This takes about an hour on an H100.

```bash
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/answer_preservation/gpqa8b_p08_s80_tsp40.yaml
```

**5. Evaluate.** The first command writes a random mask with the same sparsity. The second evaluates the trained mask and both baselines.

```bash
uv run python -m expts.direct_answer_circuit_discovery.build_random_masks \
    --template_mask results/answer_preservation/masks/gpqa8b_p08_s80_tsp40.json \
    --sparsities 0.4 --output_dir results/random/masks --file_name gpqa8b_p08_s80

uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
    --manifest configs/jobs/gpqa8b_p08_s80_eval.jsonl
```

Each mask gets one file in `results/eval/`. The main fields are:

| Field | Contents |
|---|---|
| `clean_rollout_kl` | one entry per held-out suffix: the KL between the unmasked and masked answer distributions (`kl`), the same KL with every connection removed (`kl_max`), and the masked answer probabilities. The paper reports the median of `kl / kl_max`. |
| `kl_means` | KL between the mean answer distributions of 32 unmasked suffixes and 32 suffixes that the masked model generates |
| `masked_rollouts` | text and answer probabilities of each generated suffix |

### Other questions and sparsities

File names give the question and the cut: `gpqa8b_p08_s80_tsp40` is GPQA with Qwen3-8B, question 8, cut after sentence 80, 40% sparsity. The sentence count includes the question.

For another question or cut, copy the config and job files and change `prompt_index`, `analysis_sentence_step` and the paths.

For another sparsity, override the training config:

```bash
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/answer_preservation/gpqa8b_p08_s80_tsp40.yaml \
    --target_sparsity 0.6 --file_name gpqa8b_p08_s80_tsp60
```

Then evaluate as in step 5, with `--sparsities 0.6` for the random mask and with `target_sparsity`, `mask_path` and `output` changed in a copy of the job file.

## Correct answer

This task trains on the stored suffix, so it only needs the data from step 1 of the quick start. The evaluation also needs the suffixes from step 3.

```bash
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/correct_answer/gpqa8b_p08_s80_tsp40.yaml

uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
    --manifest configs/jobs/gpqa8b_p08_s80_eval_correct_answer.jsonl
```

The paper reports the median probability of the correct answer over suffixes. For held-out suffixes, read it from `masked_answer_probs` in `clean_rollout_kl`. For generated suffixes, read it from `answer_probs` in `masked_rollouts`. Both follow the order of `answer_letters`. The suffix file from step 3 stores the `correct_answer`.

## Shortening

This task uses the unfiltered traces. The example uses AQuA, which you sample as in step 1 of the quick start with `--dataset_names AQuA --num_examples 254`.

```bash
# 1. Choose questions and cuts, and sample 16 continuations at each cut
uv run python -m expts.cot_termination_circuit_discovery.scan_early_analysis_points \
    --data_paths data/collection/qwen3_8b/aqua.json --output_dir results/shortening

# 2. Find the paragraph breaks where each continuation could stop
uv run python -m expts.cot_termination_circuit_discovery.build_boundary_data \
    --bank_path results/shortening/banks/aqua_p004_s198.json \
    --output results/shortening/boundary_data/aqua_p004_s198.json

# 3. Train
uv run python -m expts.cot_termination_circuit_discovery.run \
    --config configs/shortening/aqua_p004_s198_tsp40.yaml

# 4. Evaluate the trained mask, two random masks and the unmasked model
uv run python -m expts.cot_termination_circuit_discovery.eval_termination_rollouts \
    --mask_path results/shortening/masks/aqua_p004_s198_tsp40.json \
    --bank_path results/shortening/banks/aqua_p004_s198.json \
    --n_rollouts 16 --horizon 4096 --n_random_masks 2 --sentence_gap 1 \
    --probe_at_horizon --skip_snis_check \
    --output results/shortening/eval/aqua_p004_s198_tsp40.json

# 5. Evaluate the local-connection baseline
uv run python -m expts.cot_termination_circuit_discovery.eval_thought_anchors_termination \
    --bank_path results/shortening/banks/aqua_p004_s198.json \
    --target_sparsities 0.4 --sentence_gap 1 --probe_at_horizon \
    --output_dir results/shortening/eval_local_connection
```

Step 1 names its files after the questions and cuts it selects. If yours differ from `aqua_p004_s198`, use your names in the later steps and in the config.

Each output file has a `summary` per mask. `median_tokens_to_termination` is the median number of tokens until the model stops reasoning, and `termination_rate` is the fraction of suffixes that stop within `--horizon` tokens.

## MATH

MATH has no answer options. Its answer distribution covers a bank of candidate answers that we sample from the model and group by meaning. Sample the traces as in step 1 of the quick start with `--dataset_names MATH_open`, and write the filtered file to `data/collection/qwen3_8b/math_open_filtered.json`.

```bash
# 1. Build answer banks at each candidate cut, and choose the cut
uv run python -m expts.direct_answer_circuit_discovery.scan_klmax_banks --prompt_index 4
uv run python -m expts.direct_answer_circuit_discovery.select_frozen_prompts \
    --scan_dir results/math/prefix_selection --output results/math/selected_cuts.json

# 2. Sample suffixes (one training set and two held-out sets of 32)
uv run python -m expts.direct_answer_circuit_discovery.build_candidate_rollout_bank \
    --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --prompt_index 4 --analysis_sentence_step 50 \
    --answer_bank_path results/math/answer_banks/s50/p04.json \
    --output results/math/suffixes/p04_s50.json

# 3. Score the local connections, then train a mask for each task
uv run python -m expts.direct_answer_circuit_discovery.thought_anchors_compat \
    --config configs/math/local_connection_p04_s50.yaml
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/math/answer_preservation_p04_s50_tsp40.yaml
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/math/correct_answer_p04_s50_tsp40.yaml

# 4. Evaluate both trained masks and both baselines
for arm in answer_preservation correct_answer local_connection random; do
    uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm $arm
done
```

Step 1 writes the chosen cut to `results/math/selected_cuts.json`. If it is not 50, change it in the later commands, in the configs and in `configs/math/prompts.json`, which tells the evaluation where to find each question's files.

The evaluation writes to `results/math/<arm>/eval_math/`. Sets `A` and `C` in the output are held out, and set `B` is the training set.

## Reproducing the paper

**Choosing the cut.** For the answer tasks, we test several cuts per question and measure the answer KL when every connection is removed. We cut after sentence 50 if this KL is at least 0.1 there, and otherwise where it is largest. Questions below 0.1 at every cut are dropped, and at most 25 questions with the largest KL are kept per dataset.

```bash
uv run python -m expts.direct_answer_circuit_discovery.klmax_vs_analysis_point \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/gpqa_filtered.json \
    --prompt_index 8 --analysis_steps 35,50,65,80 \
    --output results/prefix_selection/gpqa8b/p08.json      # once per question

uv run python -m expts.direct_answer_circuit_discovery.select_frozen_prompts \
    --scan_dir results/prefix_selection/gpqa8b --output results/prefix_selection/gpqa8b.json
```

We use these cuts for GPQA with Qwen3-8B, and `20,35,50,65,80,100,120` for every other model and dataset.

**Sparsities.** 0.01, 0.05, 0.2 to 0.9 in steps of 0.1, 0.95 and 0.99.

**Held-out suffixes.** The paper evaluates the answer tasks on 64 held-out suffixes. The quick start covers 32. This adds the other 32, in the field `clean_rollout_kl_C`:

```bash
uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
    --manifest configs/jobs/gpqa8b_p08_s80_suffixes.jsonl --n_rollouts 64 --output_suffix _64
uv run python -m expts.direct_answer_circuit_discovery.run_onpolicy_kl_batch \
    --manifest configs/jobs/gpqa8b_p08_s80_eval_heldout2.jsonl
```

**Area under the sparsity curve.** For the main table, integrate each metric over sparsity with the trapezoidal rule, divide by the width of the sparsity range, and average over questions. Integrate KL values on a log10 scale with a floor of 1e-6.

**Other datasets and models.**

- Dataset names are `GPQA`, `AQuA`, `AQuA_train`, `MATH_open` and `MMLU_<subject>`.
- AQuA has five options. Add `" E"` to `answer_letters` in the training config, set `"answer_letters": " A, B, C, D, E"` in the suffix job, and pass `--answer_letters " A, B, C, D, E"` when you choose the cut.
- For Qwen3-32B, add `--tensor_parallel_size 2` when you sample traces and set `device: auto` in the training config. `configs/answer_preservation/gpqa32b_p00_s80_tsp40_stored_suffix.yaml` is an example that trains on the stored suffix only.
- To use a new model, add it to `MODEL_METADATA` in `utils/utils.py`.

### Other methods

`configs/methods/` has one config for each method that the paper compares or adds. Run them with `expts.direct_answer_circuit_discovery.run --config <file>`, except `matryoshka_shortening.yaml`, which uses `expts.cot_termination_circuit_discovery.run`.

| Config | Method |
|---|---|
| `matryoshka.yaml` | [Matryoshka attribution](https://github.com/aryamanarora/matryoshka-attribution): one run ranks all connections and serves every sparsity |
| `matryoshka_correct_answer.yaml`, `matryoshka_shortening.yaml`, `matryoshka_math.yaml` | Matryoshka attribution on the other tasks |
| `matryoshka_qwen2.5_7b.yaml` | Matryoshka attribution on Qwen2.5-7B-Instruct, a non-reasoning model. Sample its suffixes with `configs/jobs/qwen2.5_7b_aqua_p00_s30_suffixes.jsonl` first. |
| `straight_through_topk.yaml`, `deterministic_continuous.yaml`, `dcm_pid.yaml`, `hinge_penalty.yaml` | alternative training methods |
| `attribution_patching.yaml` | attribution patching |
| `heads_correct_answer.yaml`, `heads_answer_preservation.yaml` | a separate mask for every attention head |
| `sentences_prefix.yaml`, `sentences_prefix_and_suffix.yaml` | masks that remove whole sentences |

To evaluate a mask over connections, set its path as `mask_path` in a copy of the task's evaluation job. Matryoshka masks work at any `target_sparsity`. For masks over heads, use `expts.direct_answer_circuit_discovery.eval_log_alpha`. This repository has no evaluation script for the sentence masks.

### Sentence types and dependencies

This asks Gemini 2.5 Flash to label the type of each sentence in the prefix and to list the earlier sentences that it depends on:

```bash
uv run python -m expts.classify_sentences \
    --mask results/answer_preservation/masks/gpqa8b_p08_s80_tsp40.json
```

## Code layout

| Path | Contents |
|---|---|
| `configs/` | training configs, and job files for sampling and evaluation (`configs/jobs/`) |
| `expts/forking_paths/`, `expts/analyse_collected_data.py` | trace sampling and filtering |
| `expts/direct_answer_circuit_discovery/` | answer preservation and correct answer: training, baselines, evaluation |
| `expts/cot_termination_circuit_discovery/` | shortening: data, training, evaluation |
| `utils/circuit_discovery/edits/` | training methods |
| `utils/objectives.py`, `utils/masks.py` | objectives, and the mask file format |

## License

[CC BY 4.0](LICENSE), except for the code in `utils/circuit_discovery/edits/nodewise_matryoshka_attribution.py` that is ported from [matryoshka-attribution](https://github.com/aryamanarora/matryoshka-attribution), which belongs to its authors.
