# Guiding Attention Circuit Discovery with Reasoning Outcomes

Code for learning sparse masks over sentence-to-sentence attention in a reasoning model's chain of thought. A mask removes attention from sentence `i` to an earlier sentence `j` in every layer and head. It is trained so that the masked model still satisfies an objective defined on the reasoning outcome.

There are three tasks:

| Task | Objective | Training entry point |
|---|---|---|
| Answer preservation | KL between the clean and masked answer distributions | `expts.direct_answer_circuit_discovery.run` |
| Correct-answer probability | margin of the correct answer over the best wrong answer | `expts.direct_answer_circuit_discovery.run` |
| Shortening | expected remaining reasoning length | `expts.cot_termination_circuit_discovery.run` |

There are two baselines:

- A local-connection baseline adapted from [Thought Anchors](https://arxiv.org/abs/2506.19143). It scores each pair by next-token KL when the attention is removed.
- Random masks with the same number of kept connections.

## Setup

```bash
uv sync            # Python 3.12, dependencies from pyproject.toml / uv.lock
```

- You do not need Docker. Any x86_64 Linux machine with an NVIDIA driver works, such as a RunPod GPU pod with Ubuntu 20.04 or later. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), then run `uv sync`. It downloads Python, CUDA 12.8 libraries and all packages as prebuilt wheels, so use a disk with enough space for these and the model weights.
- Run every command from the repository root. Config and data paths are relative to it.
- You need a CUDA GPU. We use one 80 GB GPU for `Qwen/Qwen3-8B` and two for `Qwen/Qwen3-32B` (`device: auto` shards the model over the visible GPUs).
- GPQA is a gated dataset. Accept its terms on the Hugging Face Hub and run `uv run hf auth login`.
- Optional keys go in a `.env` file in the repository root:
  - `OPENROUTER_API_KEY` for the LLM judges (MATH answer matching and sentence labels).
  - `WANDB_API_KEY` to log training to Weights & Biases. Without it, runs log to disk only.

## Configs

Training scripts take `--config <file.yaml>`.

- A config can inherit from another one with `base_config: <path>`. Its own keys override the inherited keys.
- Command-line flags override config values.
- Each run writes its mask to `<output_dir>/<file_name>.json`, so give every run its own `file_name`.

| Config | What it runs |
|---|---|
| `configs/base_answer.yaml` | shared settings for the two answer tasks |
| `configs/thought_anchors/gpqa8b_p08_s80.yaml`, `configs/thought_anchors/math8b_p04_s50.yaml` | local-connection baseline |
| `configs/answer_kl/gpqa8b_p08_s80_tsp40.yaml` | answer preservation, Qwen3-8B, stored suffix |
| `configs/answer_kl/gpqa32b_p00_s80_tsp40.yaml` | answer preservation, Qwen3-32B, stored suffix |
| `configs/answer_kl_bank/gpqa8b_p08_s80_tsp40.yaml` | answer preservation on 32 sampled suffixes, initialised from the baseline (paper recipe) |
| `configs/correct_answer/gpqa8b_p08_s80_tsp40.yaml` | correct-answer probability |
| `configs/shortening/aqua_p004_s198_tsp40.yaml` | shortening |
| `configs/matryoshka/gpqa8b_p08_s80.yaml` | answer preservation with Matryoshka attribution: one ranking for every sparsity |

Each config covers one prompt and, except for the baseline and Matryoshka configs, one sparsity. The paper trains one mask per prompt at each target sparsity in 0.01, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 and 0.99 (0.2 to 0.9 for Qwen3-8B answer preservation). To run another prompt or sparsity, override the config:

```bash
for s in 0.2 0.4 0.6 0.8; do
    uv run python -m expts.direct_answer_circuit_discovery.run \
        --config configs/correct_answer/gpqa8b_p08_s80_tsp40.yaml \
        --target_sparsity $s --file_name gpqa8b_p08_s80_s$s
done
```

### Main config keys

| Key | Meaning |
|---|---|
| `model_name`, `data_path`, `prompt_index` | model and question |
| `analysis_sentence_step` | number of sentences in the prefix, counted from the start of the prompt |
| `sentences_after_prefix` | length of the stored suffix used for training and fixed-suffix evaluation |
| `answer_letters` | answer tokens; `[" A", " B", " C", " D"]` by default, add `" E"` for AQuA |
| `masking_algorithm` | training method (see the tables below) |
| `objective` | `answer_probe_kl`, `answer_probe_reward_gap` or `boundary_expected_length_eligible`; for MATH, `candidate_rollout_kl` or `candidate_reward_gap` |
| `target_sparsity` | fraction of eligible connections removed |
| `sparsity_loss_mode`, `l0_lambda` | sparsity penalty; `target_size_l2` with λ = 1000 is the quadratic penalty of the paper |
| `num_hc_samples_per_step` | masks sampled per step (4 for answer preservation, 1 otherwise) |
| `rollout_bank_path`, `rollout_bank_set`, `continuations_per_step` | train on sampled suffixes instead of the stored one |
| `log_alpha_init_mask_path`, `log_alpha_init_mask_alpha` | start from another mask, such as the local-connection baseline |
| `sentence_gap` | 1 never masks a sentence's attention to itself |
| `freeze_prompt_sentences` | always keep attention to and from the sentences of the question |

## 1. Data and prefix selection

Traces are sampled with vLLM, 16 per question. The answer tasks keep questions whose accuracy over the 16 samples is between 25% and 75%.

```bash
# Sample traces (add --tensor_parallel_size 2 for Qwen3-32B)
uv run python -m expts.forking_paths.data_collection_new \
    --model_name Qwen/Qwen3-8B --dataset_names GPQA --num_examples 198 --shuffle \
    --num_paths 16 --max_new_tokens 50000 --temperature 0.6 --batch_size 8 \
    --return_logprobs --return_alternate_texts --seed 42 --enable_prefix_caching

# Keep questions with 25-75% accuracy
uv run python -m expts.analyse_collected_data \
    --data data/collection/qwen3_8b/gpqa.json \
    --output-dir results/data_analysis/gpqa_8b \
    --filtered-output data/collection/qwen3_8b/gpqa_filtered.json
```

The other datasets are `AQuA`, `AQuA_train`, `MATH_open` and `MMLU_<subject>` (names in `utils/data_utils.py`). The answer tasks read the filtered files. The shortening task reads the unfiltered ones.

The prompt indices in the example configs refer to our samples. New samples can select different questions, so check that a prompt has enough sentences and pick your own index and prefix length if needed.

**Prefix selection for the answer tasks.** The prefix must end where reasoning connections matter. The scan removes every eligible connection at several candidate cuts and measures the answer KL. The selection keeps the cut after sentence 50 if this KL is at least 0.1 there, and otherwise the cut with the largest KL. It drops prompts that stay below 0.1 at every cut.

```bash
# Once per prompt
uv run python -m expts.direct_answer_circuit_discovery.klmax_vs_analysis_point \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/gpqa_filtered.json \
    --prompt_index 8 --analysis_steps 35,50,65,80 --ks 5 \
    --output results/prefix_selection/gpqa8b/p08.json

# Once per dataset
uv run python -m expts.direct_answer_circuit_discovery.select_frozen_prompts \
    --scan_dir results/prefix_selection/gpqa8b --output results/prefix_selection/gpqa8b.json
```

The other datasets use `--analysis_steps 20,35,50,65,80,100,120`. For AQuA, add `--answer_letters " A, B, C, D, E"`. MATH has its own scan (section 6), and shortening picks its prefixes in section 5.

## 2. Answer preservation

**Local-connection baseline.** It gives one score matrix per prompt, which the evaluation thresholds at any sparsity. This config has no `base_config` and takes no command-line overrides.

```bash
uv run python -m expts.direct_answer_circuit_discovery.thought_anchors_compat \
    --config configs/thought_anchors/gpqa8b_p08_s80.yaml
```

**Sampled suffixes.** Sample suffixes from the unmasked model (at most 200 tokens, temperature 0.7). Training uses set B. Set A is held out.

```python
# build_bank.py
from argparse import Namespace
from expts.direct_answer_circuit_discovery.eval_onpolicy_kl import build_clean_rollouts

build_clean_rollouts(Namespace(
    model_name="Qwen/Qwen3-8B", data_path="data/collection/qwen3_8b/gpqa_filtered.json",
    prompt_index=8, analysis_sentence_step=80, sentence_gap=1, mask_mode="prefix",
    answer_letters=None, probe_suffix=None,          # AQuA: answer_letters=" A, B, C, D, E"
    n_rollouts=32, max_new_tokens=200, temperature=0.7, gen_batch=16, seed=42, alpha=0.5,
    output="results/banks/gpqa8b_p08_s80.json"), ctx={})
```

Run it with `PYTHONPATH=. uv run python build_bank.py`.

**Learned mask.** This is the paper recipe. It needs the baseline scores and the bank from the two steps above.

```bash
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/answer_kl_bank/gpqa8b_p08_s80_tsp40.yaml
```

To train on the stored suffix only, use `configs/answer_kl/gpqa8b_p08_s80_tsp40.yaml`. It needs neither the baseline nor the bank.

## 3. Correct-answer probability

This task uses the same prompts, trains on the stored suffix of five sentences, and samples one mask per step.

```bash
uv run python -m expts.direct_answer_circuit_discovery.run \
    --config configs/correct_answer/gpqa8b_p08_s80_tsp40.yaml
```

## 4. Evaluating the answer tasks

The evaluation scripts read a saved mask, keep its top-`k` connections at the requested sparsity, and compare the masked model with the unmasked one. `sentence_gap` and `sentences_after_prefix` default to 0 here, so always pass the values used in training.

**Stored suffix.** Reports the answer KL and the answer probabilities:

```bash
uv run python -m expts.direct_answer_circuit_discovery.eval_log_alpha \
    --mask_path results/answer_kl_bank/masks/gpqa8b_p08_s80_tsp40.json \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/gpqa_filtered.json \
    --prompt_index 8 --analysis_sentence_step 80 --sentences_after_prefix 5 \
    --sentence_gap 1 --mask_mode prefix --top_k_sparsities 0.4 \
    --output results/answer_kl_bank/eval/gpqa8b_p08_s80_tsp40.eval.json
```

For the local-connection baseline, pass its score file as `--mask_path`, add `--force_freeze_prompt`, and list every sparsity in `--top_k_sparsities`.

**Random masks** on the stored suffix:

```bash
uv run python -m expts.direct_answer_circuit_discovery.eval_random_masks \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/gpqa_filtered.json \
    --prompt_index 8 --analysis_sentence_step 80 --sentences_after_prefix 5 --sentence_gap 1 \
    --mask_mode prefix --sparsities 0.2,0.4,0.6,0.8 --n_samples 3 --seed 42 --force_freeze_prompt \
    --output results/random/gpqa8b_p08_s80.random_eval.json
```

To evaluate random masks on held-out and generated suffixes, first save them as mask files. Then use them like a learned mask:

```bash
uv run python -m expts.direct_answer_circuit_discovery.build_random_masks \
    --template_mask results/answer_kl_bank/masks/gpqa8b_p08_s80_tsp40.json \
    --sparsities 0.2,0.4,0.6,0.8 --output_dir results/random/masks --file_name gpqa8b_p08_s80
```

**Held-out fixed suffixes and generated suffixes.** Both answer tasks use 64 held-out suffixes and 32 generated suffixes per prompt. These evaluations have no command line. Call the functions from Python:

```python
# eval_heldout.py
from argparse import Namespace
from expts.direct_answer_circuit_discovery.eval_onpolicy_kl import run_cell
from expts.direct_answer_circuit_discovery.eval_onpolicy_setB import run_setA, run_setC

ctx = {}   # keeps the model loaded between calls
common = dict(
    model_name="Qwen/Qwen3-8B", data_path="data/collection/qwen3_8b/gpqa_filtered.json",
    prompt_index=8, analysis_sentence_step=80, sentence_gap=1, mask_mode="prefix",
    mask_path="results/answer_kl_bank/masks/gpqa8b_p08_s80_tsp40.json", target_sparsity=0.4,
    force_freeze_prompt=False)                       # True for the local-connection baseline

# Answer KL on the 32 held-out suffixes of the bank
run_setA(Namespace(**common, clean_path="results/banks/gpqa8b_p08_s80.json",
                   output="results/answer_kl_bank/heldout/gpqa8b_p08_s80_tsp40_A.json"), ctx)

# 32 suffixes generated by the masked model, compared with the unmasked ones
run_cell(Namespace(**common, clean_path="results/banks/gpqa8b_p08_s80.json",
                   sentences_after_prefix=5, answer_letters=None, n_rollouts=32, max_new_tokens=200,
                   temperature=0.7, gen_batch=16, seed=42, alpha=0.5,
                   output="results/answer_kl_bank/generated/gpqa8b_p08_s80_tsp40.json"), ctx)
```

The bank holds 32 of the 64 held-out suffixes. For the other 32, build a second bank with `n_rollouts=128` and pass it to `run_setC`, which reads suffixes 32 to 63 of its set A. Both functions store the masked answer probabilities of every suffix, so they also serve the correct-answer task, which reports the median probability of the correct answer over suffixes.

`expts.direct_answer_circuit_discovery.eval_masked_rollouts` is a command-line alternative for generated suffixes. It takes one mask and one sparsity and writes the sampled text and answer probabilities.

**Area under the sparsity curve.** The main table summarizes each prompt with one number per metric. Integrate the metric over sparsity with the trapezoidal rule and divide by the width of the sparsity grid. For KL, floor the values at 1e-6, integrate log10 KL, and report 10 to the power of the area. The table gives the mean over prompts with a bootstrap interval over prompts.

## 5. Shortening

**1. Choose prompts and sample continuations.** This keeps questions with accuracy between 0.5 and 0.75 and places the end of the prefix about 2,200 tokens before `</think>`.

```bash
uv run python -m expts.cot_termination_circuit_discovery.scan_early_analysis_points \
    --data_paths data/collection/qwen3_8b/gpqa.json data/collection/qwen3_8b/aqua.json \
                 data/collection/qwen3_8b/aqua_train.json \
    --offset_tokens 2200 --fallback_offset_tokens 3000 --n_samples 16 --horizon 4096 \
    --max_prefix_tokens 15000 --per_dataset 5 --candidates_per_dataset 10 \
    --output_dir results/termination/banks_root
```

**2. Find the points where each continuation could stop.** Run this once per bank.

```bash
uv run python -m expts.cot_termination_circuit_discovery.build_boundary_data \
    --bank_path results/termination/banks_root/banks/aqua_p004_s198.json \
    --output results/termination/boundary_data/aqua_p004_s198.json
```

**3. Train.** The config points to the files from steps 1 and 2. It saves checkpoints, so an interrupted run resumes.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run python -m expts.cot_termination_circuit_discovery.run \
    --config configs/shortening/aqua_p004_s198_tsp40.yaml
```

**4. Evaluate.** This samples 16 continuations of at most 4,096 tokens with the learned mask and with two random masks. It reports reasoning length and answers. Drop `--skip_clean` once per prompt to also sample unmasked continuations.

```bash
uv run python -m expts.cot_termination_circuit_discovery.eval_termination_rollouts \
    --mask_path results/termination/masks/aqua_p004_s198_tsp40.json \
    --bank_path results/termination/banks_root/banks/aqua_p004_s198.json \
    --n_rollouts 16 --horizon 4096 --batch_size 16 --n_random_masks 2 --sentence_gap 1 \
    --probe_at_horizon --store_token_ids --skip_clean --skip_snis_check \
    --output results/termination/eval/aqua_p004_s198_tsp40.json
```

**5. Local-connection baseline.** This scores, thresholds and evaluates in one run. Pass `--scores_path <saved score file>` to reuse the scores.

```bash
uv run python -m expts.cot_termination_circuit_discovery.eval_thought_anchors_termination \
    --bank_path results/termination/banks_root/banks/aqua_p004_s198.json \
    --target_sparsities 0.2 0.4 0.6 0.8 --n_rollouts 16 --horizon 4096 --batch_size 16 \
    --sentence_gap 1 --probe_at_horizon --store_token_ids \
    --output_dir results/termination/eval_ta
```

## 6. Open-ended answers (MATH)

MATH has no answer letters, so the answer distribution is defined over a bank of candidate answers.

**1. Build answer banks and select the prefix.** The scan builds one answer bank per candidate cut and needs `OPENROUTER_API_KEY`. Skip prompts whose row in the scan file has `no_wrong_candidates: true`.

```bash
uv run python -m expts.direct_answer_circuit_discovery.scan_klmax_banks \
    --data_path data/collection/qwen3_8b/math_open_filtered.json --prompt_index 4 \
    --bank_root results/math/answer_banks --output_dir results/math/prefix_selection

uv run python -m expts.direct_answer_circuit_discovery.select_frozen_prompts \
    --scan_dir results/math/prefix_selection --output results/math/selection.json
```

**2. Sample suffixes and score the local connections.** The commands below assume that prompt 4 is cut after sentence 50. The suffix bank has three sets of 32: B for training, A and C held out.

```bash
uv run python -m expts.direct_answer_circuit_discovery.build_candidate_rollout_bank \
    --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --prompt_index 4 --analysis_sentence_step 50 \
    --answer_bank_path results/math/answer_banks/s50/p04.json \
    --output results/math/rollout_banks/p04_s50.json

uv run python -m expts.direct_answer_circuit_discovery.thought_anchors_compat \
    --config configs/thought_anchors/math8b_p04_s50.yaml
```

**3. Train.** The evaluation finds masks by file name, so keep the prefixes `fqbta_math8b_` and `frg_math8b_`.

```bash
# Answer preservation
uv run python -m expts.direct_answer_circuit_discovery.run --config configs/base_answer.yaml \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --prompt_index 4 --analysis_sentence_step 50 --target_sparsity 0.4 \
    --masking_algorithm nodewise_subnetwork_probing_candidate_rollouts --objective candidate_rollout_kl \
    --num_hc_samples_per_step 4 --continuations_per_step 4 --algorithm_kwargs '{"rows_per_forward": 8}' \
    --rollout_bank_path results/math/rollout_banks/p04_s50.json \
    --log_alpha_init_mask_path results/thought_anchors/math8b_p04_s50_thought_anchors.json \
    --log_alpha_init_mask_alpha 0 \
    --output_dir results/math/answer_kl --file_name fqbta_math8b_p04_s50_tsp40

# Correct-answer probability
uv run python -m expts.direct_answer_circuit_discovery.run --config configs/base_answer.yaml \
    --model_name Qwen/Qwen3-8B --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --prompt_index 4 --analysis_sentence_step 50 --target_sparsity 0.4 \
    --masking_algorithm nodewise_subnetwork_probing_sdpa --objective candidate_reward_gap \
    --num_hc_samples_per_step 1 --answer_bank_path results/math/answer_banks/s50/p04.json \
    --output_dir results/math/correct_answer --file_name frg_math8b_p04_s50_tsp40
```

**4. Evaluate.** Add the three file paths to the prompt's entry in `results/math/selection.json`:

```json
[{"prompt": "p4", "step": 50,
  "answer_bank": "results/math/answer_banks/s50/p04.json",
  "rollout_bank": "results/math/rollout_banks/p04_s50.json",
  "ta_mask": "results/thought_anchors/math8b_p04_s50_thought_anchors.json"}]
```

One call then evaluates every mask of one prompt and one arm on the stored suffix, the 64 held-out suffixes and 32 generated suffixes:

```bash
# Answer preservation (kl) and correct answer (rg)
uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm kl \
    --selection results/math/selection.json --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --mask_dir results/math/answer_kl --out_dir results/math/eval/answer_kl
uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm rg \
    --selection results/math/selection.json --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --mask_dir results/math/correct_answer --out_dir results/math/eval/correct_answer

# Local-connection baseline (ta) and random masks (random)
uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm ta \
    --selection results/math/selection.json --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --out_dir results/math/eval/local_connection
uv run python -m expts.direct_answer_circuit_discovery.eval_math_masks --prompt 4 --arm random \
    --selection results/math/selection.json --data_path data/collection/qwen3_8b/math_open_filtered.json \
    --out_dir results/math/eval/random
```

## 7. Matryoshka attribution

[Matryoshka attribution](https://github.com/aryamanarora/matryoshka-attribution) (Arora et al., 2026) learns one ranking of the connections. Every step keeps a random number of connections, so a single run serves every sparsity. The example config trains for 5,000 steps at temperature 0.5. For the settings of the paper, run:

```bash
uv run python -m expts.direct_answer_circuit_discovery.run --config configs/matryoshka/gpqa8b_p08_s80.yaml \
    --num_training_steps 2000 \
    --algorithm_kwargs '{"mattr_temperature": 0.25, "mattr_k_schedule": "uniform", "bank_eval_every": 500}'
```

It needs the bank from section 2. Evaluate it like the local-connection baseline, with every sparsity in one call. In the paper it trains the Qwen3-32B answer-preservation masks and all Qwen2.5-7B-Instruct masks.

For the other tasks, write a config with these keys, and keep the step count and `algorithm_kwargs` above:

| Task | `base_config` | Keys to set |
|---|---|---|
| Correct answer | `configs/matryoshka/…` | `objective: answer_probe_reward_gap`, `rollout_bank_path: null`, `continuations_per_step: null` |
| MATH answer preservation | `configs/matryoshka/…` | `masking_algorithm: nodewise_matryoshka_attribution_candidate_rollouts`, `objective: candidate_rollout_kl`, and the MATH `data_path` and `rollout_bank_path` |
| Shortening | `configs/shortening/…` | `masking_algorithm: nodewise_matryoshka_attribution_boundary_hazard`, `sparsity_loss_mode: l0_mean`, `l0_lambda: 0`, `optimizer: adam`, `learning_rate: 0.05`, `log_alpha_init: 0`, `target_sparsity: null` |

Qwen2.5-7B-Instruct has no `</think>` token. Its runs use the first row of this table and the example config with a chat turn as the answer prompt and letters without a leading space:

```yaml
model_name: Qwen/Qwen2.5-7B-Instruct
probe_suffix: "<|im_end|>\n<|im_start|>user\nWhat is your final answer? Reply with the letter only.<|im_end|>\n<|im_start|>assistant\n"
answer_letters: ["A", "B", "C", "D"]
```

## 8. Other methods and mask types in the appendix

All of these run through `expts.direct_answer_circuit_discovery.run`. Put the keys in a new config that inherits from the one in the second column.

| Experiment | `base_config` | Keys to set |
|---|---|---|
| Straight-through top-k | `configs/answer_kl_bank/…` | `masking_algorithm: nodewise_straight_through_topk`, `l0_lambda: 0`, `num_hc_samples_per_step: 1`; without baseline initialisation also `log_alpha_init: 0`, `log_alpha_init_mask_path: null` |
| Deterministic continuous mask | `configs/answer_kl_bank/…` | `masking_algorithm: nodewise_deterministic_continuous`, `num_hc_samples_per_step: 1`, `l0_warmup_frac: 0`, `l0_ramp_frac: 0.5`, `log_alpha_init_mask_path: null` |
| DCM + PID | `configs/answer_kl/…` | `masking_algorithm: nodewise_dcm_pid_sdpa`, `freeze_prompt_sentences: false`, `num_hc_samples_per_step: 1`, `learning_rate: 0.3`, `dcm_lr_init: 0.05`, `dcm_lr_warmup_frac: 0.3`, `dcm_polarization: 0.1`, `pid_snapshot_hold_steps: 50`, `pid_max_target_sparsity: 0.95`, `snapshot_sparsities: [0.1, 0.25, 0.5, 0.75, 0.9]` |
| Attribution patching | `configs/correct_answer/…` | `masking_algorithm: nodewise_attribution_sdpa`, `pair_aggregation: sum`, `num_ig_steps: 10` |
| Hinge penalty | any | `sparsity_loss_mode: target_size_relu`, `l0_lambda: 100` |
| Head-level masks | `configs/correct_answer/…` | `mask_granularity: head`, `sparsity_loss_mode: target_size_relu`, `l0_lambda: 100`, `num_hc_samples_per_step: 8`; for answer preservation also `objective: answer_probe_kl`, `freeze_prompt_sentences: false` |
| Sentence-level masks | `configs/matryoshka/…` with the settings of section 7 | `masking_algorithm: nodewise_matryoshka_attribution_sentence`; `algorithm_kwargs: {mask_suffix_rows: true}` for the prefix-and-suffix mask, `false` for the prefix-only mask |

For example, straight-through top-k:

```yaml
# configs/straight_through.yaml
base_config: configs/answer_kl_bank/gpqa8b_p08_s80_tsp40.yaml
masking_algorithm: nodewise_straight_through_topk
l0_lambda: 0
num_hc_samples_per_step: 1
output_dir: results/straight_through/masks
```

**Sentence types and dependencies.** This labels each sentence of a saved mask file with Gemini 2.5 Flash and lists the earlier sentences it depends on. It needs `OPENROUTER_API_KEY`.

```bash
uv run python -m expts.classify_sentences --mask results/answer_kl_bank/masks/gpqa8b_p08_s80_tsp40.json
```

## Code layout

| Path | Contents |
|---|---|
| `configs/` | example configs |
| `expts/forking_paths/`, `expts/analyse_collected_data.py` | trace sampling and accuracy filter |
| `expts/direct_answer_circuit_discovery/` | the two answer tasks: prefix selection, training, local-connection baseline, evaluation |
| `expts/cot_termination_circuit_discovery/` | the shortening task: data, training, evaluation |
| `expts/classify_sentences.py` | sentence types and dependencies from an LLM judge |
| `utils/circuit_discovery/edits/` | training methods, registered by name in its `__init__.py` |
| `utils/objectives.py` | losses |
| `utils/masks.py` | mask file format and the set of eligible connections |

The package also contains objectives and training methods that the paper does not use, because the shared modules import them.

## License

[CC BY 4.0](LICENSE). `utils/circuit_discovery/edits/nodewise_matryoshka_attribution.py` ports the optimizer of [matryoshka-attribution](https://github.com/aryamanarora/matryoshka-attribution) (Arora et al., 2026). Rights to that method's original code stay with its authors.
