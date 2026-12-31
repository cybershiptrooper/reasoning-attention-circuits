"""Matryoshka attribution for two more training setups.

``nodewise_matryoshka_attribution`` (``nodewise_matryoshka_attribution.py``)
covers the local probe objectives (``answer_probe_kl`` on a rollout bank,
``answer_probe_reward_gap`` on the stored suffix). The two classes here apply
the same optimiser, unchanged (one score per eligible sentence pair, sigmoid
top-k mask at a freshly sampled ``k`` every step, Adam on the task loss, no
sparsity penalty), to the two setups whose step is not a plain local step:

1. ``nodewise_matryoshka_attribution_candidate_rollouts``: the
   answer-distribution task with open-ended answers (MATH), objective
   ``candidate_rollout_kl``. The step is that of
   ``NodewiseSubnetworkProbingCandidateRollouts`` (every candidate answer path
   teacher-forced after each rollout); only the mask of the step changes.

2. ``nodewise_matryoshka_attribution_boundary_hazard``: the shortening task,
   objective ``boundary_expected_length_eligible`` (or any other objective of
   ``utils.objectives.HAZARD_OBJECTIVES``). The step is that of
   ``NodewiseSubnetworkProbingBoundaryHazardBatched`` (one prefix forward,
   every continuation of the bank teacher-forced against it). One mask size
   is drawn per step.

Both write the same side files as the base Matryoshka trainer: every
``bank_eval_every`` steps the binary top-k mask at each sparsity of
``mattr_eval_sparsities`` is scored on the whole training bank
(``<log_dir>/bank_topk_eval.jsonl``), and the scores at
``mattr_snapshot_steps`` are stored. The boundary-hazard trainer writes each
snapshot to ``<log_dir>/score_snapshot_step<N>.npy`` when it is taken, so a
run resumed from a checkpoint keeps the earlier ones.

No existing trainer is modified.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np
import torch

from expts.direct_answer_circuit_discovery.candidate_rollouts import cluster_probs, kl
from utils.circuit_discovery.edits.nodewise_deterministic_mask_trainers import (
    n_keep_at_target,
    topk_keep_mask,
)
from utils.circuit_discovery.edits.nodewise_matryoshka_attribution import (
    DEFAULT_EVAL_SPARSITIES,
    NodewiseMatryoshkaAttribution,
    rank_linear_init,
    sample_k,
    scatter_pool_mask,
    sigmoid_topk,
)
from utils.circuit_discovery.edits.nodewise_subnetwork_probing_boundary_hazard_batched import (
    NodewiseSubnetworkProbingBoundaryHazardBatched,
)
from utils.circuit_discovery.edits.nodewise_subnetwork_probing_candidate_rollouts import (
    NodewiseSubnetworkProbingCandidateRollouts,
)
from utils.circuit_discovery.edits.nodewise_subnetwork_probing_sdpa import (
    NodewiseSubnetworkProbingSDPA,
    _HC_BETA,
)


# ---------------------------------------------------------------------------
# 1. Open-ended answers (MATH): candidate rollout bank
# ---------------------------------------------------------------------------

class NodewiseMatryoshkaAttributionCandidateRollouts(
    NodewiseMatryoshkaAttribution, NodewiseSubnetworkProbingCandidateRollouts,
):
    """Method resolution: the mask of a step, the optimiser and the periodic
    evaluation come from the Matryoshka trainer; the step and the bank
    plumbing from the candidate-rollouts trainer."""

    ALGORITHM_NAME = "nodewise_matryoshka_attribution_candidate_rollouts"

    def _bank_losses(self, hard, continuations, clean_logits_list, position_mask_overrides):
        """KL(q_clean || q_mask) over the answer clusters for every rollout of
        the bank under one binary mask. ``clean_logits_list`` holds the
        rollout indices (see the candidate-rollouts trainer)."""
        device = hard.device
        masks = {l: hard.unsqueeze(0) for l in self.layers}
        suffix = torch.tensor([self._suffix], dtype=torch.long, device=device)
        rows = [(0, j) for j in range(len(self._paths))]
        losses = []
        for ridx in clean_logits_list:
            roll = torch.tensor([self._rollout_tokens[ridx]], dtype=torch.long, device=device)
            context = torch.cat([self._bank_input_ids, roll, suffix], dim=-1)
            lp = self._rows_logprobs(context, rows, masks)
            q = cluster_probs(lp, self._cluster_ids, self._num_clusters)
            losses.append(float(kl(self._clean_q[ridx].to(device), q).item()))
        return losses

    def discover(self, *args, **kwargs):
        node_mask = super().discover(*args, **kwargs)
        node_mask.algorithm = self.ALGORITHM_NAME
        return node_mask


# ---------------------------------------------------------------------------
# 2. Shortening: boundary-hazard objectives
# ---------------------------------------------------------------------------

class NodewiseMatryoshkaAttributionBoundaryHazard(NodewiseSubnetworkProbingBoundaryHazardBatched):
    """Sigmoid top-k mask at a freshly sampled ``k`` every step; Adam on the
    boundary-hazard loss; the result is one ordering of the eligible pairs."""

    ALGORITHM_NAME = "nodewise_matryoshka_attribution_boundary_hazard"

    def __init__(
        self,
        mattr_temperature: float = 0.5,
        mattr_k_schedule: str = "uniform",
        mattr_bisection_iters: int = 50,
        mattr_adam_eps: float = 1e-8,
        mattr_eval_sparsities: Optional[List[float]] = None,
        mattr_snapshot_steps: Optional[List[int]] = None,
        mattr_init_mask_path: Optional[str] = None,
        mattr_init_scale: float = 2.0,
        bank_eval_every: int = 500,
        **kwargs,
    ):
        kwargs["num_hc_samples_per_step"] = 1
        kwargs["optimizer"] = "adam"
        kwargs["l0_lambda"] = 0.0
        kwargs["log_alpha_init"] = 0.0
        kwargs["save_log_alpha"] = True
        # the base termination config sets a sparsity penalty mode; none applies here
        kwargs.pop("sparsity_loss_mode", None)
        kwargs.pop("target_sparsity", None)
        super().__init__(**kwargs)
        name = self.ALGORITHM_NAME
        if self.mask_granularity != "pair":
            raise NotImplementedError(f"{name} supports pair granularity only")
        if self.hc_beta_anneal or self.dropout_p > 0.0:
            raise ValueError(f"{name}: hc_beta_anneal and dropout_p do not apply")
        if self.log_alpha_init_mask_path:
            raise ValueError(f"{name}: use algorithm_kwargs.mattr_init_mask_path, not log_alpha_init_mask_path")
        if mattr_temperature <= 0.0:
            raise ValueError(f"mattr_temperature must be > 0, got {mattr_temperature}")
        if mattr_k_schedule not in ("uniform", "log"):
            raise ValueError(f"mattr_k_schedule must be 'uniform' or 'log', got {mattr_k_schedule!r}")
        self.mattr_temperature = float(mattr_temperature)
        self.mattr_k_schedule = mattr_k_schedule
        self.mattr_bisection_iters = int(mattr_bisection_iters)
        self.mattr_adam_eps = float(mattr_adam_eps)
        self.mattr_eval_sparsities = [float(s) for s in (mattr_eval_sparsities or DEFAULT_EVAL_SPARSITIES)]
        self.mattr_snapshot_steps = sorted({int(s) for s in (mattr_snapshot_steps or [])})
        self.mattr_init_mask_path = mattr_init_mask_path
        self.mattr_init_scale = float(mattr_init_scale)
        self.bank_eval_every = int(bank_eval_every)
        self._step = 0
        self._combined_filter = None
        self._pool_index = None
        self._theta_ref = None
        self._installed = None
        self._last_k = None
        self._last_eval_step = None

    # -- hooks into the base training loop ------------------------------------

    def _current_beta(self, step: int) -> float:
        self._step = int(step)
        return _HC_BETA

    def _build_optimizer(self, params):
        return torch.optim.Adam(params, lr=self.learning_rate, eps=self.mattr_adam_eps)

    def _init_log_alpha(self, granularity, num_heads, num_sents, device, combined_filter=None):
        assert combined_filter is not None, f"{self.ALGORITHM_NAME} needs the eligibility filter"
        self._combined_filter = combined_filter
        learnable = (~combined_filter.bool()).to(device)
        self._pool_index = learnable.flatten().nonzero(as_tuple=True)[0]
        base = torch.zeros(num_sents, num_sents, dtype=torch.float32, device=device)
        if self.mattr_init_mask_path:
            with open(self.mattr_init_mask_path) as f:
                src = torch.tensor(json.load(f)["scores"], dtype=torch.float32, device=device)
            if src.shape != (num_sents, num_sents):
                raise ValueError(f"init mask {self.mattr_init_mask_path} has shape {tuple(src.shape)}, "
                                 f"expected {(num_sents, num_sents)}")
            init = rank_linear_init(src.flatten()[self._pool_index], self.mattr_init_scale)
            base = base.flatten().index_copy(0, self._pool_index, init).view(num_sents, num_sents)
        return base.unsqueeze(0).clone().requires_grad_(True)

    def _sample_masks(self, log_alpha, granularity, beta: float = _HC_BETA):
        self._theta_ref = log_alpha
        theta = log_alpha[0]
        idx = self._pool_index.to(theta.device)
        pool_scores = theta.flatten()[idx]
        k = sample_k(pool_scores.numel(), self.mattr_k_schedule)
        self._last_k = k
        k_t = torch.tensor([[k]], dtype=torch.float64, device=theta.device)
        pool_mask = sigmoid_topk(pool_scores.unsqueeze(0), k_t, T=self.mattr_temperature,
                                 n_iters=self.mattr_bisection_iters)
        mask = scatter_pool_mask(pool_mask, idx, theta.shape[-1])          # (1, S, S)
        return {l: mask for l in self.layers}

    def _install_masks(self, masks):
        self._installed = masks
        super()._install_masks(masks)

    def _current_sparsity(self, log_alpha, granularity, combined_filter=None, beta=_HC_BETA):
        if self._last_k is None or self._pool_index is None:
            return 0.0
        return 1.0 - float(self._last_k) / max(1, int(self._pool_index.numel()))

    def _expected_sparsity(self, log_alpha, granularity, combined_filter=None, beta=_HC_BETA):
        return self._current_sparsity(log_alpha, granularity, combined_filter, beta)

    def _write_jsonl(self, name: str, row: dict):
        if self.log_dir is None:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, name), "a") as f:
            f.write(json.dumps(row) + "\n")

    # -- the step: snapshot / periodic evaluation, then the base step ---------

    def _step_global(self, input_ids, continuations, prefix_len, device,
                     chain_logprobs_clean, answer_ids, num_answers, chain_lengths):
        step = self._step                      # ``step`` updates have been applied to the scores
        last = step + 1 == self.num_training_steps
        if self._last_eval_step != step:
            self._last_eval_step = step
            if step in self.mattr_snapshot_steps and self._theta_ref is not None and self.log_dir is not None:
                os.makedirs(self.log_dir, exist_ok=True)
                np.save(os.path.join(self.log_dir, f"score_snapshot_step{step}.npy"),
                        self._theta_ref[0].detach().float().cpu().numpy())
            if self.bank_eval_every > 0 and (step % self.bank_eval_every == 0 or last):
                self._bank_topk_eval(step, input_ids, continuations, prefix_len, device)
        return super()._step_global(input_ids, continuations, prefix_len, device,
                                    chain_logprobs_clean, answer_ids, num_answers, chain_lengths)

    def _hazard_loss_no_grad(self, hard, input_ids, continuations, prefix_len, device) -> float:
        """The training loss on the whole bank under one binary mask
        (the forward of the base step, without gradients)."""
        if not self._hazard_prepared:
            self._prepare_hazard_tensors(device, len(continuations))
        if not self._batched_prepared:
            self._prepare_batched(continuations, device)
        NodewiseSubnetworkProbingSDPA._install_masks(self, {l: hard.unsqueeze(0) for l in self.layers})
        lm_w = self.model.lm_head.weight
        log_h_list: List[Optional[torch.Tensor]] = [None] * len(continuations)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            kv_per_layer = self._forward_prefix_collect_kv(input_ids)
            for bucket in self._cand_buckets:
                c_max = max(self._cand_lengths[i] for i in bucket)
                ids = torch.zeros(len(bucket), c_max, dtype=torch.long, device=device)
                for row, i in enumerate(bucket):
                    ids[row, : self._cand_lengths[i]] = continuations[i][0]
                hidden = self._forward_candidates(ids, kv_per_layer, prefix_len)
                hdev = hidden.device
                lm_w_h = lm_w.to(hdev)
                event_ids = self._event_token_ids.to(hdev)
                for row, i in enumerate(bucket):
                    rows = hidden[row, self._bd_positions[i].to(hdev)]
                    log_probs = torch.log_softmax((rows @ lm_w_h.T).float(), dim=-1)
                    log_h_list[i] = torch.logsumexp(log_probs[:, event_ids], dim=-1).to(device)
                del hidden
            loss = self._hazard_fn(
                log_h=log_h_list, eligible=self._bd_eligible, clean_log_h=self._bd_clean_log_h,
                gaps=self._bd_gaps, horizon=self._horizon, positions=self._bd_positions,
            )
        return float(loss.item())

    def _bank_topk_eval(self, step, input_ids, continuations, prefix_len, device):
        scores = self._theta_ref[0].detach()
        learnable = (~self._combined_filter.bool()).to(scores.device)
        n_valid = int(learnable.sum().item())
        ones = torch.ones_like(scores, dtype=torch.float32)
        installed = self._installed
        try:
            unmasked = self._hazard_loss_no_grad(ones, input_ids, continuations, prefix_len, device)
            for s in self.mattr_eval_sparsities:
                n_keep = n_keep_at_target(n_valid, s)
                keep = topk_keep_mask(scores, learnable, n_keep)
                hard = torch.where(learnable, keep.float(), ones)
                loss = self._hazard_loss_no_grad(hard, input_ids, continuations, prefix_len, device)
                self._write_jsonl("bank_topk_eval.jsonl", {
                    "step": step, "sparsity": s, "n_keep": n_keep, "n_valid": n_valid,
                    "n_continuations": len(continuations), "loss": loss, "loss_unmasked": unmasked,
                })
                print(f"  [bank top-k eval] step {step} sparsity {s:g}: n_keep {n_keep}/{n_valid}, "
                      f"loss {loss:.5f} (unmasked {unmasked:.5f})")
        finally:
            if installed is not None:
                NodewiseSubnetworkProbingSDPA._install_masks(self, installed)

    def discover(self, *args, **kwargs):
        node_mask = super().discover(*args, **kwargs)
        node_mask.algorithm = self.ALGORITHM_NAME
        node_mask.metadata.update({
            "mattr_temperature": self.mattr_temperature,
            "mattr_k_schedule": self.mattr_k_schedule,
            "mattr_bisection_iters": self.mattr_bisection_iters,
            "mattr_adam_eps": self.mattr_adam_eps,
            "mattr_k_draws_per_step": 1,
            "mattr_eval_sparsities": self.mattr_eval_sparsities,
            "mattr_snapshot_steps": self.mattr_snapshot_steps,
            "mattr_init_mask_path": self.mattr_init_mask_path,
            "mattr_init_scale": self.mattr_init_scale if self.mattr_init_mask_path else None,
            "mattr_source": "github.com/aryamanarora/matryoshka-attribution@af82b2e",
            "bank_eval_every": self.bank_eval_every,
            "target_sparsity": None,
            "sparsity_loss_mode": "none (ordering; sigmoid top-k at a sampled k)",
        })
        return node_mask
