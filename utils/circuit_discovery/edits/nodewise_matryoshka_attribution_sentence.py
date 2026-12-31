"""Matryoshka attribution over whole sentences (one score per reasoning sentence).

Same optimiser as ``nodewise_matryoshka_attribution`` (sigmoid top-k mask at a
freshly sampled number of kept units every step, Adam on the task loss, no
sparsity penalty, one ordering per run). The unit is different: instead of
one score per (query sentence, key sentence) pair there is one score per
*key* sentence ``j``, and the mask value ``m_j`` of that sentence is applied
to every eligible query row at once, so removing a unit means "these rows can
no longer read sentence ``j``".

Which rows lose the read is the ablation this trainer exists for
(``algorithm_kwargs.mask_suffix_rows``):

- ``false`` (prefix rows only): the later sentences of the reasoning prefix
  lose the read. Every token after the prefix (the teacher-forced
  continuation and the answer probe) still reads sentence ``j`` directly.
  This is the intervention of the paper's sentence-pair masks.
- ``true`` (prefix rows and suffix rows): the later prefix sentences *and*
  every token after the prefix lose the read.

Units. With ``S`` prefix sentences of which the first ``F`` are frozen prompt
sentences, the units are the reasoning sentences ``F .. S-2``. The last
prefix sentence ``S-1`` is never a unit in either setting: with prefix rows
only it has no later prefix row, so it would have no effect there, and the
two settings must rank the same set of sentences. Sentence gap must be 1
(only a sentence's read of itself is exempt).

Implementation. The suffix rows are reached through the existing filter
machinery, with no change to the mask expansion: for ``mask_suffix_rows`` a
pseudo-sentence covering every token after the prefix is appended to the
sentence list and the run uses ``mask_mode="both"`` with
``num_prefix_sentences = S``, which makes that row (and no column of it)
eligible. The learnable tensor is ``(1, n_units)``; the forward mask is the
``(K, S', S')`` broadcast of the unit values down their columns.

The saved ``NodeMask`` has ``scores`` = one float per prefix sentence (0.0 for
sentences that are not units), ``metadata["unit_sentences"]`` = the unit
indices, ``metadata["mask_granularity"] = "column"``.

Config: as ``nodewise_matryoshka_attribution`` (``mask_granularity: pair`` in
the YAML selects the 2-D mask plumbing; ``mask_mode: prefix``;
``freeze_prompt_sentences: true``), plus ``algorithm_kwargs.mask_suffix_rows``.

Registered as ``nodewise_matryoshka_attribution_sentence``.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from utils.utils import Sentence
from utils.circuit_discovery.edits.nodewise_deterministic_mask_trainers import n_keep_at_target
from utils.circuit_discovery.edits.nodewise_matryoshka_attribution import (
    NodewiseMatryoshkaAttribution,
    sample_k,
    sigmoid_topk,
)
from utils.circuit_discovery.edits.nodewise_subnetwork_probing_sdpa import _HC_BETA


def unit_sentences(num_prefix_sentences: int, num_frozen_prompt_sentences: int) -> List[int]:
    """Indices of the rankable sentences: reasoning sentences except the last prefix sentence."""
    return list(range(int(num_frozen_prompt_sentences), int(num_prefix_sentences) - 1))


def column_mask(unit_values: torch.Tensor, unit_index: torch.Tensor, cell_mask: torch.Tensor) -> torch.Tensor:
    """``(K, n_units)`` unit values -> ``(K, S', S')`` mask: the value of unit ``j``
    on every cell of column ``j`` where ``cell_mask`` is True, 1 elsewhere.
    Differentiable in ``unit_values``."""
    K = unit_values.shape[0]
    num_sents = cell_mask.shape[0]
    col = torch.ones(K, num_sents, dtype=unit_values.dtype, device=unit_values.device)
    col = col.index_copy(1, unit_index, unit_values)
    full = col.unsqueeze(1).expand(K, num_sents, num_sents)
    return torch.where(cell_mask.unsqueeze(0), full, torch.ones_like(full))


class NodewiseMatryoshkaAttributionSentence(NodewiseMatryoshkaAttribution):
    """One score per reasoning sentence; the rows that lose the read are the
    later prefix sentences, plus every token after the prefix when
    ``mask_suffix_rows`` is set."""

    ALGORITHM_NAME = "nodewise_matryoshka_attribution_sentence"

    def __init__(self, mask_suffix_rows: bool = False, **kwargs):
        super().__init__(**kwargs)
        if self.mattr_init_mask_path:
            raise ValueError(f"{self.ALGORITHM_NAME}: mattr_init_mask_path is not supported")
        if self.sentence_gap != 1:
            raise ValueError(f"{self.ALGORITHM_NAME} is defined for sentence_gap 1, got {self.sentence_gap}")
        self.mask_suffix_rows = bool(mask_suffix_rows)
        self._num_prefix_sents: Optional[int] = None
        self._num_frozen: Optional[int] = None
        self._units: List[int] = []
        self._unit_index = None
        self._cell_mask = None

    # -- parameter and mask ---------------------------------------------------

    def _init_log_alpha(self, granularity, num_heads, num_sents, device, combined_filter=None):
        assert combined_filter is not None and self._num_prefix_sents is not None
        self._combined_filter = combined_filter
        learnable = (~combined_filter.bool()).to(device)
        S = self._num_prefix_sents
        assert num_sents == S + (1 if self.mask_suffix_rows else 0), (num_sents, S)
        self._units = unit_sentences(S, self._num_frozen)
        if not self._units:
            raise ValueError(f"{self.ALGORITHM_NAME}: no rankable sentence (S={S}, frozen={self._num_frozen})")
        self._unit_index = torch.tensor(self._units, dtype=torch.long, device=device)
        is_unit = torch.zeros(num_sents, dtype=torch.bool, device=device)
        is_unit[self._unit_index] = True
        self._cell_mask = learnable & is_unit.unsqueeze(0)
        # every unit column must cover exactly the rows of its setting
        last_row = S if self.mask_suffix_rows else S - 1
        for j in self._units:
            rows = self._cell_mask[:, j].nonzero(as_tuple=True)[0].tolist()
            assert rows == list(range(j + 1, last_row + 1)), (j, rows, last_row)
        # the base class reads the number of units from _pool_index
        self._pool_index = torch.arange(len(self._units), device=device)
        print(f"  {self.ALGORITHM_NAME}: {len(self._units)} sentence units "
              f"(sentences {self._units[0]}-{self._units[-1]}), rows that lose the read: "
              f"{'later prefix sentences + every token after the prefix' if self.mask_suffix_rows else 'later prefix sentences only'}")
        return torch.zeros(1, len(self._units), dtype=torch.float32, device=device).requires_grad_(True)

    def _sample_masks(self, log_alpha, granularity, beta: float = _HC_BETA):
        self._theta_ref = log_alpha
        scores = log_alpha[0]
        n = scores.numel()
        K = self._hc_total_samples
        ks = [sample_k(n, self.mattr_k_schedule) for _ in range(K)]
        self._last_ks = ks
        k_t = torch.tensor(ks, dtype=torch.float64, device=scores.device).view(K, 1)
        values = sigmoid_topk(scores.unsqueeze(0).expand(K, -1), k_t,
                              T=self.mattr_temperature, n_iters=self.mattr_bisection_iters)
        mask = column_mask(values, self._unit_index, self._cell_mask)
        return {l: mask for l in self.layers}

    def _ones_masks(self, granularity, num_heads, num_sents, device):
        ones = torch.ones(1, num_sents, num_sents, device=device)
        return {l: ones for l in self.layers}

    # -- periodic binary evaluation on the training bank ----------------------

    def _bank_topk_eval(self, step, continuations, clean_logits_list, position_mask_overrides):
        scores = self._theta_ref[0].detach()
        n = scores.numel()
        try:
            if self._bank_kl_all_removed is None:
                hard = column_mask(torch.zeros(1, n, device=scores.device), self._unit_index, self._cell_mask)[0]
                self._bank_kl_all_removed = self._bank_losses(
                    hard, continuations, clean_logits_list, position_mask_overrides)
            for s in self.mattr_eval_sparsities:
                n_keep = n_keep_at_target(n, s)
                keep = torch.zeros(1, n, device=scores.device)
                if n_keep > 0:
                    keep[0, torch.topk(scores, n_keep).indices] = 1.0
                hard = column_mask(keep, self._unit_index, self._cell_mask)[0]
                losses = self._bank_losses(hard, continuations, clean_logits_list, position_mask_overrides)
                t = torch.tensor(losses)
                self._write_jsonl("bank_topk_eval.jsonl", {
                    "step": step, "sparsity": s, "n_keep": n_keep, "n_valid": n,
                    "n_continuations": len(losses), "mean": float(t.mean()), "median": float(t.median()),
                    "max": float(t.max()), "per_continuation": losses,
                    "all_removed_per_continuation": self._bank_kl_all_removed,
                })
                print(f"  [bank top-k eval] step {step} sparsity {s:g}: n_keep {n_keep}/{n}, "
                      f"mean KL {float(t.mean()):.5f}, median {float(t.median()):.5f}")
        finally:
            if self._installed_mask_dict is not None:
                from utils.circuit_discovery.edits.nodewise_subnetwork_probing_sdpa import (
                    NodewiseSubnetworkProbingSDPA,
                )
                NodewiseSubnetworkProbingSDPA._install_masks(self, self._installed_mask_dict)

    # -- readout ---------------------------------------------------------------

    def _score_readout(self, readout_source, readout_fn, granularity, num_heads):
        with torch.no_grad():
            unit_scores = readout_fn(readout_source)[0].tolist()
        out = [0.0] * self._num_prefix_sents
        for j, v in zip(self._units, unit_scores):
            out[j] = float(v)
        return out

    def discover(self, input_ids, sentences, continuations, mask_mode: str = "prefix",
                 num_prefix_sentences: Optional[int] = None, num_frozen_prompt_sentences: int = 0, **kwargs):
        S = len(sentences)
        prefix_len = input_ids.shape[-1]
        if mask_mode != "prefix":
            raise ValueError(f"{self.ALGORITHM_NAME}: set mask_mode: prefix (the suffix rows are "
                             f"selected with algorithm_kwargs.mask_suffix_rows)")
        if num_prefix_sentences is not None and num_prefix_sentences != S:
            raise ValueError(f"{self.ALGORITHM_NAME}: every sentence must be a prefix sentence")
        if sentences[-1].end + 1 != prefix_len:
            raise ValueError(f"{self.ALGORITHM_NAME}: the sentence list must end at the prefix end "
                             f"(last sentence ends at {sentences[-1].end}, prefix has {prefix_len} tokens); "
                             f"train on a rollout bank (sentences_after_prefix is then 0)")
        self._num_prefix_sents = S
        self._num_frozen = int(num_frozen_prompt_sentences)
        run_sentences = list(sentences)
        run_mode = "prefix"
        if self.mask_suffix_rows:
            max_cont = max(c.shape[-1] for c in continuations)
            run_sentences.append(Sentence(start=prefix_len, end=prefix_len + max_cont - 1))
            run_mode = "both"
        node_mask = super().discover(
            input_ids=input_ids, sentences=run_sentences, continuations=continuations, mask_mode=run_mode,
            num_prefix_sentences=S, num_frozen_prompt_sentences=num_frozen_prompt_sentences, **kwargs)
        node_mask.sentences = node_mask.sentences[:S]
        node_mask.algorithm = self.ALGORITHM_NAME
        node_mask.metadata.update({
            "mask_granularity": "column",
            "mask_mode": "prefix",
            "mask_suffix_rows": self.mask_suffix_rows,
            "unit_sentences": list(self._units),
            "num_units": len(self._units),
            "rows_that_lose_the_read": (
                "later prefix sentences and every token after the prefix" if self.mask_suffix_rows
                else "later prefix sentences only"),
        })
        return node_mask
