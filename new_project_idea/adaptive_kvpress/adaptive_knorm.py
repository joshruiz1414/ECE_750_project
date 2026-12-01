"""Per-layer adaptive Knorm press for the current KVPress ScorerPress API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    import torch
    from kvpress.presses.scorer_press import ScorerPress
    from kvpress.utils import compute_n_kept
except ImportError as exc:  # Allow the rest of the package to load before setup.
    torch = None  # type: ignore[assignment]
    ScorerPress = object  # type: ignore[misc,assignment]
    compute_n_kept = None  # type: ignore[assignment]
    _KV_IMPORT_ERROR = exc
else:
    _KV_IMPORT_ERROR = None


@dataclass
class AdaptiveKnormPress(ScorerPress):
    """Select an allowed removal ratio using a normalized Knorm boundary gap.

    `medium_threshold` and `high_threshold` must come from a calibration run.
    Scores are aggregated across batch and KV heads to make one decision per layer.
    """

    candidate_ratios: tuple[float, ...] = (0.25, 0.50, 0.75)
    medium_threshold: float | None = None
    high_threshold: float | None = None
    statistics: list[dict[str, Any]] = field(default_factory=list)
    compression_ratio: float = 0.25

    def __post_init__(self) -> None:
        if _KV_IMPORT_ERROR:
            raise ImportError("Install requirements.txt to use AdaptiveKnormPress") from _KV_IMPORT_ERROR
        ratios = tuple(sorted(set(self.candidate_ratios)))
        if not ratios or any(r <= 0 or r >= 1 for r in ratios):
            raise ValueError("candidate_ratios must be distinct values between 0 and 1")
        if self.medium_threshold is None or self.high_threshold is None:
            raise ValueError("Adaptive thresholds are unset; run scripts/calibrate.py and configure them")
        if not 0 <= self.medium_threshold <= self.high_threshold:
            raise ValueError("Thresholds must satisfy 0 <= medium_threshold <= high_threshold")
        self.candidate_ratios = ratios
        self.compression_ratio = ratios[0]

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        # Match KVPress KnormPress exactly.
        score_dtype = torch.promote_types(keys.dtype, torch.float32)
        return -torch.linalg.vector_norm(
            keys,
            dim=-1,
            dtype=score_dtype,
        )

    def separation(self, scores, compression_ratio: float) -> float:
        """Normalized adjacent score gap at the intended pruning boundary."""
        flat = scores.detach().float().reshape(-1)
        if flat.numel() < 2:
            return 0.0
        ordered = torch.sort(flat, descending=True).values
        kept = max(1, min(ordered.numel() - 1, int(round(ordered.numel() * (1 - compression_ratio)))))
        gap = (ordered[kept - 1] - ordered[kept]).clamp_min(0)
        scale = ordered.std(unbiased=False).clamp_min(torch.finfo(ordered.dtype).eps)
        return float((gap / scale).item())

    def choose_ratio(self, separation: float) -> float:
        # More separated importance scores permit more aggressive removal.
        if separation >= self.high_threshold:
            return self.candidate_ratios[-1]
        if separation >= self.medium_threshold:
            return self.candidate_ratios[len(self.candidate_ratios) // 2]
        return self.candidate_ratios[0]

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        layer_idx = int(getattr(module, "layer_idx", -1))
        before = int(keys.shape[2])
        # Measure the distribution at the same boundary as each candidate choice;
        # choose based on the middle candidate to avoid circular thresholding.
        probe_ratio = self.candidate_ratios[len(self.candidate_ratios) // 2]
        gap = self.separation(scores, probe_ratio)
        ratio = self.choose_ratio(gap)
        kept = compute_n_kept(before, ratio)
        indices = scores.topk(kept, dim=-1).indices.sort(dim=-1).values
        gather_index = indices.unsqueeze(-1).expand(*indices.shape, keys.shape[-1])
        keys_out = keys.gather(2, gather_index).contiguous()
        values_out = values.gather(2, gather_index).contiguous()
        self.statistics.append({
            "layer_index": layer_idx, "score_separation": gap,
            "compression_ratio": ratio, "entries_before": before,
            "entries_after": int(keys_out.shape[2]),
            "retention_ratio": float(keys_out.shape[2] / before) if before else 1.0,
        })
        return keys_out, values_out
