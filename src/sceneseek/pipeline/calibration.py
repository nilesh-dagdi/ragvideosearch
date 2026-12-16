"""Pure calibration and agreement-fusion helpers for the opt-in search pipeline.

These functions are intentionally infrastructure-free and return heuristic
[0, 1] scores. They are not calibrated probabilities until evaluated and
fitted against labeled relevance data.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class CalibrationStats:
    count: int
    median: float | None = None
    mad: float | None = None
    available: bool = False


@dataclass(frozen=True, slots=True)
class CalibrationParams:
    baseline: float
    alpha: float
    relative_beta: float
    epsilon: float = 0.01
    z_min: float = -3.0
    z_max: float = 6.0


@dataclass(frozen=True, slots=True)
class ModalityScore:
    raw: float | None = None
    available: bool = False
    median: float | None = None
    mad: float | None = None
    z: float | None = None
    calibrated: float | None = None


@dataclass(frozen=True, slots=True)
class FusionResult:
    score: float
    visual_contribution: float | None = None
    caption_contribution: float | None = None
    contributing_modalities: tuple[str, ...] = field(default_factory=tuple)


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def clamp01(value: float) -> float:
    return clamp(value, 0.0, 1.0)


def sigmoid(value: float) -> float:
    if value >= 50.0:
        return 1.0
    if value <= -50.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def logit(value: float) -> float:
    clipped = clamp(value, 1e-6, 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def robust_stats(values: Sequence[float]) -> CalibrationStats:
    clean = [float(value) for value in values if math.isfinite(value)]
    if not clean:
        return CalibrationStats(count=0)
    median = float(statistics.median(clean))
    mad = float(statistics.median(abs(value - median) for value in clean))
    return CalibrationStats(count=len(clean), median=median, mad=mad, available=True)


def robust_z(
    value: float,
    stats: CalibrationStats,
    *,
    epsilon: float = 0.01,
    z_min: float = -3.0,
    z_max: float = 6.0,
) -> float:
    if stats.median is None or stats.mad is None:
        return 0.0
    denominator = 1.4826 * stats.mad + epsilon
    return clamp((value - stats.median) / denominator, z_min, z_max)


def calibrate_modality(
    raw_scores: Sequence[float | None],
    params: CalibrationParams,
) -> tuple[list[ModalityScore], CalibrationStats]:
    values = [float(value) for value in raw_scores if value is not None and math.isfinite(value)]
    stats = robust_stats(values)
    calibrated: list[ModalityScore] = []
    for raw in raw_scores:
        if raw is None or not math.isfinite(raw):
            calibrated.append(
                ModalityScore(
                    median=stats.median,
                    mad=stats.mad,
                )
            )
            continue
        z = robust_z(
            raw,
            stats,
            epsilon=params.epsilon,
            z_min=params.z_min,
            z_max=params.z_max,
        )
        linear = params.alpha * (raw - params.baseline) + params.relative_beta * z
        calibrated.append(
            ModalityScore(
                raw=raw,
                available=True,
                median=stats.median,
                mad=stats.mad,
                z=z,
                calibrated=clamp01(sigmoid(linear)),
            )
        )
    return calibrated, stats


def fuse_modalities(
    visual: ModalityScore | None,
    caption: ModalityScore | None,
    *,
    visual_weight: float = 1.0,
    caption_weight: float = 1.0,
    agreement_weight: float = 0.25,
    score_cap: float = 0.98,
) -> FusionResult:
    visual_p = visual.calibrated if visual and visual.available else None
    caption_p = caption.calibrated if caption and caption.available else None

    if visual_p is None and caption_p is None:
        return FusionResult(score=0.0)
    if visual_p is None:
        value = clamp01(caption_weight * float(caption_p if caption_p is not None else 0.0))
        return FusionResult(
            score=min(value, score_cap),
            caption_contribution=value,
            contributing_modalities=("caption",),
        )
    if caption_p is None:
        value = clamp01(visual_weight * float(visual_p if visual_p is not None else 0.0))
        return FusionResult(
            score=min(value, score_cap),
            visual_contribution=value,
            contributing_modalities=("visual",),
        )

    visual_a = clamp01(visual_weight * float(visual_p))
    caption_b = clamp01(caption_weight * float(caption_p))
    combined = max(visual_a, caption_b) + agreement_weight * min(visual_a, caption_b)
    return FusionResult(
        score=clamp(min(combined, score_cap), 0.0, score_cap),
        visual_contribution=visual_a,
        caption_contribution=caption_b,
        contributing_modalities=("visual", "caption"),
    )


def blend_final_scores(
    retrieval: float,
    rerank: float | None,
    *,
    retrieval_weight: float = 0.35,
    rerank_weight: float = 0.65,
    use_logit: bool = False,
) -> float:
    retrieval = clamp01(retrieval)
    if rerank is None:
        return retrieval
    rerank = clamp01(rerank)
    total = max(retrieval_weight + rerank_weight, 1e-9)
    if not use_logit:
        return clamp01(
            (retrieval_weight * retrieval + rerank_weight * rerank) / total
        )
    linear = (retrieval_weight * logit(retrieval) + rerank_weight * logit(rerank)) / total
    return clamp01(sigmoid(linear))


def temperature_scaled_probability(
    probability: float | None,
    *,
    temperature: float,
) -> float | None:
    if probability is None:
        return None
    clipped = clamp(probability, 0.001, 0.999)
    return sigmoid(logit(clipped) / max(temperature, 1e-6))
