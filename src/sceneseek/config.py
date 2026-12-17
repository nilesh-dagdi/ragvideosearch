"""Application configuration.

Layered settings: init args > environment (`SCENESEEK_*`) > `.env` > YAML
(`configs/default.yaml`) > secrets. All tunables live here; nothing is
hard-coded in the pipelines.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

VectorMode = Literal["mean", "per_frame"]
QueueBackend = Literal["background", "arq"]
PipelineMode = Literal["legacy", "calibrated"]
QueryType = Literal["object_action", "emotion_event", "unknown"]
RerankErrorPolicy = Literal["drop", "retrieval_only"]
RerankConfidenceMode = Literal["heuristic", "logit"]
SpeechFusionMode = Literal["legacy", "v2"]
SpeechExpansionMode = Literal["static", "llm"]
SpeechCrossChannelMode = Literal["separate", "noisy_or"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Section):
    data_dir: Path = Path("./data")


class LimitsConfig(_Section):
    max_upload_mb: int = Field(default=20480, ge=1)
    allowed_ext: list[str] = Field(
        default_factory=lambda: [".mp4", ".mov", ".mkv", ".webm", ".avi"]
    )

    @field_validator("allowed_ext")
    @classmethod
    def _normalize_ext(cls, value: list[str]) -> list[str]:
        normalized = []
        for ext in value:
            ext = ext.strip().lower()
            if not ext.startswith("."):
                ext = f".{ext}"
            normalized.append(ext)
        return normalized


class SegmentationConfig(_Section):
    detector: str = "adaptive"
    min_segment_s: float = Field(default=1.5, gt=0)
    max_segment_s: float = Field(default=8.0, gt=0)
    window_s: float = Field(default=5.0, gt=0)
    overlap_s: float = Field(default=1.0, ge=0)
    frames_per_segment: int = Field(default=5, ge=1, le=16)
    vector_mode: VectorMode = "mean"

    @field_validator("overlap_s")
    @classmethod
    def _overlap_lt_window(cls, value: float) -> float:
        return value

    def validate_bounds(self) -> None:
        if self.min_segment_s > self.max_segment_s:
            raise ValueError("min_segment_s must be <= max_segment_s")
        if self.overlap_s >= self.window_s:
            raise ValueError("overlap_s must be < window_s")


class EmbedServerConfig(_Section):
    base_url: str = "http://127.0.0.1:11435"
    timeout_s: float = Field(default=60.0, gt=0)
    batch_size: int = Field(default=16, ge=1)


class VlmConfig(_Section):
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5vl:7b"
    num_ctx: int = Field(default=8192, ge=1024)
    max_image_side: int = Field(default=448, ge=64)
    max_frames: int = Field(default=5, ge=1, le=10)
    concurrency: int = Field(default=1, ge=1)
    timeout_s: float = Field(default=120.0, gt=0)
    retries: int = Field(default=3, ge=0)
    keep_alive: str = "30m"


class AsrConfig(_Section):
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11436"
    model: str = "large-v3"
    compute_type: str = "int8_float16"
    language: str | None = None
    vad_filter: bool = True
    word_timestamps: bool = True
    beam_size: int = Field(default=5, ge=1)
    timeout_s: float = Field(default=1800.0, gt=0)
    retries: int = Field(default=0, ge=0)
    sample_rate: int = Field(default=16000, ge=8000)
    chunk_target_s: float = Field(default=5.0, gt=0)
    chunk_max_s: float = Field(default=8.0, gt=0)
    chunk_min_pause_s: float = Field(default=0.4, ge=0)
    boundary_pad_s: float = Field(default=1.5, ge=0)
    transliterate: bool = True


class ModelsConfig(_Section):
    image_embedder: str = "google/siglip2-base-patch16-224"
    text_embedder: str = "BAAI/bge-m3"
    embed_batch_size: int = Field(default=16, ge=1)


class IndexConfig(_Section):
    version_prefix: str = "v1"
    max_failed_ratio: float = Field(default=0.2, ge=0, le=1)
    chunk_segments: int = Field(default=32, ge=1)
    timeout_s: float = Field(default=0.0, ge=0)
    timeout_factor: float = Field(default=3.0, gt=0)
    timeout_grace_s: float = Field(default=900.0, ge=0)
    min_timeout_s: float = Field(default=1800.0, gt=0)
    requeue_stale_s: float = Field(default=600.0, gt=0)


class SearchConfig(_Section):
    candidate_k: int = Field(default=30, ge=1)
    # Exact candidate retrieval: for corpora at or below
    # `candidate_exact_max_segments`, every segment passing a per-modality gate
    # is scored instead of only the per-modality top `candidate_k`. This removes
    # the top-K recall cutoff entirely. Above the threshold the engine falls back
    # to a deeper ANN prefetch (`candidate_deep_k`).
    candidate_exact: bool = True
    candidate_exact_max_segments: int = Field(default=10_000, ge=1)
    candidate_deep_k: int = Field(default=200, ge=1)
    rerank: bool = True
    # `rerank_k` is a floor: with `rerank_count == 0` the engine reranks
    # ``max(rerank_k, requested top_k)`` eligible candidates so a top_k of 10 is
    # never silently pruned to 3. Set `rerank_count > 0` for an explicit cap.
    # The default caps reranking at 30 eligible candidates: raising it lets
    # deeper candidates survive but costs VLM latency.
    rerank_k: int = Field(default=3, ge=1)
    rerank_count: int = Field(default=30, ge=0)
    rerank_weight: float = Field(default=0.6, ge=0, le=1)
    rerank_min_prob: float = Field(default=0.5, ge=0, le=1)
    min_score: float = Field(default=0.25, ge=0, le=1)
    # Independent per-channel calibration. SigLIP (visual) and BGE-M3 (caption)
    # cosine scales are not comparable, so each modality is gated and mapped to
    # [0, 1] with its own bounds before blending. The *_full_score values are the
    # approximate cosine considered a strong match for that channel; tune them
    # from the distributions documented in README.
    visual_min_score: float = Field(default=0.10, ge=0, le=1)
    caption_min_score: float = Field(default=0.55, ge=0, le=1)
    visual_full_score: float = Field(default=0.30, gt=0, le=1)
    caption_full_score: float = Field(default=0.65, gt=0, le=1)
    merge_gap_s: float = Field(default=1.0, ge=0)
    max_clip_s: float = Field(default=15.0, gt=0)
    query_expansion: bool = False
    speech_enabled: bool = True
    speech_weight: float = Field(default=1.0, ge=0)
    speech_min_score: float = Field(default=0.63, ge=0, le=1)
    auto_speech_routing: bool = True
    lexical_candidates: int = Field(default=20, ge=1)
    speech_query_aliases: bool = True
    speech_translate: bool = False
    speech_fusion_mode: SpeechFusionMode = "legacy"
    speech_expansion_mode: SpeechExpansionMode = "static"
    speech_candidates_per_signal: int = Field(default=100, ge=1)
    speech_candidate_limit: int = Field(default=200, ge=1)
    speech_sem_alpha: float = Field(default=15.0, ge=0.0)
    speech_sem_b: float = Field(default=0.62, ge=-1.0, le=1.0)
    speech_sem_beta: float = Field(default=0.4, ge=0.0)
    speech_lex_alpha: float = Field(default=10.0, ge=0.0)
    speech_lex_b: float = Field(default=0.70, ge=-1.0, le=1.0)
    speech_lex_beta: float = Field(default=0.4, ge=0.0)
    speech_agreement_bonus: float = Field(default=0.25, ge=0.0)
    speech_quote_lambda_s: float = Field(default=0.6, ge=0.0)
    speech_quote_lambda_l: float = Field(default=1.0, ge=0.0)
    speech_phrase_intent_lambda_s: float = Field(default=1.0, ge=0.0)
    speech_phrase_intent_lambda_l: float = Field(default=0.7, ge=0.0)
    speech_topic_lambda_s: float = Field(default=1.0, ge=0.0)
    speech_topic_lambda_l: float = Field(default=0.4, ge=0.0)
    speech_unknown_lambda_s: float = Field(default=1.0, ge=0.0)
    speech_unknown_lambda_l: float = Field(default=0.8, ge=0.0)
    speech_fusion_score_cap: float = Field(default=0.98, gt=0.0, le=1.0)
    speech_rerank_score_cap: float = Field(default=0.98, gt=0.0, le=1.0)
    speech_rerank_score_floor: float = Field(default=0.02, ge=0.0, lt=1.0)
    speech_rerank_k: int = Field(default=50, ge=1)
    speech_judge_t_a: float = Field(default=3.0, gt=0.0)
    speech_judge_t_b: float = Field(default=3.0, gt=0.0)
    speech_rerank_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    speech_tau: float = Field(default=0.55, ge=0.0, le=1.0)
    speech_pad_s: float = Field(default=0.7, ge=0.0)
    speech_sentence_extend_s: float = Field(default=1.5, ge=0.0)
    speech_topic_peak_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    speech_topic_max_s: float = Field(default=60.0, gt=0.0)
    speech_merge_gap_s: float = Field(default=1.0, ge=0.0)
    speech_lexical_merge_gap_s: float = Field(default=1.0, ge=0.0)
    speech_cross_channel_mode: SpeechCrossChannelMode = "separate"
    speech_lexical_fuzzy_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    speech_lexical_order_factor: float = Field(default=0.75, ge=0.0, le=1.0)
    speech_lexical_window_extra: int = Field(default=2, ge=0)
    speech_asr_hygiene: bool = True
    speech_no_speech_prob_max: float = Field(default=0.6, ge=0.0, le=1.0)
    speech_compression_ratio_max: float = Field(default=2.4, ge=0.0)
    speech_avg_logprob_min: float = Field(default=-1.0, le=0.0)
    speech_judge_a_url: str | None = None
    speech_judge_a_model: str = "BAAI/bge-reranker-v2-m3"
    # Scoring pipeline. The calibrated path is opt-in until evaluation improves.
    pipeline: PipelineMode = "legacy"
    # Candidate calibration. In exact mode, visual/caption statistics are
    # computed on the complete raw score pools before top-K truncation. Missing
    # modality scores stay unavailable and are never treated as zero.
    visual_baseline: float = Field(default=0.09, ge=-1.0, le=1.0)
    visual_alpha: float = Field(default=40.0, ge=0.0)
    caption_baseline: float = Field(default=0.58, ge=-1.0, le=1.0)
    caption_alpha: float = Field(default=15.0, ge=0.0)
    relative_score_beta: float = Field(default=0.4, ge=0.0)
    calibration_epsilon: float = Field(default=0.01, gt=0.0)
    calibration_z_min: float = Field(default=-3.0, ge=-20.0, le=-1.0)
    calibration_z_max: float = Field(default=6.0, gt=0.0)
    # Initial fusion deliberately uses equal modality weights. Query-type weights
    # remain available for a separate ablation after base fusion is validated.
    visual_fusion_weight: float = Field(default=1.0, ge=0.0)
    caption_fusion_weight: float = Field(default=1.0, ge=0.0)
    fusion_agreement_weight: float = Field(default=0.25, ge=0.0)
    fusion_score_cap: float = Field(default=0.98, gt=0.0, le=1.0)
    query_type_weighting: bool = False
    object_action_visual_weight: float = Field(default=1.0, ge=0.0)
    object_action_caption_weight: float = Field(default=0.8, ge=0.0)
    emotion_event_visual_weight: float = Field(default=0.7, ge=0.0)
    emotion_event_caption_weight: float = Field(default=1.0, ge=0.0)
    unknown_visual_weight: float = Field(default=1.0, ge=0.0)
    unknown_caption_weight: float = Field(default=1.0, ge=0.0)
    # Optional post-calibration candidate limit. 0 keeps the full union.
    max_candidate_pool: int = Field(default=0, ge=0)
    # Structured reranking. Exactly one configured VLM remains the judge.
    rerank_structured: bool = True
    rerank_frames: int = Field(default=10, ge=1, le=12)
    rerank_frame_multiplier: int = Field(default=2, ge=1, le=4)
    rerank_frame_min_diff: float = Field(default=0.015, ge=0.0, le=1.0)
    rerank_temperature: float = Field(default=3.0, gt=0.0)
    # `heuristic` intentionally avoids treating model confidence as calibrated.
    rerank_confidence_mode: RerankConfidenceMode = "heuristic"
    retrieval_final_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    rerank_final_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    final_min_score: float = Field(default=0.45, ge=0.0, le=1.0)
    rerank_error_policy: RerankErrorPolicy = "drop"
    include_unreranked_in_results: bool = False


class ClipsConfig(_Section):
    pad_s: float = Field(default=0.5, ge=0)
    fast_copy: bool = False
    ffmpeg_dir: str = "D:/editrepo/tools/ffmpeg/bin"
    crf: int = Field(default=23, ge=0, le=51)
    preset: str = "veryfast"
    timeout_s: float = Field(default=180.0, gt=0)
    concurrency: int = Field(default=2, ge=1)


class QueueConfig(_Section):
    backend: QueueBackend = "background"


class QdrantConfig(_Section):
    url: str = "http://127.0.0.1:6333"
    api_key: str | None = None
    collection: str = "segments"
    frames_collection: str = "frames"
    speech_collection: str = "speech"
    timeout_s: float = 30.0


class Settings(BaseSettings):
    """Root settings object."""

    model_config = SettingsConfigDict(
        env_prefix="SCENESEEK_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        yaml_file=os.environ.get("SCENESEEK_CONFIG", "configs/default.yaml"),
        yaml_file_encoding="utf-8",
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    embed_server: EmbedServerConfig = Field(default_factory=EmbedServerConfig)
    vlm: VlmConfig = Field(default_factory=VlmConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    clips: ClipsConfig = Field(default_factory=ClipsConfig)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = YamlConfigSettingsSource(settings_cls)
        return (init_settings, env_settings, dotenv_settings, yaml_source, file_secret_settings)

    def model_post_init(self, __context: object) -> None:
        self.segmentation.validate_bounds()
        if self.asr.chunk_target_s > self.asr.chunk_max_s:
            raise ValueError("asr.chunk_target_s must be <= asr.chunk_max_s")

    @property
    def data_dir(self) -> Path:
        return Path(self.paths.data_dir).expanduser().resolve()

    @property
    def videos_dir(self) -> Path:
        return self.data_dir / "videos"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "sceneseek.db"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.videos_dir, self.clips_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_settings(**overrides: object) -> Settings:
    """Build a settings object with explicit overrides (useful in tests)."""
    return Settings(**cast(dict[str, Any], overrides))
