from __future__ import annotations

import logging
import os
from hashlib import sha1
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    return logger


@dataclass
class LLMConfig:
    mode: str = os.getenv("LLM_MODE", "")
    dataset_hint: str = os.getenv("DATASET_HINT", "").strip().lower()
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    base_url: str = os.getenv("OPENAI_BASE_URL", "").strip()
    max_tokens: int = int(os.getenv("OPENIE_MAX_TOKENS", "1200"))
    temperature: float = float(os.getenv("OPENIE_TEMPERATURE", "0.0"))
    self_consistency_samples: int = int(os.getenv("LLM_SELF_CONSISTENCY_SAMPLES", "3"))
    complex_prompt_enabled: bool = os.getenv("LLM_COMPLEX_PROMPT", "0") == "1"
    prompt_variant: str = os.getenv("LLM_PROMPT_VARIANT", "default").strip()
    clause_mode: str = os.getenv("CLAUSE_MODE", "fallback").strip().lower()
    structured_mode: str = os.getenv("STRUCTURED_MODE", "default").strip().lower()
    primary_backend: str = os.getenv("PRIMARY_EXTRACTOR_BACKEND", "structured").strip().lower()
    auxiliary_backends: str = os.getenv("AUXILIARY_EXTRACTOR_BACKENDS", "").strip().lower()
    primary_backend_path: str = os.getenv("PRIMARY_EXTRACTOR_BACKEND_PATH", "").strip()
    primary_backend_format: str = os.getenv("PRIMARY_EXTRACTOR_BACKEND_FORMAT", "auto").strip().lower()
    llm_fallback_mode: str = os.getenv("LLM_FALLBACK_MODE", "if_sparse").strip().lower()
    llm_verifier_enabled: bool = os.getenv("LLM_VERIFIER_ENABLED", "1") != "0"
    relation_variant_expansion: bool = os.getenv("RELATION_VARIANT_EXPANSION", "0") == "1"
    max_relation_variants: int = int(os.getenv("MAX_RELATION_VARIANTS", "1"))
    precision_profile: str = os.getenv("PRECISION_PROFILE", "balanced").strip().lower()
    cache_enabled: bool = os.getenv("LLM_CACHE_ENABLED", "1") != "0"
    cache_dir: str = str(RESULTS_DIR / "llm_cache")
    correct_review_enabled: bool = os.getenv("LLM_CORRECT_REVIEW_ENABLED", "1") != "0"
    correct_review_batch_size: int = int(os.getenv("LLM_CORRECT_REVIEW_BATCH_SIZE", "12"))
    relation_canonicalization_enabled: bool = os.getenv("RELATION_CANONICALIZATION_ENABLED", "1") != "0"
    relation_canonicalization_batch_size: int = int(os.getenv("RELATION_CANONICALIZATION_BATCH_SIZE", "12"))
    relation_canonicalization_min_confidence: float = float(os.getenv("RELATION_CANONICALIZATION_MIN_CONFIDENCE", "0.55"))
    entity_enrichment_enabled: bool = os.getenv("ENTITY_ENRICHMENT_ENABLED", "1") != "0"
    grounded_llm_enabled: bool = os.getenv("GROUNDED_LLM_ENABLED", "1") != "0"
    grounded_llm_mode: str = os.getenv("GROUNDED_LLM_MODE", "if_sparse").strip().lower()
    grounded_llm_min_confidence: float = float(os.getenv("GROUNDED_LLM_MIN_CONFIDENCE", "0.6"))
    preprocess_enabled: bool = os.getenv("PREPROCESS_ENABLED", "1") != "0"
    preprocess_clause_mode: str = os.getenv("PREPROCESS_CLAUSE_MODE", "if_complex").strip().lower()
    preprocess_coref_mode: str = os.getenv("PREPROCESS_COREF_MODE", "if_pronoun").strip().lower()
    schema_relation_hints: str = os.getenv("SCHEMA_RELATION_HINTS", "").strip()
    preprocess_integration_mode: str = os.getenv("PREPROCESS_INTEGRATION_MODE", "primary_input").strip().lower()
    max_candidate_keep: int = int(os.getenv("MAX_CANDIDATE_KEEP", "0"))

    def __post_init__(self) -> None:
        if not self.model:
            self.model = "gpt-4o-mini"
        self.correct_review_batch_size = max(1, int(self.correct_review_batch_size))
        self.relation_canonicalization_batch_size = max(1, int(self.relation_canonicalization_batch_size))
        self.relation_canonicalization_min_confidence = max(
            0.0,
            min(1.0, float(self.relation_canonicalization_min_confidence)),
        )
        self.grounded_llm_min_confidence = max(0.0, min(1.0, float(self.grounded_llm_min_confidence)))
        if self.preprocess_clause_mode not in {"off", "always", "if_complex"}:
            self.preprocess_clause_mode = "if_complex"
        if self.preprocess_coref_mode not in {"off", "always", "if_pronoun"}:
            self.preprocess_coref_mode = "if_pronoun"
        if self.preprocess_integration_mode not in {"separate_source", "primary_input"}:
            self.preprocess_integration_mode = "primary_input"
        self.max_candidate_keep = max(0, int(self.max_candidate_keep))
        mode = str(self.mode or "").strip().lower()
        if mode in {"api", "mock"}:
            self.mode = mode
        else:
            self.mode = "api" if self.api_key else "mock"


@dataclass
class ThresholdConfig:
    theta_high: float = float(os.getenv("THETA_HIGH", "0.65"))
    theta_low: float = float(os.getenv("THETA_LOW", "0.25"))


@dataclass
class CalibrationConfig:
    method: str = os.getenv("CALIBRATION_METHOD", "platt")
    ece_bins: int = int(os.getenv("ECE_BINS", "10"))
    platt_lr: float = float(os.getenv("PLATT_LR", "0.05"))
    platt_epochs: int = int(os.getenv("PLATT_EPOCHS", "400"))


@dataclass
class AblationConfig:
    stage1_multigranularity: bool = os.getenv("ABLATION_STAGE1_MULTIGRANULARITY", "1") != "0"
    stage2_enabled: bool = os.getenv("ABLATION_STAGE2_ENABLED", "1") != "0"
    stage3_enabled: bool = os.getenv("ABLATION_STAGE3_ENABLED", "1") != "0"
    stage4_enabled: bool = os.getenv("ABLATION_STAGE4_ENABLED", "1") != "0"
    calibration_enabled: bool = os.getenv("ABLATION_CALIBRATION_ENABLED", "1") != "0"
    risk_control_enabled: bool = os.getenv("ABLATION_RISK_CONTROL_ENABLED", "1") != "0"
    graph_features_enabled: bool = os.getenv("ABLATION_GRAPH_FEATURES_ENABLED", "1") != "0"


@dataclass
class PipelineConfig:
    dataset: str = "mini"
    dataset_path: str = ""
    max_samples: int | None = 50
    seed: int = 42
    llm: LLMConfig = field(default_factory=LLMConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    output_dir: str = str(RESULTS_DIR)

    def ensure_dirs(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.llm.cache_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        llm = data.get("llm")
        if isinstance(llm, dict) and llm.get("api_key"):
            llm["api_key"] = "***redacted***"
        return data


def stable_cache_key(*parts: str) -> str:
    payload = "\n".join(str(part or "") for part in parts)
    return sha1(payload.encode("utf-8")).hexdigest()
