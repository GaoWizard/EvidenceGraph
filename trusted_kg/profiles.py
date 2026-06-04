from __future__ import annotations

import os

from .config import PipelineConfig


DATASET_PROFILES: dict[str, dict[str, object]] = {
    "carb": {
        "name": "carb_prompt_absorbed_default_v3",
        "prompt_variant": "carb_core_oneshot_v1",
        "structured_mode": "carb_balanced_v1",
        "primary_backend": "structured",
        "auxiliary_backends": "llm",
        "clause_mode": "off",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": False,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "benchmark_strict",
        "max_candidate_keep": 5,
        "relation_canonicalization_enabled": False,
        "entity_enrichment_enabled": False,
        "grounded_llm_enabled": False,
        "correct_review_enabled": True,
        "preprocess_enabled": False,
        "preprocess_clause_mode": "off",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "primary_input",
    },
    "oie2016": {
        "name": "oie2016_prompt_absorbed_default_v3",
        "prompt_variant": "generic_oneshot_v1",
        "structured_mode": "oie_coverage_v1",
        "primary_backend": "structured",
        "auxiliary_backends": "llm",
        "clause_mode": "off",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": False,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "benchmark_strict",
        "max_candidate_keep": 4,
        "relation_canonicalization_enabled": False,
        "entity_enrichment_enabled": False,
        "grounded_llm_enabled": False,
        "correct_review_enabled": True,
        "preprocess_enabled": False,
        "preprocess_clause_mode": "off",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "primary_input",
    },
    "re_oie2016": {
        "name": "re_oie2016_prompt_absorbed_default_v3",
        "prompt_variant": "generic_oneshot_v1",
        "structured_mode": "oie_coverage_v1",
        "primary_backend": "structured",
        "auxiliary_backends": "llm",
        "clause_mode": "off",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": False,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "benchmark_strict",
        "max_candidate_keep": 4,
        "relation_canonicalization_enabled": False,
        "entity_enrichment_enabled": False,
        "grounded_llm_enabled": False,
        "correct_review_enabled": True,
        "preprocess_enabled": False,
        "preprocess_clause_mode": "off",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "primary_input",
    },
    "lsoie": {
        "name": "lsoie_locked_v2",
        "prompt_variant": "lsoie_explicit_v2",
        "structured_mode": "lsoie_explicit_v2",
        "primary_backend": "llm",
        "clause_mode": "fallback",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": True,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "balanced",
        "relation_canonicalization_enabled": False,
        "entity_enrichment_enabled": False,
        "grounded_llm_enabled": False,
        "preprocess_enabled": True,
        "preprocess_clause_mode": "if_complex",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "separate_source",
    },
    "webnlg": {
        "name": "webnlg_edc_default_v2",
        "prompt_variant": "default",
        "structured_mode": "default",
        "primary_backend": "edc",
        "clause_mode": "off",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": True,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "balanced",
        "relation_canonicalization_enabled": True,
        "entity_enrichment_enabled": True,
        "grounded_llm_enabled": False,
        "preprocess_enabled": False,
        "preprocess_clause_mode": "off",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "primary_input",
    },
    "kelm": {
        "name": "kelm_codekg_default_v1",
        "prompt_variant": "default",
        "structured_mode": "default",
        "primary_backend": "codekg",
        "clause_mode": "off",
        "llm_fallback_mode": "off",
        "llm_verifier_enabled": True,
        "self_consistency_samples": 1,
        "complex_prompt_enabled": False,
        "relation_variant_expansion": False,
        "max_relation_variants": 0,
        "precision_profile": "balanced",
        "relation_canonicalization_enabled": True,
        "entity_enrichment_enabled": True,
        "grounded_llm_enabled": False,
        "preprocess_enabled": False,
        "preprocess_clause_mode": "off",
        "preprocess_coref_mode": "off",
        "preprocess_integration_mode": "primary_input",
    },
}


def apply_dataset_profile(cfg: PipelineConfig, dataset: str) -> dict[str, object]:
    key = str(dataset or "").strip().lower()
    profile = DATASET_PROFILES.get(key)
    if not profile:
        return {"name": "default", "applied": {}}

    applied: dict[str, object] = {}
    llm = cfg.llm

    if "LLM_PROMPT_VARIANT" not in os.environ:
        llm.prompt_variant = str(profile["prompt_variant"])
        applied["prompt_variant"] = llm.prompt_variant
    if "STRUCTURED_MODE" not in os.environ and "structured_mode" in profile:
        llm.structured_mode = str(profile["structured_mode"])
        applied["structured_mode"] = llm.structured_mode
    if "PRIMARY_EXTRACTOR_BACKEND" not in os.environ and "primary_backend" in profile:
        llm.primary_backend = str(profile["primary_backend"])
        applied["primary_backend"] = llm.primary_backend
    if "AUXILIARY_EXTRACTOR_BACKENDS" not in os.environ and "auxiliary_backends" in profile:
        llm.auxiliary_backends = str(profile["auxiliary_backends"])
        applied["auxiliary_backends"] = llm.auxiliary_backends
    if "CLAUSE_MODE" not in os.environ:
        llm.clause_mode = str(profile["clause_mode"])
        applied["clause_mode"] = llm.clause_mode
    if "LLM_FALLBACK_MODE" not in os.environ and "llm_fallback_mode" in profile:
        llm.llm_fallback_mode = str(profile["llm_fallback_mode"])
        applied["llm_fallback_mode"] = llm.llm_fallback_mode
    if "LLM_VERIFIER_ENABLED" not in os.environ and "llm_verifier_enabled" in profile:
        llm.llm_verifier_enabled = bool(profile["llm_verifier_enabled"])
        applied["llm_verifier_enabled"] = llm.llm_verifier_enabled
    if "LLM_SELF_CONSISTENCY_SAMPLES" not in os.environ:
        llm.self_consistency_samples = int(profile["self_consistency_samples"])
        applied["self_consistency_samples"] = llm.self_consistency_samples
    if "LLM_COMPLEX_PROMPT" not in os.environ:
        llm.complex_prompt_enabled = bool(profile["complex_prompt_enabled"])
        applied["complex_prompt_enabled"] = llm.complex_prompt_enabled
    if "RELATION_VARIANT_EXPANSION" not in os.environ and "relation_variant_expansion" in profile:
        llm.relation_variant_expansion = bool(profile["relation_variant_expansion"])
        applied["relation_variant_expansion"] = llm.relation_variant_expansion
    if "MAX_RELATION_VARIANTS" not in os.environ and "max_relation_variants" in profile:
        llm.max_relation_variants = int(profile["max_relation_variants"])
        applied["max_relation_variants"] = llm.max_relation_variants
    if "PRECISION_PROFILE" not in os.environ and "precision_profile" in profile:
        llm.precision_profile = str(profile["precision_profile"])
        applied["precision_profile"] = llm.precision_profile
    if "MAX_CANDIDATE_KEEP" not in os.environ and "max_candidate_keep" in profile:
        llm.max_candidate_keep = int(profile["max_candidate_keep"])
        applied["max_candidate_keep"] = llm.max_candidate_keep
    if "RELATION_CANONICALIZATION_ENABLED" not in os.environ and "relation_canonicalization_enabled" in profile:
        llm.relation_canonicalization_enabled = bool(profile["relation_canonicalization_enabled"])
        applied["relation_canonicalization_enabled"] = llm.relation_canonicalization_enabled
    if "ENTITY_ENRICHMENT_ENABLED" not in os.environ and "entity_enrichment_enabled" in profile:
        llm.entity_enrichment_enabled = bool(profile["entity_enrichment_enabled"])
        applied["entity_enrichment_enabled"] = llm.entity_enrichment_enabled
    if "GROUNDED_LLM_ENABLED" not in os.environ and "grounded_llm_enabled" in profile:
        llm.grounded_llm_enabled = bool(profile["grounded_llm_enabled"])
        applied["grounded_llm_enabled"] = llm.grounded_llm_enabled
    if "PREPROCESS_ENABLED" not in os.environ and "preprocess_enabled" in profile:
        llm.preprocess_enabled = bool(profile["preprocess_enabled"])
        applied["preprocess_enabled"] = llm.preprocess_enabled
    if "PREPROCESS_CLAUSE_MODE" not in os.environ and "preprocess_clause_mode" in profile:
        llm.preprocess_clause_mode = str(profile["preprocess_clause_mode"])
        applied["preprocess_clause_mode"] = llm.preprocess_clause_mode
    if "PREPROCESS_COREF_MODE" not in os.environ and "preprocess_coref_mode" in profile:
        llm.preprocess_coref_mode = str(profile["preprocess_coref_mode"])
        applied["preprocess_coref_mode"] = llm.preprocess_coref_mode
    if "PREPROCESS_INTEGRATION_MODE" not in os.environ and "preprocess_integration_mode" in profile:
        llm.preprocess_integration_mode = str(profile["preprocess_integration_mode"])
        applied["preprocess_integration_mode"] = llm.preprocess_integration_mode
    if "LLM_CORRECT_REVIEW_ENABLED" not in os.environ and "correct_review_enabled" in profile:
        llm.correct_review_enabled = bool(profile["correct_review_enabled"])
        applied["correct_review_enabled"] = llm.correct_review_enabled

    return {"name": str(profile["name"]), "applied": applied}
