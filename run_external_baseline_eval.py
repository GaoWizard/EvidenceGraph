from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from trusted_kg.config import PipelineConfig, LLMConfig, get_logger
from trusted_kg.datasets import DEFAULT_DATASET_PATHS, load_samples
from trusted_kg.pipeline import TrustedKGPipeline
from trusted_kg.profiles import apply_dataset_profile

logger = get_logger("ExternalBaselineEval")
PROJECT_ROOT = Path(__file__).resolve().parent
TMP_PAPERS_DIR = PROJECT_ROOT / "tmp_papers"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run external KG extraction baselines with KGC replay evaluation.")
    parser.add_argument("--method", choices=["codekg", "edc", "kgfit"], required=True)
    parser.add_argument(
        "--dataset",
        choices=["mini", "webnlg", "kelm", "carb", "oie2016", "re_oie2016", "lsoie", "nyt10", "custom"],
        default="mini",
    )
    parser.add_argument("--dataset-path", default="", help="Optional dataset path for webnlg/custom.")
    parser.add_argument("--max-samples", type=int, default=10, help="Limit evaluation set size.")
    parser.add_argument("--start-index", type=int, default=0, help="Start index for sharded full-dataset runs.")
    parser.add_argument("--output-dir", default="results/external_baselines", help="Output directory.")
    parser.add_argument("--run-name", default="", help="Stable run name used to group sharded outputs.")
    parser.add_argument("--batch-size", type=int, default=4, help="API batch size for CoDe-KG adapter.")
    parser.add_argument(
        "--replay-llm-mode",
        choices=["mock", "api"],
        default="mock",
        help="LLM mode used when KGC replays the external method predictions.",
    )
    parser.add_argument(
        "--edc-fewshot-set",
        choices=["auto", "example", "webnlg", "rebel", "wiki-nre"],
        default="auto",
        help="Few-shot prompt pack to use for EDC.",
    )
    parser.add_argument("--skip-eval", action="store_true", help="Only generate replay file; do not run KGC replay evaluation.")
    return parser.parse_args()


def resolve_dataset_path(dataset: str, dataset_path: str) -> str:
    if dataset_path:
        return dataset_path
    if dataset in {"webnlg", "kelm"}:
        return str(DEFAULT_DATASET_PATHS[dataset])
    return ""


def build_samples(args: argparse.Namespace):
    dataset_path = resolve_dataset_path(args.dataset, args.dataset_path)
    all_samples = load_samples(
        dataset=args.dataset,
        dataset_path=dataset_path,
        max_samples=None,
    )
    start = max(0, int(args.start_index))
    end = None if args.max_samples <= 0 else start + max(0, int(args.max_samples))
    samples = all_samples[start:end]
    return dataset_path, all_samples, samples, start


def _slice_dir_name(*, start_index: int, sample_count: int) -> str:
    end_index = start_index + max(0, int(sample_count))
    return f"slice_{start_index:05d}_{end_index:05d}"


def _humanize_relation(relation: str) -> str:
    return str(relation or "").replace("_", " ").strip()


def _save_replay(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["confidence", "arg1", "rel", "arg2", "text"],
            delimiter="\t",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _evaluate_replay(
    *,
    dataset: str,
    dataset_path: str,
    samples: list,
    replay_path: Path,
    output_dir: Path,
    replay_llm_mode: str,
) -> dict[str, Any]:
    cfg = PipelineConfig(
        dataset=("custom" if dataset == "custom" else dataset),
        dataset_path=dataset_path,
        max_samples=len(samples),
        output_dir=str(output_dir),
    )
    apply_dataset_profile(cfg, cfg.dataset)
    cfg.llm.mode = replay_llm_mode
    cfg.llm.primary_backend = "replay"
    cfg.llm.primary_backend_path = str(replay_path)
    cfg.llm.primary_backend_format = "detie_tabbed"
    cfg.llm.clause_mode = "off"
    cfg.llm.llm_fallback_mode = "off"
    cfg.llm.grounded_llm_enabled = False
    cfg.llm.preprocess_enabled = False
    cfg.ablation.stage1_multigranularity = False
    cfg.ensure_dirs()
    return TrustedKGPipeline(cfg).run(samples)


def _codekg_modules():
    codekg_dir = TMP_PAPERS_DIR / "CoDe-KG_EMNLP_2025" / "CoDe-KG"
    sys.path.insert(0, str(codekg_dir))
    from tokenize_paper import tokens_with_indices, format_pairs
    from coref_stage import build_coref_prompt, parse_coref_output, apply_coref_switch
    from simplify_stage import simplify_sentences_for_class
    from relation_extract_stage import extract_relationships
    return {
        "tokens_with_indices": tokens_with_indices,
        "format_pairs": format_pairs,
        "build_coref_prompt": build_coref_prompt,
        "parse_coref_output": parse_coref_output,
        "apply_coref_switch": apply_coref_switch,
        "simplify_sentences_for_class": simplify_sentences_for_class,
        "extract_relationships": extract_relationships,
    }


class _CompatAPIBatchLLM:
    def __init__(self, cfg: LLMConfig):
        from openai import OpenAI

        kwargs = {"api_key": cfg.api_key}
        if cfg.base_url:
            kwargs["base_url"] = cfg.base_url
        self.client = OpenAI(**kwargs)
        self.model = cfg.model

    def generate_batch(
        self,
        prompts,
        max_new_tokens: int,
        batch_size: int,
        temperature: float,
        top_k: int = 40,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
        return_full_text: bool = False,
    ):
        out = []
        for prompt in prompts:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=min(1600, max(256, int(max_new_tokens))),
            )
            text = (response.choices[0].message.content or "").strip()
            out.append([{"generated_text": text}])
        return out


def _codekg_sentence_type(sentence: str) -> str:
    lowered = str(sentence or "").lower()
    coordination = lowered.count(" and ") + lowered.count(" but ") + lowered.count(" or ")
    subordination = sum(
        1
        for cue in (" which ", " who ", " that ", " because ", " while ", " although ", " since ", " after ", " before ", " when ")
        if cue in lowered
    )
    punctuation = sentence.count(",") + sentence.count(";")
    if coordination > 0 and (subordination > 0 or punctuation >= 2):
        return "Compound-Complex Sentence"
    if subordination > 0 or punctuation >= 2:
        return "Complex Sentence"
    if coordination > 0:
        return "Compound Sentence"
    return "Simple Sentence"


def generate_codekg_replay_rows(samples: list, *, batch_size: int) -> list[dict[str, Any]]:
    modules = _codekg_modules()
    llm = _CompatAPIBatchLLM(LLMConfig())
    replay_rows: list[dict[str, Any]] = []

    for sample in samples:
        tokenized = modules["format_pairs"](modules["tokens_with_indices"](sample.text, keep_punct=True))
        coref_prompt = modules["build_coref_prompt"](tokenized)
        coref_raw = llm.generate_batch(
            prompts=[coref_prompt],
            max_new_tokens=1024,
            batch_size=1,
            temperature=0.2,
            top_k=40,
            top_p=0.9,
            do_sample=False,
            return_full_text=False,
        )[0][0]["generated_text"]
        coref_rows = modules["parse_coref_output"](coref_raw)
        switched = modules["apply_coref_switch"](tokenized, coref_rows)

        from trusted_kg.text_segmenter import TextSegmenter

        sentences = TextSegmenter().split_sentences(switched)
        by_type: dict[str, list[str]] = {
            "Simple Sentence": [],
            "Compound Sentence": [],
            "Complex Sentence": [],
            "Compound-Complex Sentence": [],
        }
        for sentence in sentences:
            by_type[_codekg_sentence_type(sentence)].append(sentence)

        simplified_rows = []
        for sentence_type in ("Compound Sentence", "Complex Sentence", "Compound-Complex Sentence"):
            if by_type[sentence_type]:
                simplified_rows.extend(
                    modules["simplify_sentences_for_class"](
                        llm,
                        sentence_type,
                        by_type[sentence_type],
                        batch_size=batch_size,
                    )
                )

        final_simple_sentences = list(by_type["Simple Sentence"])
        for row in simplified_rows:
            final_simple_sentences.extend(row.get("simplified_sentences") or [])

        rel_rows = modules["extract_relationships"](llm, final_simple_sentences, batch_size=batch_size)
        seen = set()
        for row in rel_rows:
            for triple in row.get("triples", []) or []:
                head = str(triple.get("Entity 1", "")).replace("_", " ").strip()
                relation = str(triple.get("Relationship", "")).strip()
                tail = str(triple.get("Entity 2", "")).replace("_", " ").strip()
                key = (sample.text, head.lower(), relation.lower(), tail.lower())
                if not head or not relation or not tail or key in seen:
                    continue
                seen.add(key)
                confidence = 0.78 if row.get("sentence") in by_type["Simple Sentence"] else 0.74
                replay_rows.append(
                    {
                        "confidence": f"{confidence:.4f}",
                        "arg1": head,
                        "rel": relation,
                        "arg2": tail,
                        "text": sample.text,
                    }
                )
    return replay_rows


def _edc_root() -> Path:
    return TMP_PAPERS_DIR / "edc"


def _edc_prompt_set(dataset: str, requested: str) -> str:
    if requested != "auto":
        return requested
    return "webnlg" if dataset == "webnlg" else "example"


def generate_edc_replay_rows(
    samples: list,
    *,
    dataset: str,
    workspace: Path,
    prompt_set: str,
) -> list[dict[str, Any]]:
    edc_root = _edc_root()
    sys.path.insert(0, str(edc_root))
    from edc.edc_framework import EDC

    cfg = LLMConfig()
    os.environ["OPENAI_KEY"] = cfg.api_key
    os.environ["OPENAI_BASE_URL"] = cfg.base_url

    schema_path = workspace / "schema.csv"
    relations = sorted({relation for sample in samples for _, relation, _ in sample.triples})
    schema_lines = [f"{relation},{_humanize_relation(relation)}" for relation in relations]
    schema_path.write_text("\n".join(schema_lines), encoding="utf-8")

    args = {
        "oie_llm": cfg.model,
        "oie_prompt_template_file_path": str(edc_root / "prompt_templates" / "oie_template.txt"),
        "oie_few_shot_example_file_path": str(edc_root / "few_shot_examples" / prompt_set / "oie_few_shot_examples.txt"),
        "sd_llm": cfg.model,
        "sd_prompt_template_file_path": str(edc_root / "prompt_templates" / "sd_template.txt"),
        "sd_few_shot_example_file_path": str(edc_root / "few_shot_examples" / prompt_set / "sd_few_shot_examples.txt"),
        "sc_llm": cfg.model,
        "sc_embedder": "sentence-transformers/all-MiniLM-L6-v2",
        "sc_prompt_template_file_path": str(edc_root / "prompt_templates" / "sc_template.txt"),
        "sr_adapter_path": None,
        "sr_embedder": "sentence-transformers/all-MiniLM-L6-v2",
        "oie_refine_prompt_template_file_path": str(edc_root / "prompt_templates" / "oie_r_template.txt"),
        "oie_refine_few_shot_example_file_path": str(edc_root / "few_shot_examples" / prompt_set / "oie_few_shot_refine_examples.txt"),
        "ee_llm": cfg.model,
        "ee_prompt_template_file_path": str(edc_root / "prompt_templates" / "ee_template.txt"),
        "ee_few_shot_example_file_path": str(edc_root / "few_shot_examples" / prompt_set / "ee_few_shot_examples.txt"),
        "em_prompt_template_file_path": str(edc_root / "prompt_templates" / "em_template.txt"),
        "target_schema_path": str(schema_path),
        "enrich_schema": False,
        "loglevel": 20,
    }
    edc = EDC(**args)
    output_dir = workspace / "edc_output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    canon_triplets_list = edc.extract_kg([sample.text for sample in samples], str(output_dir), refinement_iterations=0)

    replay_rows: list[dict[str, Any]] = []
    for sample, canon_triplets in zip(samples, canon_triplets_list):
        seen = set()
        for triple in canon_triplets or []:
            if not triple or len(triple) != 3:
                continue
            head = str(triple[0]).replace("_", " ").strip()
            relation = str(triple[1]).strip()
            tail = str(triple[2]).replace("_", " ").strip()
            key = (sample.text, head.lower(), relation.lower(), tail.lower())
            if not head or not relation or not tail or key in seen:
                continue
            seen.add(key)
            replay_rows.append(
                {
                    "confidence": "0.8200",
                    "arg1": head,
                    "rel": relation,
                    "arg2": tail,
                    "text": sample.text,
                }
            )
    return replay_rows


def kgfit_compatibility_report(samples: list) -> dict[str, Any]:
    return {
        "method": "kgfit",
        "applicable": False,
        "reason": (
            "KG-FIT fine-tunes KG embedding models for open-world knowledge completion. "
            "It does not take raw text as input to extract sentence-level triples, so it is not directly comparable "
            "to KGC/OpenIE extraction under the same dataset-and-metric protocol."
        ),
        "sample_count_considered": len(samples),
    }


def main() -> None:
    args = parse_args()
    dataset_path, all_samples, samples, start_index = build_samples(args)
    logger.info(
        "Loaded %s/%s samples for dataset=%s start=%s",
        len(samples),
        len(all_samples),
        args.dataset,
        start_index,
    )
    if not samples:
        raise ValueError(
            f"No samples selected for dataset={args.dataset} start_index={start_index} max_samples={args.max_samples}"
        )

    out_root = Path(args.output_dir) / args.method / args.dataset
    if args.run_name.strip():
        out_root = out_root / args.run_name.strip()
        out_root = out_root / _slice_dir_name(start_index=start_index, sample_count=len(samples))
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.method == "kgfit":
        report = kgfit_compatibility_report(samples)
        report_path = out_root / "kgfit_compatibility.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.method == "codekg":
        replay_rows = generate_codekg_replay_rows(samples, batch_size=max(1, int(args.batch_size)))
    elif args.method == "edc":
        prompt_set = _edc_prompt_set(args.dataset, args.edc_fewshot_set)
        replay_rows = generate_edc_replay_rows(
            samples,
            dataset=args.dataset,
            workspace=out_root,
            prompt_set=prompt_set,
        )
    else:
        raise ValueError(f"Unsupported method: {args.method}")

    replay_path = out_root / f"{args.method}_{args.dataset}_replay.tsv"
    _save_replay(replay_rows, replay_path)
    logger.info("Saved replay rows=%s path=%s", len(replay_rows), replay_path)

    payload: dict[str, Any] = {
        "method": args.method,
        "dataset": args.dataset,
        "dataset_path": dataset_path,
        "run_name": args.run_name.strip(),
        "start_index": start_index,
        "end_index_exclusive": start_index + len(samples),
        "sample_count": len(samples),
        "dataset_total_sample_count": len(all_samples),
        "replay_row_count": len(replay_rows),
        "replay_path": str(replay_path),
    }

    if not args.skip_eval:
        eval_dir = out_root / "kgc_replay_eval"
        result = _evaluate_replay(
            dataset=args.dataset,
            dataset_path=dataset_path,
            samples=samples,
            replay_path=replay_path,
            output_dir=eval_dir,
            replay_llm_mode=args.replay_llm_mode,
        )
        payload["evaluation"] = result
        metrics = result.get("metrics", {}).get("openie", {})
        print(
            json.dumps(
                {
                    "method": args.method,
                    "dataset": args.dataset,
                    "replay_rows": len(replay_rows),
                    "precision": metrics.get("precision", 0.0),
                    "recall": metrics.get("recall", 0.0),
                    "f1": metrics.get("f1", 0.0),
                    "replay_path": str(replay_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    summary_path = out_root / f"{args.method}_{args.dataset}_summary.json"
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.run_name.strip():
        manifest_path = Path(args.output_dir) / args.method / args.dataset / args.run_name.strip() / "latest_slice.json"
        manifest = {
            "updated_at_utc": datetime.utcnow().isoformat() + "Z",
            "method": args.method,
            "dataset": args.dataset,
            "run_name": args.run_name.strip(),
            "latest_slice_dir": str(out_root),
            "latest_summary_path": str(summary_path),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
