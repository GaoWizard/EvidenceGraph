# EvidenceGraph

EvidenceGraph is a Trusted KG pipeline for OpenIE-style triple extraction, multi-evidence scoring, calibration, and KG construction.

The default path is designed to run on a fresh Mac with only Python and Git installed. The small `mini` dataset is embedded in the code, so no dataset download is required for the first smoke test.

## Mac Setup

Use Python 3.10 or newer. Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/GaoWizard/EvidenceGraph.git
cd EvidenceGraph

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the built-in smoke test:

```bash
python main.py --dataset mini --llm-mode mock --output-dir results/smoke
```

This writes run outputs under `results/`, which is intentionally ignored by Git.

## Optional API Mode

The repository does not include API keys. To use an OpenAI-compatible API backend:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_MODEL="your-model"
# Optional, only for compatible non-default endpoints:
export OPENAI_BASE_URL="https://your-compatible-endpoint/v1"

python main.py --dataset mini --llm-mode api --output-dir results/api_smoke
```

Without `OPENAI_API_KEY`, the pipeline falls back to mock/heuristic behavior.

## Benchmark Data

Large datasets are not committed. Download and prepare OpenIE benchmark datasets when needed:

```bash
python download_openie_datasets.py --datasets carb oie2016 re_oie2016 lsoie nyt10
```

Then run, for example:

```bash
python main.py --dataset carb --max-samples 30 --llm-mode mock
```

The script downloads external benchmark sources into `data/openie_benchmarks/`. This can take time and requires network access plus Git.

## Repository Contents

- `main.py`: main CLI entrypoint.
- `trusted_kg/`: current core pipeline implementation. This directory is required by `main.py` and runner scripts.
- `paper/`: paper draft and analysis materials.
- `run_*.py`: benchmark, ablation, QA, and paper-method evaluation runners.
- `download_openie_datasets.py`: benchmark download/preparation helper.

Not committed:

- `tmp_papers/`: temporary external paper implementations.
- `results/`: generated experiment outputs and caches.
- `data/`: downloaded datasets.
- `external_models/`: optional external baseline assets.
- `artifacts/`, `Others/`: local backups and legacy code.

## Notes

Some optional external baseline scripts need assets that are intentionally not included, especially `tmp_papers/` and `external_models/`. The core pipeline and `mini` smoke test do not need them.
