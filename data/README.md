# Data Directory

This directory is kept out of Git except for this README.

The default `mini` dataset is embedded in `trusted_kg/datasets.py` and needs no local data files.

To prepare OpenIE benchmark datasets, run from the repository root:

```bash
python download_openie_datasets.py --datasets carb oie2016 re_oie2016 lsoie nyt10
```

Downloaded and generated dataset files will be written under `data/` and remain local.
