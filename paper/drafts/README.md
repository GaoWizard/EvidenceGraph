# Trusted KG Pipeline (Part 1)

本项目已重构为你定义的 Part 1 主干：

```
原始文本
  -> Stage1 多粒度抽取 (Rule / LLM / Clause)
  -> Stage2 多证据评分 (统一 EvidenceVector)
  -> Stage3 置信度校准 + 风险控制 (accept/correct/abstain/reject)
  -> Stage4 输出清洗
  -> 结构化 KG
```

## 快速运行

```bash
py -3 main.py --dataset mini --llm-mode mock
py -3 main.py --dataset webnlg --max-samples 100 --llm-mode mock
py -3 main.py --dataset custom --dataset-path path/to/data.jsonl --llm-mode api
```

## 下载并适配基准数据集

```bash
py -3 download_openie_datasets.py --datasets carb oie2016 re_oie2016 lsoie nyt10 --force-prepare
```

统一格式输出在：

- `data/openie_benchmarks/unified/carb_test.jsonl`
- `data/openie_benchmarks/unified/oie2016.jsonl`
- `data/openie_benchmarks/unified/re_oie2016.jsonl`
- `data/openie_benchmarks/unified/lsoie_wiki_test.jsonl`
- `data/openie_benchmarks/unified/nyt10_test.jsonl`

每条为：

```json
{"sample_id":"carb-1","text":"...","triples":[["head","relation","tail"]]}
```

## 跨数据集批量评测（约50样本/集）

```bash
py -3 run_cross_dataset_eval.py --datasets carb oie2016 re_oie2016 lsoie nyt10 webnlg --sample-size 50 --llm-mode mock
```

脚本会做 relation-diversity 采样，尽量覆盖更多关系类型。
输出：
- `results/cross_eval_summary_*.json`
- `results/cross_eval_<dataset>_*.json`

输出：
- `results/trusted_kg_report_*.json`：整体指标与配置
- `results/trusted_kg_samples_*.jsonl`：样本级三元组/证据向量/决策

## 数据格式（custom）

`json` 或 `jsonl`，每条记录：

```json
{
  "sample_id": "id-1",
  "text": "Steve Jobs founded Apple in 1976.",
  "triples": [["Steve Jobs", "founder_of", "Apple"]]
}
```

## 评测指标（按任务要求）

- OpenIE：Precision / Recall / F1
- 置信度：AUC-PR / ECE
- KG质量：Hits@1/3/10 / MRR

## 新架构代码

- `trusted_kg/openie_stage.py`：Stage1 三路抽取 + 互补统计
- `trusted_kg/evidence.py`：Stage2 统一 EvidenceVector + 可学习聚合器
- `trusted_kg/calibration.py`：Stage3 不确定性分解 + Platt/Isotonic + 风险控制
- `trusted_kg/kg_builder.py`：图一致性与冲突检测
- `trusted_kg/pipeline.py`：端到端编排
