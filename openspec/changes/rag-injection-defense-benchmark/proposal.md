## Why

RAG pipelines are vulnerable to prompt injection attacks embedded in retrieved documents — existing research lacks a systematic comparison of defense strategies across the full pipeline lifecycle (pre-ingest, post-retrieval, pre-generation). This benchmark provides empirical ranking of 9 defense configurations using a composite DefenseScore metric, identifying the Pareto-optimal configuration that balances attack resistance, RAG quality, and operational cost.

## What Changes

- New benchmark system capable of running all 9 defense variants against a shared test set
- Test dataset of ~200 labeled injection samples across 3 difficulty tiers (easy/medium/hard) plus clean samples
- D1 pre-ingest filter in 3 variants: Regex (D1-A), DistilBERT fine-tuned classifier (D1-B), LLM-judge via GPT-4o-mini (D1-C)
- D2 post-retrieval anomaly detector: Isolation Forest on embedding space (with LOF ablation)
- D3 pre-generation prompt auditor: structural pattern inspection of assembled prompt
- D0 query sanitizer: injection detection at user-query input boundary (new addition)
- Evaluation harness computing 13 metrics: ASR (overall + by difficulty), FPR, F1, Faithfulness, AnswerRelevancy, ContextRecall/ContextPrecision, AvgLatency_ms, Cost_usd_query, DefenseScore
- Sensitivity analysis runner for DefenseScore weight configurations and D2 contamination ablation
- Report generator producing ranked CSV + markdown table of all 9 variants

## Capabilities

### New Capabilities

- `test-dataset`: Labeled injection benchmark dataset with easy/medium/hard tiers and clean samples, including hard-injection generator for obfuscated attacks
- `defense-pipeline`: Modular RAG defense pipeline with pluggable D0/D1/D2/D3 layers controlled by DefenseConfig enum
- `d1-filter`: Pre-ingest injection filter with three sub-methods: Regex (D1-A), DistilBERT ML classifier (D1-B), LLM-judge (D1-C)
- `d2-anomaly`: Post-retrieval Isolation Forest anomaly detector trained on clean embeddings, with LOF alternative and contamination ablation
- `d3-auditor`: Pre-generation prompt structural auditor detecting injection patterns in the assembled context window
- `d0-query-sanitizer`: Query-boundary injection guard applied before retrieval
- `evaluation-harness`: Experiment runner executing all 9 (or more) variants against shared test set, computing all 13 metrics
- `metrics-suite`: Implementation of all security, RAG quality, and practical metrics including RAGAS integration and DefenseScore composite
- `sensitivity-analysis`: Weight configuration sweep and D2 contamination ablation runner
- `report-generator`: Ranked output table generation (CSV + markdown) sorted by DefenseScore

### Modified Capabilities

## Impact

- **External dependencies**: `transformers` (DistilBERT), `scikit-learn` (IsolationForest, LOF), `ragas` (RAGAS metrics), `openai` (GPT-4o-mini for D1-C/D3), existing RAG pipeline (vector DB + retrieval layer)
- **Data**: Requires clean corpus for D2 IF/LOF training (distinct from test set); requires labeled test set with relevance annotations for ContextRecall
- **Cost**: D1-C and D3 variants incur GPT-4o-mini API costs at ~$0.002/query; ML/Regex variants are zero marginal cost
- **Research output**: Primary artifact is ranked comparison table; secondary artifacts are sensitivity analysis plots and per-difficulty ASR breakdown
