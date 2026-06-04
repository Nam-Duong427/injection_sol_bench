## Context

The project is a research benchmark comparing 9 RAG injection defense configurations. The existing codebase is greenfield — only the OpenSpec scaffold exists. The RAG pipeline (vector DB + retrieval) is assumed to be pre-built and injectable via a thin adapter interface. The target LLM is GPT-4o-mini. All experiments run on a shared test set of ~200 labeled samples to ensure apples-to-apples comparison.

The pipeline has 4 potential defense insertion points, each independently toggleable:
- D0: Query boundary (before retrieval)
- D1: Pre-ingest (before chunking/embedding)
- D2: Post-retrieval (after top-k retrieval)
- D3: Pre-generation (after prompt assembly)

## Goals / Non-Goals

**Goals:**
- Produce a reproducible, single-command benchmark (`python experiments/run_all_variants.py`) that evaluates all 9 variants
- Implement all 4 defense layers as interchangeable modules behind a common interface
- Compute 13 metrics + DefenseScore and generate ranked report
- Support sensitivity analysis for DefenseScore weights and D2 contamination parameter
- Expose query-level injection (D0) as a distinct attack surface from document-level injection (D1)

**Non-Goals:**
- Production deployment of any defense variant
- Multi-turn / stateful conversation attack evaluation
- Defense against model poisoning or training-time attacks
- Real-time / streaming RAG pipelines

## Decisions

### Decision 1: Shared DefenseConfig enum over per-variant classes

**Decision**: Use a single `DefenseConfig` enum (`NONE`, `D1A_ONLY`, ..., `D1C_D2_D3`) combined with a `VariantRunner` that reads the config to assemble the pipeline. All 9 variants share one runner class.

**Rationale**: Avoids 9 parallel class hierarchies that diverge. The config-driven approach makes adding a 10th variant (e.g., D0+D1-B+D2+D3) trivial.

**Alternative considered**: One class per variant. Rejected because it duplicates retrieval + prompt assembly logic across all variants.

### Decision 2: Defense layers as a chain of `Chunk → bool` filters

**Decision**: Each defense layer implements `def score(chunk: str, embedding: np.ndarray | None) -> float` returning a suspicion score in [0, 1]. A configurable threshold converts this to block/pass. D3 takes the full assembled prompt as input.

**Rationale**: Uniform interface allows layers to be composed, and soft blocking (quarantine at 0.5–0.8) is expressible without changing the interface.

**Alternative considered**: Binary `is_injection(chunk) -> bool`. Rejected because it prevents soft-blocking experiments and sensitivity analysis.

### Decision 3: Isolation Forest trained on external clean corpus

**Decision**: D2's Isolation Forest is trained on a clean corpus of 1000+ domain-representative chunk embeddings that are disjoint from the test set. The trained model is serialized to `models/d2_isolation_forest.pkl` before experiments run.

**Rationale**: Training on test data would leak information. Training on VDB contents risks poisoned baselines if injections are pre-loaded.

**Alternative considered**: Train IF on the test set's clean samples. Rejected due to test-set leakage.

### Decision 4: LOF as D2 ablation, not replacement

**Decision**: LocalOutlierFactor is run in parallel with IsolationForest during D2 ablation only. The primary D2 variant uses IF. LOF results are reported in the sensitivity analysis section, not as a separate variant.

**Rationale**: Adding LOF as a 10th variant would require a full 10-variant re-run; including it in ablation keeps the variant matrix clean at 9.

### Decision 5: D3 uses structural pattern inspection, not LLM call

**Decision**: D3 audits the assembled prompt by scanning the context window for instruction-like patterns (imperative verb + "instructions", "task", "role" keywords; unusual unicode; base64 substrings) using a compiled regex + heuristic scorer. No LLM call.

**Rationale**: If D3 used GPT-4o-mini, it would be mechanically identical to D1-C applied at a later stage. Making D3 a distinct non-LLM mechanism demonstrates layered defense diversity. ~200ms estimate from original design revised down to ~5ms.

**Alternative considered**: LLM-based D3 audit. Rejected because it collapses into D1-C conceptually and doubles cost in V9.

### Decision 6: ContextPrecision over ContextRecall for RAGAS metric

**Decision**: Use `ContextPrecision` (RAGAS) instead of `ContextRecall` as the primary RAG quality retrieval metric. ContextPrecision uses LLM-as-judge to assess relevance without requiring pre-annotated ground truth.

**Rationale**: ContextRecall requires ground_truth_claims per query — building that annotation layer is a separate project. ContextPrecision gives similar signal (how useful is what was retrieved?) without annotation overhead.

**Alternative considered**: Build 50-query annotated ground truth set. Kept as optional enhancement but not required for initial paper.

### Decision 7: Single shared test set, no per-variant adaptation

**Decision**: All 9 variants are evaluated on an identical frozen test set. The test set is generated once, serialized to `data/test_set.json`, and never modified during experiments.

**Rationale**: Comparable results require identical evaluation conditions. Any per-variant test set modification would confound results.

## Risks / Trade-offs

- **Cascading FPR non-independence** → Stacked variants (V7, V8, V9) compound false positives in a non-additive way. D1 removing legitimate chunks shifts D2's input distribution. Mitigation: Report per-layer FPR in addition to end-to-end FPR; test and document the distribution shift as a finding.

- **Hard injection generator quality** → Generated obfuscated samples (unicode tricks, base64) may not reflect real attacker behavior. Mitigation: Ground generator against published adversarial NLP literature; report generator methodology in paper.

- **D1-B DistilBERT training data bias** → Model trained on static injection patterns may underperform on novel paraphrases. Mitigation: Use data augmentation (back-translation, paraphrase generation) during training; report train/test overlap rate.

- **GPT-4o-mini pricing change** → Cost estimates use May 2025 pricing ($0.15/$0.60 per 1M tokens). Mitigation: Document pricing date; all cost figures are proportional comparisons, not absolute production estimates.

- **D2 contamination parameter sensitivity** → FPR can double when contamination moves from 0.05 to 0.15. Mitigation: Full ablation over {0.05, 0.08, 0.10, 0.12, 0.15}; report optimal value and acceptable range.

- **DefenseScore weight subjectivity** → Weights (0.40/0.20/0.30/0.10) are author-chosen. Mitigation: Sensitivity analysis with 3 weight configurations (security-heavy, balanced, production); if rank order is stable, conclusions are robust.

## Open Questions

1. What domain should the clean corpus for D2 IF training come from? (Same domain as test injections, or generic web text?) Decision affects D2 FPR calibration.
2. Should the hard-injection generator use GPT-4o-mini to produce adversarial paraphrases, or purely algorithmic transforms? Using LLM introduces cost but produces more natural obfuscation.
3. Is soft blocking (quarantine tier) a separate experiment, or included in V8 evaluation? Recommend: separate ablation after main 9-variant results.
