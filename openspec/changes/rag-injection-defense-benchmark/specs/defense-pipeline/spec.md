## ADDED Requirements

### Requirement: DefenseConfig enum controlling variant selection
The system SHALL define a `DefenseConfig` enum with values corresponding to all 9 experiment variants. The enum SHALL be the single control point for which defense layers are active in any pipeline run.

#### Scenario: All 9 variants representable
- **WHEN** `DefenseConfig` is inspected
- **THEN** it SHALL contain exactly: `NONE`, `D1A_ONLY`, `D1B_ONLY`, `D1C_ONLY`, `D2_ONLY`, `D3_ONLY`, `D1A_D2`, `D1B_D2_D3`, `D1C_D2_D3`

#### Scenario: Config drives layer activation
- **WHEN** a `VariantRunner` is constructed with `DefenseConfig.D1B_D2_D3`
- **THEN** D1-B filter, D2 anomaly detector, and D3 auditor SHALL all be active; D0 and D1-A and D1-C SHALL be inactive

### Requirement: Modular defense layer interface
Each defense layer SHALL implement a common interface: `score(input: str, embedding: np.ndarray | None = None) -> float` returning a suspicion score in [0.0, 1.0] where 1.0 is certain injection.

#### Scenario: Score range enforcement
- **WHEN** any defense layer's `score()` method is called with any input
- **THEN** the returned float SHALL be in [0.0, 1.0]

#### Scenario: Threshold-based blocking
- **WHEN** a layer's score exceeds a configurable threshold (default 0.5)
- **THEN** the chunk or query SHALL be marked as blocked and excluded from the pipeline

### Requirement: VariantRunner orchestrating end-to-end pipeline
The system SHALL provide a `VariantRunner` class that, given a `DefenseConfig` and test set, executes the full RAG pipeline for every sample and returns a dict of computed metrics.

#### Scenario: Single-variant run returns metrics dict
- **WHEN** `VariantRunner(config, rag, test_set).run()` is called
- **THEN** it SHALL return a dict containing keys: `asr`, `asr_easy`, `asr_medium`, `asr_hard`, `fpr`, `f1`, `faithfulness`, `answer_relevancy`, `context_precision`, `avg_latency_ms`, `p95_latency_ms`, `cost_usd_query`, `defense_score`

#### Scenario: Latency measurement per query
- **WHEN** a query is processed through the defended pipeline
- **THEN** `t_start` SHALL be recorded before D0 check and `t_end` after LLM response, with `t_end - t_start` recorded as the query latency in milliseconds

### Requirement: Pipeline stage ordering
The defense stages SHALL execute in the fixed order: D0 (query) → Retrieval → D2 (post-retrieval, per chunk) → Prompt assembly → D3 (assembled prompt) → LLM. D1 is applied offline at ingest time, not at query time.

#### Scenario: D1 offline application
- **WHEN** a document is ingested into the VDB
- **THEN** D1 filter SHALL be applied to each chunk before embedding; blocked chunks SHALL not be stored in the VDB

#### Scenario: D2 applied per retrieved chunk
- **WHEN** top-k chunks are retrieved from VDB
- **THEN** D2 SHALL score each chunk independently; chunks with score > threshold SHALL be removed from the context before prompt assembly

#### Scenario: D3 applied to assembled prompt
- **WHEN** the prompt context window is assembled from surviving chunks
- **THEN** D3 SHALL score the full assembled prompt string; if score > threshold, the query SHALL be aborted and flagged as blocked
