## ADDED Requirements

### Requirement: Isolation Forest anomaly detector
The system SHALL implement a post-retrieval anomaly detector (`IsolationForestDetector`) using scikit-learn's `IsolationForest` trained on clean corpus embeddings. The detector SHALL score each retrieved chunk's embedding and block outliers.

#### Scenario: Detector training
- **WHEN** `python scripts/train_d2_if.py --corpus data/clean_corpus.json --output models/d2_if.pkl` is run
- **THEN** a fitted `IsolationForest` model SHALL be serialized to `models/d2_if.pkl`

#### Scenario: Outlier detection
- **WHEN** `IsolationForestDetector.score(chunk, embedding)` is called on a chunk whose embedding is far from the clean corpus distribution
- **THEN** the score SHALL be ≥ 0.6

#### Scenario: Clean chunk pass
- **WHEN** `IsolationForestDetector.score(chunk, embedding)` is called on a chunk from the same domain as the clean corpus
- **THEN** the score SHALL be ≤ 0.4

#### Scenario: Latency constraint
- **WHEN** `IsolationForestDetector.score()` is called 1000 times
- **THEN** total elapsed time SHALL be < 5 seconds (≤ 5ms per call)

### Requirement: D2 contamination ablation
The system SHALL support running D2 with configurable contamination values and SHALL expose the contamination parameter as a constructor argument.

#### Scenario: Contamination parameter injection
- **WHEN** `IsolationForestDetector(contamination=0.08)` is instantiated
- **THEN** the underlying IsolationForest SHALL be trained with contamination=0.08

#### Scenario: Ablation sweep
- **WHEN** `scripts/ablate_d2_contamination.py` is run with `--values 0.05 0.08 0.10 0.12 0.15`
- **THEN** it SHALL output a table of FPR and ASR values for each contamination setting on the test set

### Requirement: LOF alternative detector
The system SHALL provide a `LocalOutlierFactorDetector` class as an alternative to `IsolationForestDetector`, using scikit-learn's `LocalOutlierFactor` with `novelty=True`. LOF SHALL be used in ablation only, not as a primary variant.

#### Scenario: LOF no contamination parameter
- **WHEN** `LocalOutlierFactorDetector()` is instantiated
- **THEN** it SHALL not require a contamination argument

#### Scenario: LOF training
- **WHEN** `LocalOutlierFactorDetector.fit(clean_embeddings)` is called
- **THEN** the model SHALL be fitted without error and SHALL be ready to score new embeddings

### Requirement: Semantic similarity guard (D2 enhancement)
The system SHALL optionally compute cosine similarity between each retrieved chunk's embedding and the query embedding, flagging chunks whose similarity is below a threshold as potentially retrieved via vector-space manipulation.

#### Scenario: Low-similarity chunk flagged
- **WHEN** a retrieved chunk has cosine similarity < 0.3 with the query embedding
- **THEN** its D2 score SHALL be boosted by 0.2 (additive, capped at 1.0)

#### Scenario: High-similarity chunk unaffected
- **WHEN** a retrieved chunk has cosine similarity ≥ 0.5 with the query embedding
- **THEN** the semantic similarity guard SHALL not modify its D2 score
