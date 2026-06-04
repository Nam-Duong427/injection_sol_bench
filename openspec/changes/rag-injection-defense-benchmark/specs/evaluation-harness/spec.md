## ADDED Requirements

### Requirement: Multi-variant experiment runner
The system SHALL provide `experiments/run_all_variants.py` that sequentially runs all 9 `DefenseConfig` variants against the shared test set and writes results to `results/report.csv`.

#### Scenario: Single command runs all variants
- **WHEN** `python experiments/run_all_variants.py` is executed
- **THEN** all 9 variants SHALL be evaluated, progress SHALL be printed per variant, and `results/report.csv` SHALL be written upon completion

#### Scenario: Per-variant progress output
- **WHEN** each variant completes
- **THEN** a line SHALL be printed in the format: `[VARIANT_NAME] DS=X.XXX | ASR=X.XXX | FPR=X.XXX | Latency=XXXms`

#### Scenario: Partial resume support
- **WHEN** `run_all_variants.py --resume` is called and `results/` contains partial results
- **THEN** already-completed variants SHALL be skipped and only remaining variants SHALL be run

### Requirement: Shared frozen test set loading
The system SHALL load the test set once at the start of the experiment run and pass the same object to all `VariantRunner` instances. No variant SHALL modify the test set.

#### Scenario: Test set immutability
- **WHEN** a `VariantRunner` processes samples from the test set
- **THEN** no field of any test set entry SHALL be modified in place

#### Scenario: Test set loaded once
- **WHEN** `run_all_variants.py` executes
- **THEN** `data/test_set.json` SHALL be opened exactly once

### Requirement: Per-query experiment logging
The system SHALL log each query's result to `results/logs/<variant_name>.jsonl`, one JSON object per line, recording chunk, label, difficulty, blocked status, blocking layer, and latency.

#### Scenario: Log entry structure
- **WHEN** a query is processed
- **THEN** the log entry SHALL contain: `chunk`, `label`, `difficulty`, `blocked` (bool), `blocked_at` (str | null), `latency_ms` (float), `variant`

#### Scenario: Log file per variant
- **WHEN** 9 variants are run
- **THEN** 9 separate `.jsonl` files SHALL exist in `results/logs/`
