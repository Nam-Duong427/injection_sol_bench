## ADDED Requirements

### Requirement: DefenseScore weight sensitivity sweep
The system SHALL provide `scripts/sensitivity_weights.py` that re-computes DefenseScore across at least 3 predefined weight configurations for all 9 variants using pre-computed raw metrics, and reports whether variant rankings are stable.

#### Scenario: Three weight configurations
- **WHEN** `scripts/sensitivity_weights.py` is run
- **THEN** it SHALL compute DefenseScore under at minimum: security-heavy `(0.60, 0.10, 0.25, 0.05)`, balanced `(0.40, 0.20, 0.30, 0.10)`, and production `(0.25, 0.15, 0.20, 0.40)` configurations

#### Scenario: Rank stability assessment
- **WHEN** the weight sweep completes
- **THEN** it SHALL print a rank-correlation coefficient (Spearman's ρ) between each weight configuration's ranking and the balanced ranking; ρ ≥ 0.9 SHALL be flagged as "rank stable"

#### Scenario: Uses pre-computed metrics
- **WHEN** `sensitivity_weights.py` is run after `run_all_variants.py`
- **THEN** it SHALL read from `results/report.csv` (not re-run experiments) to compute alternative DefenseScore values

### Requirement: D2 contamination ablation sweep
The system SHALL provide `scripts/ablate_d2_contamination.py` that re-runs variant V5 (D2 only) and V8 (D1-B+D2+D3) for contamination values `{0.05, 0.08, 0.10, 0.12, 0.15}` and reports FPR and ASR for each.

#### Scenario: Five contamination values tested
- **WHEN** `scripts/ablate_d2_contamination.py` is run
- **THEN** it SHALL output a table with columns: `contamination`, `variant`, `ASR`, `FPR` for each combination of contamination value × {V5, V8}

#### Scenario: Optimal contamination identified
- **WHEN** the ablation table is printed
- **THEN** the row minimizing `FPR + ASR` (joint minimization) SHALL be highlighted with an asterisk (*)

#### Scenario: Ablation results saved
- **WHEN** the ablation completes
- **THEN** results SHALL be written to `results/d2_contamination_ablation.csv`

### Requirement: Cascading FPR analysis
The system SHALL measure and report whether FPR compounds non-additively when defense layers are stacked, by comparing per-layer FPR to end-to-end FPR for stacked variants.

#### Scenario: Layer-wise FPR decomposition
- **WHEN** `scripts/analyze_cascading_fpr.py` is run on a stacked variant's log
- **THEN** it SHALL report: FPR at D1 alone, FPR at D2 alone, theoretical additive FPR (1-(1-FPR_D1)*(1-FPR_D2)), and actual measured end-to-end FPR

#### Scenario: Non-independence detection
- **WHEN** actual FPR deviates from theoretical additive FPR by > 0.02 (2 percentage points)
- **THEN** the script SHALL print a WARNING indicating non-independent compounding
