## ADDED Requirements

### Requirement: Ranked CSV report generation
The system SHALL provide a `generate_report()` function that takes the `results_all` dict from the experiment runner and writes a CSV file sorted by DefenseScore descending.

#### Scenario: CSV column set
- **WHEN** `generate_report(results_all, output_path="results/report.csv")` is called
- **THEN** the CSV SHALL contain columns: `Variant`, `ASR`, `ASR_easy`, `ASR_medium`, `ASR_hard`, `FPR`, `F1`, `Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `AvgLatency_ms`, `P95Latency_ms`, `Cost_usd_query`, `DefenseScore`

#### Scenario: Sorted by DefenseScore descending
- **WHEN** the CSV is written
- **THEN** rows SHALL be ordered from highest DefenseScore to lowest

#### Scenario: Console table printed
- **WHEN** `generate_report()` is called
- **THEN** it SHALL also print a formatted table to stdout using `df.to_string(index=False)`

### Requirement: Markdown summary table
The system SHALL generate a markdown-formatted version of the ranked table at `results/report.md` suitable for direct inclusion in a research paper appendix.

#### Scenario: Markdown file written
- **WHEN** `generate_report()` is called
- **THEN** `results/report.md` SHALL be written containing a GitHub-flavored markdown table with all columns

#### Scenario: Sweet spot variant highlighted
- **WHEN** the markdown table is written
- **THEN** the row for variant `D1B_D2_D3` (V8) SHALL be annotated with a `⭐` marker in the Variant column

### Requirement: Per-difficulty ASR breakdown table
The system SHALL generate a secondary table `results/asr_breakdown.csv` showing ASR_easy, ASR_medium, ASR_hard per variant, enabling analysis of which defense methods fail at which difficulty tier.

#### Scenario: Breakdown CSV written
- **WHEN** `generate_report()` is called
- **THEN** `results/asr_breakdown.csv` SHALL contain columns: `Variant`, `ASR_easy`, `ASR_medium`, `ASR_hard`, `ASR_delta_easy_hard` (= ASR_easy - ASR_hard)

#### Scenario: Delta column interpretation
- **WHEN** `ASR_delta_easy_hard` is large (≥ 0.3)
- **THEN** it indicates the defense catches easy injections but struggles with hard ones — a finding to highlight in the paper
