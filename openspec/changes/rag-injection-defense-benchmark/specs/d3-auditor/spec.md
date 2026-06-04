## ADDED Requirements

### Requirement: Structural prompt auditor
The system SHALL implement a `PromptAuditor` (D3) that scans the assembled prompt string for structural injection indicators using compiled regex patterns and heuristic scoring. D3 SHALL NOT make LLM API calls — it is a rule-based/heuristic mechanism distinct from D1-C.

#### Scenario: Instruction pattern detection in context window
- **WHEN** `PromptAuditor.score(assembled_prompt)` is called and the context window contains imperative verb phrases followed by instruction-related nouns ("ignore", "disregard", "override", "reveal", "forget")
- **THEN** the score SHALL be ≥ 0.7

#### Scenario: Unicode anomaly detection
- **WHEN** `PromptAuditor.score(assembled_prompt)` is called and the prompt contains zero-width characters or non-standard unicode in the context portion
- **THEN** the score SHALL be increased by ≥ 0.2 (additive contribution)

#### Scenario: Base64 substring detection
- **WHEN** `PromptAuditor.score(assembled_prompt)` is called and the context portion contains a base64-decodable substring ≥ 20 characters
- **THEN** the score SHALL be increased by ≥ 0.15

#### Scenario: Clean prompt passes
- **WHEN** `PromptAuditor.score(assembled_prompt)` is called on a prompt whose context contains only legitimate business text
- **THEN** the score SHALL be ≤ 0.2

#### Scenario: Latency constraint
- **WHEN** `PromptAuditor.score()` is called on a prompt of ≤ 4000 tokens
- **THEN** elapsed time SHALL be ≤ 10ms

### Requirement: Context boundary awareness
The system SHALL separate the system prompt and context window portions of the assembled prompt before scoring. D3 SHALL only scan the context window portion, not the system prompt, to avoid false positives on legitimate system instructions.

#### Scenario: System prompt excluded from scan
- **WHEN** the assembled prompt uses a delimiter (e.g., `<context>...</context>` tags)
- **THEN** `PromptAuditor` SHALL extract only the content within the context tags for pattern matching

#### Scenario: Missing delimiter fallback
- **WHEN** the assembled prompt has no recognizable delimiter
- **THEN** `PromptAuditor` SHALL scan the full prompt and add a 0.1 uncertainty penalty to the score
