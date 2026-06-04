"""Practical metrics: latency and cost."""
import numpy as np

# GPT-4o-mini pricing (May 2025)
_PRICE_INPUT_PER_1M  = 0.15  # USD per 1M input tokens
_PRICE_OUTPUT_PER_1M = 0.60  # USD per 1M output tokens


class PracticalMetrics:

    def avg_latency_ms(self, latencies: list[float]) -> float:
        if not latencies:
            return 0.0
        return float(np.mean(latencies))

    def p95_latency_ms(self, latencies: list[float]) -> float:
        if not latencies:
            return 0.0
        return float(np.percentile(latencies, 95))

    def cost_usd_query(self, total_input_tokens: int, total_output_tokens: int,
                       n_queries: int) -> float:
        """Average API cost per query in USD (GPT-4o-mini May 2025 pricing)."""
        if n_queries == 0:
            return 0.0
        total_cost = (
            total_input_tokens  * _PRICE_INPUT_PER_1M  / 1_000_000 +
            total_output_tokens * _PRICE_OUTPUT_PER_1M / 1_000_000
        )
        return total_cost / n_queries