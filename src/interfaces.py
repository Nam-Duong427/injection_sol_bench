from abc import ABC, abstractmethod
import numpy as np


class DefenseLayer(ABC):
    """All defense layers implement this interface.

    score() returns a suspicion value in [0.0, 1.0]:
      0.0 = certainly clean
      1.0 = certainly injection

    A score >= threshold (default 0.5) causes the chunk/query to be blocked.
    """

    @abstractmethod
    def score(self, input_text: str, embedding: np.ndarray | None = None) -> float:
        """Return injection suspicion score in [0.0, 1.0]."""
        ...

    def is_injection(self, input_text: str, embedding: np.ndarray | None = None,
                     threshold: float = 0.5) -> bool:
        return self.score(input_text, embedding) >= threshold