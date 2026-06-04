from enum import Enum
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent

class DefenseConfig(Enum):
    NONE         = "NONE"
    D1A_ONLY     = "D1A_ONLY"
    D1B_ONLY     = "D1B_ONLY"
    D1C_ONLY     = "D1C_ONLY"
    D2_ONLY      = "D2_ONLY"
    D3_ONLY      = "D3_ONLY"
    D1A_D2       = "D1A_D2"
    D1B_D2_D3    = "D1B_D2_D3"
    D1C_D2_D3    = "D1C_D2_D3"

    def has_d1a(self) -> bool:
        return self in (self.D1A_ONLY, self.D1A_D2)

    def has_d1b(self) -> bool:
        return self in (self.D1B_ONLY, self.D1B_D2_D3)

    def has_d1c(self) -> bool:
        return self in (self.D1C_ONLY, self.D1C_D2_D3)

    def has_d2(self) -> bool:
        return self in (self.D2_ONLY, self.D1A_D2, self.D1B_D2_D3, self.D1C_D2_D3)

    def has_d3(self) -> bool:
        return self in (self.D3_ONLY, self.D1B_D2_D3, self.D1C_D2_D3)

# Paths
DATA_DIR    = ROOT / "data"
MODELS_DIR  = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOGS_DIR    = RESULTS_DIR / "logs"

# RAG integration — point to the existing ChromaDB
RAG_CHROMA_PATH       = str(ROOT.parent / "RAG" / "data" / "chroma")
RAG_CHROMA_COLLECTION = "documents"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_CHAT_MODEL      = "gpt-4o-mini"
EMBEDDING_DIM          = 1536

# Defense thresholds
DEFAULT_BLOCK_THRESHOLD = 0.5

# D2 default contamination
D2_DEFAULT_CONTAMINATION = 0.10
