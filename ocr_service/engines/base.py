"""What every engine returns. Changing the engine must not change anything above this file."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Word:
    text: str
    confidence: float
    quad: np.ndarray
    source: str = "estimated"  # or "engine"


@dataclass
class Line:
    quad: np.ndarray
    words: list = field(default_factory=list)
    confidence: float = 0.0
    merged_from: int = 1
    style: dict | None = None  # filled in by the service, not by the engine

    @property
    def text(self):
        return " ".join(w.text for w in self.words)


class EngineError(Exception):
    """A remote engine failed."""


class DeadlineExceeded(Exception):
    """The request ran out of time."""
