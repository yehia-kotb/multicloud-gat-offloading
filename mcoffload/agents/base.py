"""Common interface for every scheduling policy (learned or heuristic)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict

import numpy as np


class SchedulingPolicy(ABC):
    """Chooses an action for the task waiting in a :class:`MultiCloudOffloadingEnv`."""

    name: str = "policy"

    def reset(self) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def act(self, obs: Dict[str, np.ndarray], env) -> int:
        """Return a VM index, or ``env.reject_action`` to reject."""
