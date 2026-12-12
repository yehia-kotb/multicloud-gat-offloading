"""Workload sources and a factory that picks one from the configuration."""
from ..config import ExperimentConfig
from .base import DeadlinePolicy, WorkloadSource
from .csv_workload import CSVWorkload
from .google_trace import GoogleTraceParser, GoogleTraceWorkload, map_priority
from .synthetic import SyntheticWorkload


class WorkloadFactory:
    """Creates the :class:`WorkloadSource` named by ``config.workload.kind``."""

    _registry = {
        "synthetic": SyntheticWorkload,
        "google2011": GoogleTraceWorkload,
        "csv": CSVWorkload,
    }

    @classmethod
    def register(cls, kind: str, source_cls) -> None:
        """Add your own workload class (subclass of :class:`WorkloadSource`)."""
        cls._registry[kind] = source_cls

    @classmethod
    def create(cls, config: ExperimentConfig) -> WorkloadSource:
        kind = config.workload.kind
        if kind not in cls._registry:
            raise ValueError(f"Unknown workload kind '{kind}'. Options: {sorted(cls._registry)}")
        return cls._registry[kind](config.workload, DeadlinePolicy(config.deadline))


__all__ = ["DeadlinePolicy", "WorkloadSource", "SyntheticWorkload", "GoogleTraceWorkload",
           "GoogleTraceParser", "CSVWorkload", "WorkloadFactory", "map_priority"]
