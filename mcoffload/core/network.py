"""Network model between clouds: latency, bandwidth and data-transfer cost."""
from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .entities import Cloud, Task

_EARTH_RADIUS_KM = 6371.0
_FIBER_KM_PER_MS = 200.0  # light in fibre travels ~200 km per ms


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(math.sqrt(a))


class NetworkModel:
    """Round-trip latency and bandwidth between every pair of clouds.

    Args:
        rtt_ms: ``[C, C]`` round-trip times in milliseconds.
        bandwidth_mbps: ``[C, C]`` available bandwidth in megabits per second.
        egress_price_per_gb: ``[C]`` price for data leaving each cloud.
    """

    def __init__(self, rtt_ms: np.ndarray, bandwidth_mbps: np.ndarray,
                 egress_price_per_gb: Sequence[float]) -> None:
        self.rtt_ms = np.asarray(rtt_ms, dtype=np.float64)
        self.bandwidth_mbps = np.asarray(bandwidth_mbps, dtype=np.float64)
        self.egress_price_per_gb = np.asarray(egress_price_per_gb, dtype=np.float64)
        n = self.rtt_ms.shape[0]
        if self.rtt_ms.shape != (n, n) or self.bandwidth_mbps.shape != (n, n):
            raise ValueError("rtt_ms and bandwidth_mbps must both be [C, C]")
        if self.egress_price_per_gb.shape != (n,):
            raise ValueError("egress_price_per_gb must have one entry per cloud")

    @property
    def num_clouds(self) -> int:
        return self.rtt_ms.shape[0]

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_coordinates(cls, clouds: Sequence[Cloud], *, base_rtt_ms: float = 2.0,
                         path_stretch: float = 1.6, intra_rtt_ms: float = 0.5,
                         inter_bandwidth_mbps: float = 1000.0,
                         intra_bandwidth_mbps: float = 10000.0) -> "NetworkModel":
        """Estimate RTT from great-circle distance between cloud regions.

        RTT = base + 2 * distance * stretch / (speed of light in fibre).
        The stretch factor accounts for routes that are longer than the
        great-circle path. This is an *approximation*; for published
        results load measured values with :meth:`from_csv` (e.g. CloudCast,
        or the Azure / Google Cloud inter-region latency tables).
        """
        n = len(clouds)
        rtt = np.zeros((n, n))
        bw = np.full((n, n), inter_bandwidth_mbps, dtype=np.float64)
        for i, a in enumerate(clouds):
            for j, b in enumerate(clouds):
                if i == j:
                    rtt[i, j] = intra_rtt_ms
                    bw[i, j] = intra_bandwidth_mbps
                else:
                    d = _haversine_km(a.latitude, a.longitude, b.latitude, b.longitude)
                    rtt[i, j] = base_rtt_ms + 2.0 * d * path_stretch / _FIBER_KM_PER_MS
        return cls(rtt, bw, [c.egress_price_per_gb for c in clouds])

    @classmethod
    def from_csv(cls, rtt_csv: str, clouds: Sequence[Cloud],
                 bandwidth_csv: Optional[str] = None,
                 default_bandwidth_mbps: float = 1000.0,
                 intra_bandwidth_mbps: float = 10000.0) -> "NetworkModel":
        """Load a measured latency matrix.

        The CSV must be a square table whose row index and column headers
        are the cloud ``name`` values, with RTT in milliseconds, e.g.::

            ,aws-us-east-1,gcp-europe-west1
            aws-us-east-1,0.5,80.2
            gcp-europe-west1,80.9,0.5
        """
        names = [c.name for c in clouds]
        with open(rtt_csv, encoding="utf-8") as f:
            header = f.read(2000)
        if "ESTIMATE" in header:
            warnings.warn(f"{rtt_csv} still holds distance-based ESTIMATES. Replace them with "
                          "measured round-trip times before reporting results.", stacklevel=2)
        table = pd.read_csv(rtt_csv, index_col=0, comment="#")
        known = [n for n in names if n in table.index and n in table.columns]
        missing = [n for n in names if n not in known]
        # Start from distance-based estimates, then overwrite with measured values.
        rtt = cls.from_coordinates(clouds).rtt_ms.copy()
        idx = [names.index(n) for n in known]
        rtt[np.ix_(idx, idx)] = table.loc[known, known].to_numpy(dtype=np.float64)
        if missing:
            warnings.warn(f"{rtt_csv} has no measured RTT for {missing}; their latency is "
                          "ESTIMATED from distance. Add measured rows/columns before reporting "
                          "results for these clouds.", stacklevel=2)
        if bandwidth_csv is not None:
            bw = (pd.read_csv(bandwidth_csv, index_col=0, comment="#")
                  .loc[names, names].to_numpy(np.float64))
        else:
            bw = np.full_like(rtt, default_bandwidth_mbps)
            np.fill_diagonal(bw, intra_bandwidth_mbps)
        return cls(rtt, bw, [c.egress_price_per_gb for c in clouds])

    def to_csv(self, path: str, clouds: Sequence[Cloud], note: str = "") -> None:
        """Write the RTT matrix in the format :meth:`from_csv` reads."""
        names = [c.name for c in clouds]
        with open(path, "w", encoding="utf-8") as f:
            for line in note.splitlines():
                f.write(f"# {line}\n")
            pd.DataFrame(np.round(self.rtt_ms, 1), index=names, columns=names).to_csv(f)

    # ------------------------------------------------------------------ queries
    def transfer_time(self, src: int, dst: int, data_size_mb: float) -> float:
        """Seconds to move ``data_size_mb`` from ``src`` to ``dst`` (one way)."""
        if src == dst:
            return 0.0
        one_way_s = self.rtt_ms[src, dst] / 2000.0
        return one_way_s + data_size_mb * 8.0 / self.bandwidth_mbps[src, dst]

    def egress_cost(self, src: int, dst: int, data_size_mb: float) -> float:
        """Price of moving the data out of ``src`` (zero inside one cloud)."""
        if src == dst:
            return 0.0
        return data_size_mb / 1024.0 * self.egress_price_per_gb[src]

    def task_transfer_time(self, task: Task, dst: int) -> float:
        return self.transfer_time(task.source_cloud, dst, task.data_size_mb)

    def task_egress_cost(self, task: Task, dst: int) -> float:
        return self.egress_cost(task.source_cloud, dst, task.data_size_mb)
