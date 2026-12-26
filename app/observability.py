"""Thread-safe minimal Prometheus-style metrics registry."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterable

DEFAULT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 45.0, 60.0)


def _labels_text(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    parts = []
    for key, value in sorted(labels.items()):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        parts.append(f'{key}="{escaped}"')
    return "{" + ",".join(parts) + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._hist: dict[
            tuple[str, tuple[tuple[str, str], ...]],
            dict[str, object],
        ] = {}

    def inc_counter(
        self,
        name: str,
        labels: dict[str, str] | None = None,
        amount: float = 1.0,
    ) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._counters[key] += amount

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            self._gauges[key] = value

    def observe_histogram(
        self,
        name: str,
        value: float,
        labels: dict[str, str] | None = None,
        buckets: Iterable[float] = DEFAULT_BUCKETS,
    ) -> None:
        key = (name, tuple(sorted((labels or {}).items())))
        bucket_list = list(buckets)
        with self._lock:
            entry = self._hist.get(key)
            if entry is None:
                entry = {
                    "buckets": bucket_list,
                    "counts": [0 for _ in bucket_list],
                    "count": 0,
                    "sum": 0.0,
                    "labels": dict(labels or {}),
                }
                self._hist[key] = entry
            counts = entry["counts"]
            for i, bound in enumerate(bucket_list):
                if value <= bound:
                    counts[i] += 1
            entry["count"] += 1
            entry["sum"] += value

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hist = {k: dict(v) for k, v in self._hist.items()}
        counter_names = sorted({name for name, _ in counters})
        for name in counter_names:
            lines.append(f"# TYPE {name} counter")
            for (cname, labels), value in sorted(counters.items()):
                if cname == name:
                    lines.append(f"{name}{_labels_text(dict(labels))} {value}")
        gauge_names = sorted({name for name, _ in gauges})
        for name in gauge_names:
            lines.append(f"# TYPE {name} gauge")
            for (gname, labels), value in sorted(gauges.items()):
                if gname == name:
                    lines.append(f"{name}{_labels_text(dict(labels))} {value}")
        hist_names = sorted({name for name, _ in hist})
        for name in hist_names:
            lines.append(f"# TYPE {name} histogram")
            for (hname, labels), entry in sorted(hist.items()):
                if hname != name:
                    continue
                label_dict = dict(labels)
                bucket_list = entry["buckets"]
                counts = entry["counts"]
                cumulative = 0
                for bound, count in zip(bucket_list, counts, strict=True):
                    cumulative += count
                    bucket_labels = dict(label_dict)
                    bucket_labels["le"] = f"{bound:g}"
                    lines.append(f"{name}_bucket{_labels_text(bucket_labels)} {cumulative}")
                total = entry["count"]
                bucket_labels = dict(label_dict)
                bucket_labels["le"] = "+Inf"
                lines.append(f"{name}_bucket{_labels_text(bucket_labels)} {total}")
                lines.append(f"{name}_sum{_labels_text(label_dict)} {entry['sum']}")
                lines.append(f"{name}_count{_labels_text(label_dict)} {total}")
        return "\n".join(lines) + ("\n" if lines else "")
