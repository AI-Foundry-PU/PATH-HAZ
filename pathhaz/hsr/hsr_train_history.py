"""HSR / AVL same-train history."""

import bisect
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta

from .hsr_common import HSRTrip, HSRGraph


@dataclass
class TrainEdgeStats:
    """Aggregate statistics of one train on one edge (minutes)."""
    mean_time: float = 0.0
    std_time: float = 0.0
    count: int = 0
    mean_delay: float = 0.0  # vs graph.edge_avg_times[edge_idx]


@dataclass
class TrainHistoryStore:
    """Per-train statistics and chronological logs; queries binary-search the logs by time.

    Logs are lists of (abs_minutes, value) sorted by abs_minutes (minutes since min_date):
    edge_traversal_log[(train, edge)] -> travel time; node_visit_log[node] -> dwell (all trains);
    train_node_visit_log[(train, node)] -> dwell; train_route_log[train] -> total travel time.
    """
    train_edge_stats: Dict[str, Dict[int, TrainEdgeStats]] = field(default_factory=dict)
    train_route_stats: Dict[str, Tuple[float, float, int]] = field(default_factory=dict)
    edge_traversal_log: Dict[Tuple[str, int], List[Tuple[float, float]]] = field(default_factory=dict)
    node_visit_log: Dict[int, List[Tuple[float, float]]] = field(default_factory=dict)
    train_node_visit_log: Dict[Tuple[str, int], List[Tuple[float, float]]] = field(default_factory=dict)
    train_route_log: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)
    train_node_avg_dwell: Dict[Tuple[str, int], float] = field(default_factory=dict)
    node_avg_dwell: Dict[int, float] = field(default_factory=dict)
    min_date: datetime = field(default_factory=lambda: datetime(2019, 1, 1))
    # If True, the station mean dwell over all past visits comes from prefix sums
    fast_node_stats: bool = False
    node_dwell_cumsum: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def enable_fast_node_stats(self) -> None:
        """Precompute per-station prefix sums of dwell (same order as node_visit_log)."""
        self.node_dwell_cumsum = {
            nidx: np.cumsum([e[1] for e in log], dtype=np.float64)
            for nidx, log in self.node_visit_log.items()
        }
        self.fast_node_stats = True

    def _abs_minutes(self, trip_date: datetime, departure_hour: float) -> float:
        """(date, departure_hour) -> minutes since min_date."""
        days = (trip_date - self.min_date).days
        return days * 24 * 60 + departure_hour * 60

    def get_edge_features(self, train_number: str, edge_idx: int,
                          trip_date: datetime, departure_hour: float) -> np.ndarray:
        """[5] features of (train, edge) from traversals strictly before the query time (zeros if none).

        [0] last travel time / 120, [1] (last travel time - past mean) / 30,
        [2] min(days since last traversal, 30) / 30, [3] past mean time / 120, [4] past std / 30.
        """
        feats = np.zeros(5, dtype=np.float32)

        key = (train_number, edge_idx)
        log = self.edge_traversal_log.get(key)
        if log is None:
            return feats

        query_t = self._abs_minutes(trip_date, departure_hour)
        # Rightmost entry < query_t
        idx = bisect.bisect_left(log, (query_t,)) - 1
        if idx < 0:
            return feats

        past_times = np.array([log[j][1] for j in range(idx + 1)])
        mean_time = float(past_times.mean())
        feats[3] = mean_time / 120.0
        feats[4] = (float(past_times.std()) if len(past_times) > 1 else 0.0) / 30.0

        prev_t, prev_tt = log[idx]
        feats[0] = prev_tt / 120.0
        feats[1] = (prev_tt - mean_time) / 30.0
        days_since = (query_t - prev_t) / (24 * 60)
        feats[2] = min(days_since, 30.0) / 30.0

        return feats

    def get_node_features(self, train_number: str, node_idx: int,
                          trip_date: datetime, departure_hour: float) -> np.ndarray:
        """[6] features of (train, station) from visits strictly before the query time (zeros if none).

        [0] this train's last dwell / 30, [1] min(days since, 30) / 30, [2] this train's mean dwell / 30,
        [3] station mean dwell (all trains) / 30, [4] mean of the last 3 dwells (any train) / 30,
        [5] min(visits in the last hour, 20) / 20.
        """
        feats = np.zeros(6, dtype=np.float32)

        query_t = self._abs_minutes(trip_date, departure_hour)

        train_log = self.train_node_visit_log.get((train_number, node_idx))
        if train_log is not None:
            idx = bisect.bisect_left(train_log, (query_t,)) - 1
            if idx >= 0:
                prev_t, prev_dwell = train_log[idx]
                feats[0] = prev_dwell / 30.0
                days_since = (query_t - prev_t) / (24 * 60)
                feats[1] = min(days_since, 30.0) / 30.0

                past_dwells = [train_log[j][1] for j in range(idx + 1)]
                feats[2] = float(np.mean(past_dwells)) / 30.0

        log = self.node_visit_log.get(node_idx)
        if log is not None:
            idx = bisect.bisect_left(log, (query_t,)) - 1

            if idx >= 0:
                if self.fast_node_stats:
                    feats[3] = float(self.node_dwell_cumsum[node_idx][idx] / (idx + 1)) / 30.0
                else:
                    past_dwells_all = [log[j][1] for j in range(idx + 1)]
                    feats[3] = float(np.mean(past_dwells_all)) / 30.0

                start = max(0, idx - 2)
                recent_dwells = [log[j][1] for j in range(start, idx + 1)]
                feats[4] = np.mean(recent_dwells) / 30.0

                one_hour_ago = query_t - 60.0
                count = 0
                j = idx
                while j >= 0 and log[j][0] >= one_hour_ago:
                    count += 1
                    j -= 1
                feats[5] = min(count, 20) / 20.0

        return feats

    def get_past_departure_times(self, train_number: str, trip_date: datetime,
                                 departure_hour: float, limit: int = 5) -> List[Tuple[datetime, float]]:
        """Up to `limit` (date, departure_hour) of this train's departures before the query time, oldest first."""
        log = self.train_route_log.get(train_number)
        if not log:
            return []

        query_t = self._abs_minutes(trip_date, departure_hour)
        idx = bisect.bisect_left(log, (query_t,)) - 1
        if idx < 0:
            return []

        start = max(0, idx - limit + 1)
        results = []
        for j in range(start, idx + 1):
            abs_min = log[j][0]
            days = int(abs_min // (24 * 60))
            remaining_minutes = abs_min - days * 24 * 60
            dep_hour_val = remaining_minutes / 60.0
            dt = self.min_date + timedelta(days=days)
            results.append((dt, dep_hour_val))

        return results

    def get_train_route_features(self, train_number: str,
                                trip_date: datetime = None,
                                departure_hour: float = None) -> np.ndarray:
        """[2] route features: mean total time / 720, std / 120 (zeros if unseen).

        With trip_date and departure_hour, only past trips are used; otherwise all trips.
        """
        feats = np.zeros(2, dtype=np.float32)

        if trip_date is not None and departure_hour is not None:
            log = self.train_route_log.get(train_number)
            if log is not None:
                query_t = self._abs_minutes(trip_date, departure_hour)
                idx = bisect.bisect_left(log, (query_t,)) - 1
                if idx >= 0:
                    past_totals = np.array([log[j][1] for j in range(idx + 1)])
                    feats[0] = float(past_totals.mean()) / 720.0
                    feats[1] = (float(past_totals.std()) if len(past_totals) > 1 else 0.0) / 120.0
        else:
            route_stats = self.train_route_stats.get(train_number)
            if route_stats is not None:
                mean_total, std_total, _ = route_stats
                feats[0] = mean_total / 720.0
                feats[1] = std_total / 120.0
        return feats


def build_train_history(all_trips: List[HSRTrip], graph: HSRGraph,
                        hour_bucket_size: int = 4) -> TrainHistoryStore:
    """Build a TrainHistoryStore from trips sorted by date (all splits).

    Leakage-free because every query only reads log entries before its own time.
    graph.edge_avg_times should come from training trips. hour_bucket_size is unused.
    """
    if not all_trips:
        return TrainHistoryStore()

    min_date = min(t.date for t in all_trips)

    train_edge_times: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    train_route_totals: Dict[str, List[float]] = defaultdict(list)
    train_node_dwells: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    all_node_dwells: Dict[int, List[float]] = defaultdict(list)

    edge_log_raw: Dict[Tuple[str, int], List[Tuple[float, float]]] = defaultdict(list)
    node_log_raw: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    train_node_log_raw: Dict[Tuple[str, int], List[Tuple[float, float]]] = defaultdict(list)
    route_log_raw: Dict[str, List[Tuple[float, float]]] = defaultdict(list)

    # Log entries are stamped with the absolute edge-departure / station-arrival time
    for trip in all_trips:
        abs_dep = (trip.date - min_date).days * 24 * 60 + trip.departure_hour * 60
        travel_times = trip.get_travel_times()
        dwell_times = trip.get_dwell_times()
        tn = trip.train_number

        for i in range(trip.num_edges):
            if i >= len(travel_times):
                break
            src_idx = trip.station_indices[i]
            dst_idx = trip.station_indices[i + 1]
            eidx = graph.get_edge_index(src_idx, dst_idx)
            if eidx < 0:
                continue

            tt = float(travel_times[i])
            train_edge_times[tn][eidx].append(tt)

            edge_dep = abs_dep + float(trip.actual_departures[i])
            edge_log_raw[(tn, eidx)].append((edge_dep, tt))

        for i in range(trip.num_stations):
            nidx = trip.station_indices[i]
            dwell = float(dwell_times[i])
            train_node_dwells[(tn, nidx)].append(dwell)
            all_node_dwells[nidx].append(dwell)

            node_arr = abs_dep + float(trip.actual_arrivals[i])
            node_log_raw[nidx].append((node_arr, dwell))
            train_node_log_raw[(tn, nidx)].append((node_arr, dwell))

        train_route_totals[tn].append(trip.total_travel_time_minutes)
        route_log_raw[tn].append((abs_dep, trip.total_travel_time_minutes))

    train_edge_stats: Dict[str, Dict[int, TrainEdgeStats]] = {}
    for tn, edge_dict in train_edge_times.items():
        stat_dict: Dict[int, TrainEdgeStats] = {}
        for eidx, times in edge_dict.items():
            arr = np.array(times)
            network_avg = float(graph.edge_avg_times[eidx]) if graph.edge_avg_times is not None else 0.0
            stat_dict[eidx] = TrainEdgeStats(
                mean_time=float(arr.mean()),
                std_time=float(arr.std()) if len(arr) > 1 else 0.0,
                count=len(arr),
                mean_delay=float(arr.mean()) - network_avg,
            )
        train_edge_stats[tn] = stat_dict

    train_route_stats: Dict[str, Tuple[float, float, int]] = {}
    for tn, totals in train_route_totals.items():
        arr = np.array(totals)
        train_route_stats[tn] = (
            float(arr.mean()),
            float(arr.std()) if len(arr) > 1 else 0.0,
            len(arr),
        )

    train_node_avg_dwell: Dict[Tuple[str, int], float] = {}
    for key, dwells in train_node_dwells.items():
        train_node_avg_dwell[key] = float(np.mean(dwells))

    node_avg_dwell: Dict[int, float] = {}
    for nidx, dwells in all_node_dwells.items():
        node_avg_dwell[nidx] = float(np.mean(dwells))

    edge_traversal_log = {}
    for key, entries in edge_log_raw.items():
        entries.sort(key=lambda x: x[0])
        edge_traversal_log[key] = entries

    node_visit_log = {}
    for nidx, entries in node_log_raw.items():
        entries.sort(key=lambda x: x[0])
        node_visit_log[nidx] = entries

    train_node_visit_log = {}
    for key, entries in train_node_log_raw.items():
        entries.sort(key=lambda x: x[0])
        train_node_visit_log[key] = entries

    train_route_log = {}
    for tn, entries in route_log_raw.items():
        entries.sort(key=lambda x: x[0])
        train_route_log[tn] = entries

    store = TrainHistoryStore(
        train_edge_stats=train_edge_stats,
        train_route_stats=train_route_stats,
        edge_traversal_log=edge_traversal_log,
        node_visit_log=node_visit_log,
        train_node_visit_log=train_node_visit_log,
        train_route_log=train_route_log,
        train_node_avg_dwell=train_node_avg_dwell,
        node_avg_dwell=node_avg_dwell,
        min_date=min_date,
    )

    n_trains = len(train_edge_times)
    n_edge_combos = sum(len(v) for v in train_edge_stats.values())
    n_edge_log_entries = sum(len(v) for v in edge_traversal_log.values())
    n_node_log_entries = sum(len(v) for v in node_visit_log.values())
    n_train_node_log_entries = sum(len(v) for v in train_node_visit_log.values())
    print(f"[TrainHistory] Built store: {n_trains} trains, "
          f"{n_edge_combos} train-edge combos, "
          f"{n_edge_log_entries} edge log entries, "
          f"{n_node_log_entries} node log entries (all trains), "
          f"{n_train_node_log_entries} node log entries (per train), "
          f"{len(node_avg_dwell)} station dwell stats")

    return store
