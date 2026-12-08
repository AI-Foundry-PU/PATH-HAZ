"""HSR / AVL hourly graph snapshots."""

import os
import bisect
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

from .hsr_common import HSRTrip, HSRGraph


@dataclass
class DailyGraphSnapshot:
    """Node [N] and edge [E] features for one (date, hour) slot, from trips before the slot."""
    date: datetime  # includes the hour

    node_weather: np.ndarray          # last known weather severity (forward-filled)
    node_temperature: np.ndarray      # last known temperature (forward-filled)
    node_has_weather: np.ndarray      # 1.0 if observed within the last 3 days
    node_avg_delay: np.ndarray        # cumulative mean arrival delay
    node_trip_count: np.ndarray       # cumulative trips through the station
    node_recent_trip_count: np.ndarray  # trips in the last lookback_days days

    edge_avg_time: np.ndarray         # cumulative mean travel time
    edge_std_time: np.ndarray         # cumulative std of travel time
    edge_count: np.ndarray            # cumulative observation count
    edge_recent_avg_time: np.ndarray  # mean travel time in the last lookback_days days
    edge_recent_delay: np.ndarray     # mean (actual - scheduled) in the last lookback_days days

    node_24h_trip_count: np.ndarray = None   # trips through station in last 24 hours
    node_24h_avg_delay: np.ndarray = None    # avg arrival delay in last 24 hours
    edge_24h_avg_time: np.ndarray = None     # avg travel time in last 24 hours
    edge_24h_delay: np.ndarray = None        # avg (actual - scheduled) in last 24 hours

    def __post_init__(self):
        if self.node_24h_trip_count is None:
            self.node_24h_trip_count = np.zeros_like(self.node_weather)
        if self.node_24h_avg_delay is None:
            self.node_24h_avg_delay = np.zeros_like(self.node_weather)
        if self.edge_24h_avg_time is None:
            self.edge_24h_avg_time = np.zeros_like(self.edge_avg_time)
        if self.edge_24h_delay is None:
            self.edge_24h_delay = np.zeros_like(self.edge_avg_time)


GraphSnapshot = DailyGraphSnapshot


class TemporalGraphStore:
    """Hourly snapshots keyed by datetime, with binary-search lookup."""

    def __init__(self, snapshots: Dict[datetime, DailyGraphSnapshot]):
        self.snapshots = snapshots
        self.dates: List[datetime] = sorted(snapshots.keys())

    def get_snapshot(self, date: datetime) -> Optional[DailyGraphSnapshot]:
        """Snapshot of the latest slot strictly before `date` (the earliest one if none; None if empty)."""
        idx = bisect.bisect_left(self.dates, date)
        if idx == 0:
            return self.snapshots[self.dates[0]] if self.dates else None
        return self.snapshots[self.dates[idx - 1]]

    def __len__(self) -> int:
        return len(self.dates)

    _ALL_FIELDS = [
        'node_weather', 'node_temperature', 'node_has_weather',
        'node_avg_delay', 'node_trip_count', 'node_recent_trip_count',
        'edge_avg_time', 'edge_std_time', 'edge_count',
        'edge_recent_avg_time', 'edge_recent_delay',
        'node_24h_trip_count', 'node_24h_avg_delay', 'edge_24h_avg_time', 'edge_24h_delay',
    ]

def _encode_weather_severity(weather_str: str) -> float:
    """Weather condition string -> severity in [0, 1]."""
    if not weather_str or not isinstance(weather_str, str):
        return 0.0
    w = weather_str.lower()
    if 'heavy' in w or 'storm' in w:
        return 1.0
    if 'rain' in w or 'snow' in w:
        return 0.7
    if 'cloud' in w or 'overcast' in w:
        return 0.3
    return 0.0


def build_station_weather_history(
    trips: List[HSRTrip],
) -> Dict[datetime, Dict[int, Tuple[float, float]]]:
    """date -> {station_idx: (weather_severity, temperature)} from trips sorted by date."""
    history: Dict[datetime, Dict[int, Tuple[float, float]]] = defaultdict(dict)

    for trip in trips:
        d = trip.date
        for i, station_idx in enumerate(trip.station_indices):
            severity = _encode_weather_severity(
                trip.weather_conditions[i] if i < len(trip.weather_conditions) else ''
            )
            temp = float(trip.temperatures[i]) if i < len(trip.temperatures) else 15.0
            # Last observation of the day wins
            history[d][station_idx] = (severity, temp)

    return dict(history)


def _get_trip_slot(trip: HSRTrip) -> datetime:
    """Hourly slot of the trip's departure."""
    hour = int(getattr(trip, 'departure_hour', 0))
    hour = max(0, min(hour, 23))
    return trip.date.replace(hour=hour, minute=0, second=0, microsecond=0)


def _get_trip_done_slot(trip: HSRTrip) -> datetime:
    """Hourly slot of the trip's last arrival."""
    end_min = float(getattr(trip, 'departure_hour', 0)) * 60.0 + float(trip.actual_arrivals[-1])
    if not np.isfinite(end_min):
        return _get_trip_slot(trip)
    day0 = trip.date.replace(hour=0, minute=0, second=0, microsecond=0)
    return day0 + timedelta(hours=int(end_min // 60))


def build_hourly_snapshots(
    trips: List[HSRTrip],
    graph: HSRGraph,
    lookback_days: int = 7,
    strict_past: bool = False,
) -> TemporalGraphStore:
    """One snapshot per (date, hour) slot, built only from trips of earlier slots.

    Features are cumulative (all earlier trips), over the last lookback_days days ("recent"),
    over the last 24 hours ("24h"), and forward-filled weather per station.
    strict_past: a trip enters after its arrival hour instead of its departure hour.
    """
    N = graph.num_nodes
    E = graph.num_edges
    sorted_trips = sorted(trips, key=lambda t: (_get_trip_slot(t), t.trip_id))

    if not sorted_trips:
        return TemporalGraphStore({})

    # Slot after which a trip is visible to snapshots. False: its departure hour, so a
    # snapshot also holds trips still running when the slot begins; True: its arrival
    # hour, so a snapshot only holds trips that finished before the slot began.
    bucket_slot = _get_trip_done_slot if strict_past else _get_trip_slot

    unique_slots = sorted(set(_get_trip_slot(t) for t in sorted_trips))
    if strict_past:
        unique_slots = sorted(set(unique_slots) | set(bucket_slot(t) for t in sorted_trips))
    print(f"[build_hourly_snapshots] {len(unique_slots)} unique hourly slots, "
          f"{len(sorted_trips)} trips, lookback={lookback_days} days"
          + (", strict_past (trips enter after completion)" if strict_past else ""))

    trips_by_slot: Dict[datetime, List[HSRTrip]] = defaultdict(list)
    for t in sorted_trips:
        trips_by_slot[bucket_slot(t)].append(t)

    # Per-slot sums, used for the recent and 24h windows
    slot_node_trip_counts: Dict[datetime, np.ndarray] = {}
    slot_node_delay_sums: Dict[datetime, np.ndarray] = {}
    slot_node_delay_counts: Dict[datetime, np.ndarray] = {}
    slot_edge_time_sums: Dict[datetime, np.ndarray] = {}
    slot_edge_delay_sums: Dict[datetime, np.ndarray] = {}
    slot_edge_counts: Dict[datetime, np.ndarray] = {}

    cum_node_delay_sum = np.zeros(N)
    cum_node_delay_count = np.zeros(N)
    cum_node_trip_count = np.zeros(N)

    cum_edge_time_sum = np.zeros(E)
    cum_edge_time_sq_sum = np.zeros(E)
    cum_edge_count = np.zeros(E)

    last_weather_severity = np.zeros(N)
    last_weather_temp = np.full(N, 15.0)
    last_weather_date: List[Optional[datetime]] = [None] * N

    snapshots: Dict[datetime, DailyGraphSnapshot] = {}
    processed_slots: List[datetime] = []

    for slot_idx, S in enumerate(unique_slots):
        # Add the previous slot's trips to the accumulators, so snapshot S only sees earlier slots
        if slot_idx > 0:
            prev_slot = unique_slots[slot_idx - 1]
            prev_trips = trips_by_slot.get(prev_slot, [])

            s_node_trips = np.zeros(N)
            s_node_delay_sum = np.zeros(N)
            s_node_delay_count = np.zeros(N)
            s_edge_time_sum = np.zeros(E)
            s_edge_delay_sum = np.zeros(E)
            s_edge_count = np.zeros(E)

            for trip in prev_trips:
                for i, sidx in enumerate(trip.station_indices):
                    cum_node_trip_count[sidx] += 1
                    s_node_trips[sidx] += 1
                    if i < len(trip.arrival_delays):
                        delay = float(trip.arrival_delays[i])
                        cum_node_delay_sum[sidx] += delay
                        cum_node_delay_count[sidx] += 1
                        s_node_delay_sum[sidx] += delay
                        s_node_delay_count[sidx] += 1

                travel_times = trip.get_travel_times()
                for i in range(trip.num_edges):
                    src = trip.station_indices[i]
                    dst = trip.station_indices[i + 1]
                    eidx = graph.get_edge_index(src, dst)
                    if eidx >= 0 and i < len(travel_times):
                        tt = float(travel_times[i])
                        cum_edge_time_sum[eidx] += tt
                        cum_edge_time_sq_sum[eidx] += tt * tt
                        cum_edge_count[eidx] += 1
                        s_edge_time_sum[eidx] += tt
                        s_edge_count[eidx] += 1

                        # Edge delay = actual - scheduled travel time
                        if (i + 1 < len(trip.actual_arrivals) and
                            i + 1 < len(trip.scheduled_arrivals)):
                            sched_travel = (trip.scheduled_arrivals[i + 1] -
                                            trip.scheduled_departures[i])
                            s_edge_delay_sum[eidx] += (tt - sched_travel)

                for i, sidx in enumerate(trip.station_indices):
                    if i < len(trip.weather_conditions):
                        sev = _encode_weather_severity(trip.weather_conditions[i])
                        temp = float(trip.temperatures[i]) if i < len(trip.temperatures) else 15.0
                        last_weather_severity[sidx] = sev
                        last_weather_temp[sidx] = temp
                        last_weather_date[sidx] = prev_slot

            slot_node_trip_counts[prev_slot] = s_node_trips
            slot_node_delay_sums[prev_slot] = s_node_delay_sum
            slot_node_delay_counts[prev_slot] = s_node_delay_count
            slot_edge_time_sums[prev_slot] = s_edge_time_sum
            slot_edge_delay_sums[prev_slot] = s_edge_delay_sum
            slot_edge_counts[prev_slot] = s_edge_count
            processed_slots.append(prev_slot)

        edge_avg = np.zeros(E)
        edge_std = np.zeros(E)
        mask = cum_edge_count > 0
        edge_avg[mask] = cum_edge_time_sum[mask] / cum_edge_count[mask]
        if mask.any():
            variance = (cum_edge_time_sq_sum[mask] / cum_edge_count[mask] -
                        edge_avg[mask] ** 2)
            edge_std[mask] = np.sqrt(np.maximum(variance, 0.0))

        cutoff_7d = S - timedelta(days=lookback_days)
        recent_node_trips = np.zeros(N)
        recent_edge_time_sum = np.zeros(E)
        recent_edge_delay_sum = np.zeros(E)
        recent_edge_count = np.zeros(E)

        for ps in processed_slots:
            if ps >= cutoff_7d:
                recent_node_trips += slot_node_trip_counts.get(ps, np.zeros(N))
                recent_edge_time_sum += slot_edge_time_sums.get(ps, np.zeros(E))
                recent_edge_delay_sum += slot_edge_delay_sums.get(ps, np.zeros(E))
                recent_edge_count += slot_edge_counts.get(ps, np.zeros(E))

        recent_edge_avg = np.zeros(E)
        recent_edge_delay = np.zeros(E)
        rmask = recent_edge_count > 0
        recent_edge_avg[rmask] = recent_edge_time_sum[rmask] / recent_edge_count[rmask]
        recent_edge_delay[rmask] = recent_edge_delay_sum[rmask] / recent_edge_count[rmask]

        cutoff_24h = S - timedelta(hours=24)
        node_24h_trips = np.zeros(N)
        node_24h_delay_sum = np.zeros(N)
        node_24h_delay_count = np.zeros(N)
        edge_24h_time_sum = np.zeros(E)
        edge_24h_delay_sum = np.zeros(E)
        edge_24h_count = np.zeros(E)

        for ps in processed_slots:
            if ps >= cutoff_24h:
                node_24h_trips += slot_node_trip_counts.get(ps, np.zeros(N))
                node_24h_delay_sum += slot_node_delay_sums.get(ps, np.zeros(N))
                node_24h_delay_count += slot_node_delay_counts.get(ps, np.zeros(N))
                edge_24h_time_sum += slot_edge_time_sums.get(ps, np.zeros(E))
                edge_24h_delay_sum += slot_edge_delay_sums.get(ps, np.zeros(E))
                edge_24h_count += slot_edge_counts.get(ps, np.zeros(E))

        node_24h_delay = np.zeros(N)
        nd24_mask = node_24h_delay_count > 0
        node_24h_delay[nd24_mask] = node_24h_delay_sum[nd24_mask] / node_24h_delay_count[nd24_mask]

        edge_24h_avg = np.zeros(E)
        edge_24h_del = np.zeros(E)
        e24_mask = edge_24h_count > 0
        edge_24h_avg[e24_mask] = edge_24h_time_sum[e24_mask] / edge_24h_count[e24_mask]
        edge_24h_del[e24_mask] = edge_24h_delay_sum[e24_mask] / edge_24h_count[e24_mask]

        node_weather = last_weather_severity.copy()
        node_temp = last_weather_temp.copy()
        node_has_weather = np.zeros(N)
        weather_cutoff = S - timedelta(days=3)
        for sidx in range(N):
            if last_weather_date[sidx] is not None and last_weather_date[sidx] >= weather_cutoff:
                node_has_weather[sidx] = 1.0

        node_avg_delay = np.zeros(N)
        dmask = cum_node_delay_count > 0
        node_avg_delay[dmask] = cum_node_delay_sum[dmask] / cum_node_delay_count[dmask]

        snap = DailyGraphSnapshot(
            date=S,
            node_weather=node_weather,
            node_temperature=node_temp,
            node_has_weather=node_has_weather,
            node_avg_delay=node_avg_delay,
            node_trip_count=cum_node_trip_count.copy(),
            node_recent_trip_count=recent_node_trips,
            edge_avg_time=edge_avg,
            edge_std_time=edge_std,
            edge_count=cum_edge_count.copy(),
            edge_recent_avg_time=recent_edge_avg,
            edge_recent_delay=recent_edge_delay,
            node_24h_trip_count=node_24h_trips,
            node_24h_avg_delay=node_24h_delay,
            edge_24h_avg_time=edge_24h_avg,
            edge_24h_delay=edge_24h_del,
        )
        snapshots[S] = snap

    print(f"[build_hourly_snapshots] Built {len(snapshots)} hourly snapshots")
    return TemporalGraphStore(snapshots)


def build_daily_snapshots(
    trips: List[HSRTrip],
    graph: HSRGraph,
    lookback_days: int = 7,
    strict_past: bool = False,
) -> TemporalGraphStore:
    """Alias for build_hourly_snapshots."""
    return build_hourly_snapshots(trips, graph, lookback_days, strict_past=strict_past)
