"""HSR / AVL trips and station graph."""

import os
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime, timedelta

DEFAULT_HSR_DATA_DIR = 'data/chinese_hsr'


@dataclass
class HSRTrip:
    """One train on one day; per-station times are minutes from the first actual departure."""
    trip_id: str                        # "{date}_{train_number}"
    date: datetime
    train_number: str                   # e.g. "G1"
    train_direction: str                # "up" or "down"
    station_names: List[str]
    station_indices: List[int]          # station indices in the graph

    scheduled_arrivals: np.ndarray      # [K]
    scheduled_departures: np.ndarray    # [K]
    actual_arrivals: np.ndarray         # [K]
    actual_departures: np.ndarray       # [K]

    arrival_delays: np.ndarray          # [K] actual - scheduled, minutes
    departure_delays: np.ndarray        # [K] actual - scheduled, minutes

    weather_conditions: List[str]       # e.g. ["sunny", "cloudy", ...]
    temperatures: np.ndarray            # [K] Celsius
    wind_conditions: List[str]          # e.g. ["light winds from the S", ...]

    is_holiday: bool = False
    departure_hour: float = 0.0             # hour of day (0-24) of the first departure
    num_stations: int = field(init=False)

    def __post_init__(self):
        self.num_stations = len(self.station_names)

    def get_stage_times(self) -> List[float]:
        """Cumulative stage times (minutes): arrive 0, depart 0, arrive 1, depart 1, ..., arrive K-1."""
        stage_times = []

        for i in range(self.num_stations):
            stage_times.append(float(self.actual_arrivals[i]))
            if i < self.num_stations - 1:
                stage_times.append(float(self.actual_departures[i]))

        return stage_times

    def get_travel_times(self) -> np.ndarray:
        """[K-1] travel times (minutes): arrival at i+1 minus departure from i."""
        if self.num_stations < 2:
            return np.array([])

        travel_times = []
        for i in range(self.num_stations - 1):
            travel = self.actual_arrivals[i + 1] - self.actual_departures[i]
            travel_times.append(travel)

        return np.array(travel_times)

    def get_dwell_times(self) -> np.ndarray:
        """[K] dwell times (minutes) at each station."""
        dwell_times = self.actual_departures - self.actual_arrivals
        return dwell_times

    @property
    def total_travel_time_minutes(self) -> float:
        """Total journey time from first departure to last arrival."""
        return float(self.actual_arrivals[-1] - self.actual_departures[0])

    @property
    def has_monotonic_times(self) -> bool:
        """True if actual times never decrease along the route (dwells and travels both >= 0)."""
        for i in range(self.num_stations):
            if self.actual_departures[i] < self.actual_arrivals[i]:
                return False
            if i < self.num_stations - 1:
                if self.actual_arrivals[i + 1] < self.actual_departures[i]:
                    return False
        return True

    @property
    def num_edges(self) -> int:
        """Number of station-to-station segments in the trip."""
        return self.num_stations - 1


@dataclass
class HSRGraph:
    """HSR network: nodes are stations, directed edges are track segments between adjacent stations."""
    station_names: List[str]
    station_to_idx: Dict[str, int]
    station_coords: np.ndarray          # [N, 2] lat/lng

    edge_list: List[Tuple[int, int]]    # (src_idx, dst_idx)
    edge_distances: np.ndarray          # [E] km
    edge_to_idx: Dict[Tuple[int, int], int]

    # Filled from training trips by compute_edge_statistics
    edge_avg_times: np.ndarray = None   # [E] minutes
    edge_std_times: np.ndarray = None   # [E] minutes
    edge_counts: np.ndarray = None      # [E]

    @property
    def num_nodes(self) -> int:
        return len(self.station_names)

    @property
    def num_edges(self) -> int:
        return len(self.edge_list)

    def get_edge_index(self, src_idx: int, dst_idx: int) -> int:
        """Edge index for a station pair, or -1."""
        return self.edge_to_idx.get((src_idx, dst_idx), -1)

    def build_edge_index_tensor(self) -> np.ndarray:
        """edge_index in COO format [2, E]."""
        if not self.edge_list:
            return np.array([[], []], dtype=np.int64)
        return np.array(self.edge_list, dtype=np.int64).T

    def build_adjacency_list(self) -> Dict[int, List[int]]:
        """Undirected adjacency list from edge_list. Cached after first call."""
        if hasattr(self, '_adjacency_list') and self._adjacency_list is not None:
            return self._adjacency_list
        from collections import defaultdict
        adj = defaultdict(list)
        for src, dst in self.edge_list:
            if dst not in adj[src]:
                adj[src].append(dst)
            if src not in adj[dst]:
                adj[dst].append(src)
        self._adjacency_list = dict(adj)
        return self._adjacency_list


def read_mileage_data(data_dir: str = DEFAULT_HSR_DATA_DIR) -> pd.DataFrame:
    """Columns: from_station, to_station, mileage, train_direction."""
    mileage_path = os.path.join(data_dir, 'adjacent_stations_mileage.csv')
    df = pd.read_csv(mileage_path)
    return df


def read_station_coordinates(data_dir: str = DEFAULT_HSR_DATA_DIR) -> Dict[str, List[float]]:
    """Station name -> [lat, lng]; empty if the cache file is missing."""
    coords_path = os.path.join(data_dir, 'station_coordinates_cache.json')
    if os.path.exists(coords_path):
        with open(coords_path, 'r') as f:
            return json.load(f)
    return {}


def build_hsr_graph(data_dir: str = DEFAULT_HSR_DATA_DIR) -> HSRGraph:
    """Build the station graph from mileage and coordinate data."""
    mileage_df = read_mileage_data(data_dir)

    all_stations = set(mileage_df['from_station'].unique()) | set(mileage_df['to_station'].unique())
    station_names = sorted(list(all_stations))
    station_to_idx = {name: idx for idx, name in enumerate(station_names)}

    coords_dict = read_station_coordinates(data_dir)

    station_coords = np.zeros((len(station_names), 2))
    for name, idx in station_to_idx.items():
        if name in coords_dict:
            station_coords[idx] = coords_dict[name]

    edge_list = []
    edge_distances = []
    edge_to_idx = {}

    for _, row in mileage_df.iterrows():
        src_name = row['from_station']
        dst_name = row['to_station']
        distance = row['mileage']

        src_idx = station_to_idx[src_name]
        dst_idx = station_to_idx[dst_name]

        edge_key = (src_idx, dst_idx)
        if edge_key not in edge_to_idx:
            edge_to_idx[edge_key] = len(edge_list)
            edge_list.append(edge_key)
            edge_distances.append(distance)

    return HSRGraph(
        station_names=station_names,
        station_to_idx=station_to_idx,
        station_coords=station_coords,
        edge_list=edge_list,
        edge_distances=np.array(edge_distances),
        edge_to_idx=edge_to_idx,
    )


def read_operation_data(data_dir: str = DEFAULT_HSR_DATA_DIR) -> pd.DataFrame:
    """Read train_operation_data.csv; '----' times (origin/terminus) become NA."""
    operation_path = os.path.join(data_dir, 'train_operation_data.csv')
    df = pd.read_csv(operation_path)

    for col in ['scheduled_arrival_time', 'scheduled_departure_time',
                'actual_arrival_time', 'actual_departure_time']:
        df[col] = df[col].replace('----', pd.NA)

    return df


def _parse_time_to_minutes(time_str: str, reference_time: str = None) -> float:
    """HH:MM[:SS] -> minutes from midnight (NaN if missing). reference_time is unused."""
    if pd.isna(time_str) or time_str == '----':
        return np.nan

    try:
        parts = time_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2]) if len(parts) > 2 else 0

        total_minutes = hours * 60 + minutes + seconds / 60.0
        return total_minutes
    except (ValueError, AttributeError):
        return np.nan


def extract_trips(operation_df: pd.DataFrame, graph: HSRGraph) -> List[HSRTrip]:
    """Group operation rows by (date, train_number) into HSRTrip objects."""
    trips = []

    grouped = operation_df.groupby(['date', 'train_number'])

    for (date_str, train_number), group in grouped:
        group = group.sort_values('station_order')

        date = datetime.strptime(date_str, '%Y-%m-%d')

        station_names = group['station_name'].tolist()
        station_indices = [graph.station_to_idx.get(s, 0) for s in station_names]

        train_direction = group['train_direction'].iloc[0]

        scheduled_arrivals = []
        scheduled_departures = []
        actual_arrivals = []
        actual_departures = []

        first_departure = None

        for idx, row in group.iterrows():
            sched_arr = _parse_time_to_minutes(row['scheduled_arrival_time'])
            sched_dep = _parse_time_to_minutes(row['scheduled_departure_time'])
            act_arr = _parse_time_to_minutes(row['actual_arrival_time'])
            act_dep = _parse_time_to_minutes(row['actual_departure_time'])

            # Origin has no arrival, terminus no departure: use the other time
            if pd.isna(sched_arr):
                sched_arr = sched_dep
            if pd.isna(act_arr):
                act_arr = act_dep

            if pd.isna(sched_dep):
                sched_dep = sched_arr
            if pd.isna(act_dep):
                act_dep = act_arr

            if first_departure is None:
                first_departure = act_dep

            scheduled_arrivals.append(sched_arr)
            scheduled_departures.append(sched_dep)
            actual_arrivals.append(act_arr)
            actual_departures.append(act_dep)

        scheduled_arrivals = np.array(scheduled_arrivals)
        scheduled_departures = np.array(scheduled_departures)
        actual_arrivals = np.array(actual_arrivals)
        actual_departures = np.array(actual_departures)

        # Day rollover: a drop of more than 60 min means the trip passed midnight
        for arr in [scheduled_arrivals, scheduled_departures, actual_arrivals, actual_departures]:
            for i in range(1, len(arr)):
                if arr[i] < arr[i-1] - 60:
                    arr[i:] += 24 * 60

        base_time = actual_departures[0]
        scheduled_arrivals -= base_time
        scheduled_departures -= base_time
        actual_arrivals -= base_time
        actual_departures -= base_time

        arrival_delays = np.array(group['arrival_delay'].tolist())
        departure_delays = np.array(group['departure_delay'].tolist())

        weather_conditions = group['weather'].tolist()
        temperatures = np.array(group['temperature'].tolist())
        wind_conditions = group['wind'].tolist()

        is_holiday = group['major_holiday'].iloc[0]

        departure_hour = (first_departure % (24 * 60)) / 60.0

        trip = HSRTrip(
            trip_id=f"{date_str}_{train_number}",
            date=date,
            train_number=train_number,
            train_direction=train_direction,
            station_names=station_names,
            station_indices=station_indices,
            scheduled_arrivals=scheduled_arrivals,
            scheduled_departures=scheduled_departures,
            actual_arrivals=actual_arrivals,
            actual_departures=actual_departures,
            arrival_delays=arrival_delays,
            departure_delays=departure_delays,
            weather_conditions=weather_conditions,
            temperatures=temperatures,
            wind_conditions=wind_conditions,
            is_holiday=bool(is_holiday),
            departure_hour=departure_hour,
        )

        trips.append(trip)

    return trips


def read_hsr_data(data_dir: str = DEFAULT_HSR_DATA_DIR) -> Tuple[List[HSRTrip], HSRGraph]:
    """Load (trips, graph) for the dataset in data_dir."""
    # Parsed (trips, graph) are cached on disk, keyed by the operation CSV's size and mtime.
    import pickle
    op_path = os.path.join(data_dir, 'train_operation_data.csv')
    st = os.stat(op_path)
    cache_path = os.path.join(data_dir, f'trips_graph_cache_{st.st_size}_{int(st.st_mtime)}.pkl')
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                result = pickle.load(f)
            print(f"[read_hsr_data] Loaded cached trips/graph from {cache_path}")
            return result
        except Exception as e:
            print(f"[read_hsr_data] Cache load failed ({e}); re-parsing")

    graph = build_hsr_graph(data_dir)

    operation_df = read_operation_data(data_dir)
    trips = extract_trips(operation_df, graph)

    try:
        with open(cache_path, 'wb') as f:
            pickle.dump((trips, graph), f)
        print(f"[read_hsr_data] Cached trips/graph to {cache_path}")
    except OSError as e:
        print(f"[read_hsr_data] Cache write skipped: {e}")

    return trips, graph


def compute_edge_statistics(trips: List[HSRTrip], graph: HSRGraph) -> HSRGraph:
    """Set graph.edge_avg_times / edge_std_times / edge_counts from the given trips (in place)."""
    edge_times = {i: [] for i in range(graph.num_edges)}

    for trip in trips:
        travel_times = trip.get_travel_times()

        for i in range(trip.num_edges):
            src_idx = trip.station_indices[i]
            dst_idx = trip.station_indices[i + 1]
            edge_idx = graph.get_edge_index(src_idx, dst_idx)

            if edge_idx >= 0 and i < len(travel_times):
                edge_times[edge_idx].append(travel_times[i])

    avg_times = np.zeros(graph.num_edges)
    std_times = np.zeros(graph.num_edges)
    counts = np.zeros(graph.num_edges)

    for edge_idx, times in edge_times.items():
        if times:
            avg_times[edge_idx] = np.mean(times)
            std_times[edge_idx] = np.std(times) if len(times) > 1 else 0.0
            counts[edge_idx] = len(times)

    graph.edge_avg_times = avg_times
    graph.edge_std_times = std_times
    graph.edge_counts = counts

    return graph


def compute_statistics(trips: List[HSRTrip]) -> Dict[str, Any]:
    """Summary statistics of total travel time, stations per trip and arrival delay."""
    if not trips:
        return {}

    travel_times = [t.total_travel_time_minutes for t in trips]
    num_stations = [t.num_stations for t in trips]
    all_delays = []
    for t in trips:
        all_delays.extend(t.arrival_delays.tolist())

    return {
        'travel_time_mean': np.mean(travel_times),
        'travel_time_std': np.std(travel_times),
        'num_stations_mean': np.mean(num_stations),
        'num_stations_std': np.std(num_stations),
        'delay_mean': np.mean(all_delays) if all_delays else 0.0,
        'delay_std': np.std(all_delays) if all_delays else 0.0,
        'num_trips': len(trips),
        'travel_time_min': np.min(travel_times),
        'travel_time_max': np.max(travel_times),
    }


def generate_subroutes(
    trip: HSRTrip,
    min_stations: int = 3,
    max_stations: int = 10,
    stride: Optional[int] = None,
) -> List[HSRTrip]:
    """Split a trip longer than max_stations into windows of max_stations stations.

    stride=None gives non-overlapping windows; a tail shorter than min_stations is merged
    into the previous window. Returns [trip] if it is short enough.
    """
    if trip.num_stations <= max_stations:
        return [trip]

    if stride is None:
        stride = max_stations

    K = trip.num_stations
    subroutes: List[HSRTrip] = []
    chunk_idx = 0
    start = 0

    while start < K:
        end = min(start + max_stations, K)

        # Tail too short: redo the last window so that it extends to the end
        if end - start < min_stations:
            if subroutes:
                last_start = start - stride if chunk_idx > 0 else 0
                if last_start < 0:
                    last_start = 0
                subroutes.pop()
                sub = _make_subroute(trip, last_start, end, chunk_idx - 1)
                if sub is not None:
                    subroutes.append(sub)
            break

        sub = _make_subroute(trip, start, end, chunk_idx)
        if sub is not None:
            subroutes.append(sub)

        chunk_idx += 1
        start += stride

        # Fewer than min_stations left: merge them into the previous window (a single station is dropped)
        if start < K and K - start < min_stations:
            sub = _make_subroute(trip, start, K, chunk_idx)
            if sub is not None and sub.num_stations >= min_stations:
                subroutes.append(sub)
            elif sub is not None and subroutes:
                subroutes.pop()
                merged = _make_subroute(trip, start - stride, K, chunk_idx - 1)
                if merged is not None:
                    subroutes.append(merged)
            break

    if not subroutes:
        return [trip]

    return subroutes


def _make_subroute(
    trip: HSRTrip,
    start: int,
    end: int,
    chunk_idx: int,
) -> Optional[HSRTrip]:
    """Sub-route HSRTrip from stations[start:end], re-baselined so its first departure is 0."""
    if end <= start or end - start < 2:
        return None

    s = slice(start, end)
    station_names = trip.station_names[s]
    station_indices = trip.station_indices[s]

    sched_arr = trip.scheduled_arrivals[s].copy()
    sched_dep = trip.scheduled_departures[s].copy()
    act_arr = trip.actual_arrivals[s].copy()
    act_dep = trip.actual_departures[s].copy()

    base_time = act_dep[0]
    sched_arr -= base_time
    sched_dep -= base_time
    act_arr -= base_time
    act_dep -= base_time

    arr_delays = trip.arrival_delays[s].copy()
    dep_delays = trip.departure_delays[s].copy()

    weather = trip.weather_conditions[start:end]
    temps = trip.temperatures[s].copy()
    wind = trip.wind_conditions[start:end]

    # base_time is relative to the parent trip's first departure
    abs_dep_minutes = trip.departure_hour * 60.0 + float(base_time)
    new_dep_hour = (abs_dep_minutes % (24 * 60)) / 60.0

    sub = HSRTrip(
        trip_id=f"{trip.trip_id}_sub{chunk_idx}",
        date=trip.date,
        train_number=trip.train_number,
        train_direction=trip.train_direction,
        station_names=station_names,
        station_indices=station_indices,
        scheduled_arrivals=sched_arr,
        scheduled_departures=sched_dep,
        actual_arrivals=act_arr,
        actual_departures=act_dep,
        arrival_delays=arr_delays,
        departure_delays=dep_delays,
        weather_conditions=weather,
        temperatures=temps,
        wind_conditions=wind,
        is_holiday=trip.is_holiday,
        departure_hour=new_dep_hour,
    )
    return sub
