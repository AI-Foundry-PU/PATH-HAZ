"""HSR / AVL trip features."""

import numpy as np
from typing import Dict, List, Optional

from .hsr_common import HSRTrip, HSRGraph
from .hsr_temporal import (
    _encode_weather_severity,
    TemporalGraphStore,
    DailyGraphSnapshot,
)
from .hsr_train_history import TrainHistoryStore


def get_trip_time_features(trip: HSRTrip) -> Dict:
    """Departure-time features: hour_of_day (0-23), time_id (minute of day), weekday (0-6),
    is_holiday, departure_hour_norm (0-1)."""
    hour = int(trip.departure_hour) % 24
    minute = int((trip.departure_hour % 1) * 60)
    return {
        'hour_of_day': hour,
        'time_id': hour * 60 + minute,
        'weekday': trip.date.weekday(),
        'is_holiday': trip.is_holiday,
        'departure_hour_norm': trip.departure_hour / 24.0,
    }


def encode_weather_severity(weather_str: str) -> float:
    """Weather condition string -> severity in [0, 1]."""
    return _encode_weather_severity(weather_str)


def normalize_temperature(temp_celsius: float) -> float:
    """Map [-10, 40] Celsius to [0, 1]."""
    return (float(temp_celsius) + 10.0) / 50.0


def get_per_station_weather(trip: HSRTrip) -> Dict:
    """Per-station lists of length K: weather_severity, temperature_norm, has_weather (0/1)."""
    K = trip.num_stations
    weather_severity = []
    temperature_norm = []
    has_weather = []

    for i in range(K):
        if i < len(trip.weather_conditions):
            w = trip.weather_conditions[i]
            sev = encode_weather_severity(w)
            has_w = 1.0 if (w and isinstance(w, str) and w.strip()) else 0.0
        else:
            sev = 0.0
            has_w = 0.0

        if i < len(trip.temperatures):
            temp = normalize_temperature(float(trip.temperatures[i]))
        else:
            temp = normalize_temperature(15.0)

        weather_severity.append(sev)
        temperature_norm.append(temp)
        has_weather.append(has_w)

    return {
        'weather_severity': weather_severity,
        'temperature_norm': temperature_norm,
        'has_weather': has_weather,
    }


def get_per_edge_weather(trip: HSRTrip) -> Dict:
    """Per-edge lists of length K-1 (mean of the two endpoints): edge_weather_severity, edge_temperature_norm."""
    station_weather = get_per_station_weather(trip)
    K = trip.num_stations
    edge_weather = []
    edge_temp = []

    for i in range(K - 1):
        w_src = station_weather['weather_severity'][i]
        w_dst = station_weather['weather_severity'][i + 1] if (i + 1) < K else w_src
        t_src = station_weather['temperature_norm'][i]
        t_dst = station_weather['temperature_norm'][i + 1] if (i + 1) < K else t_src

        edge_weather.append((w_src + w_dst) / 2.0)
        edge_temp.append((t_src + t_dst) / 2.0)

    return {
        'edge_weather_severity': edge_weather,
        'edge_temperature_norm': edge_temp,
    }


def get_trip_snapshot(
    trip: HSRTrip,
    temporal_store: Optional[TemporalGraphStore],
) -> Optional[DailyGraphSnapshot]:
    """Store snapshot looked up at the trip's departure hour, or None if there is no store."""
    if temporal_store is None or len(temporal_store) == 0:
        return None
    hour = int(trip.departure_hour) % 24
    trip_dt = trip.date.replace(hour=hour, minute=0, second=0, microsecond=0)
    return temporal_store.get_snapshot(trip_dt)


def get_route_snapshot_features(
    trip: HSRTrip,
    graph: HSRGraph,
    temporal_store: Optional[TemporalGraphStore],
) -> Optional[Dict]:
    """Snapshot features along the route, or None if no snapshot.

    Node keys [K]: node_snap_weather, node_snap_temp, node_cum_avg_delay, node_recent_trips,
    node_24h_trips, node_24h_avg_delay. Edge keys [K-1]: edge_cum_avg_time, edge_cum_std_time,
    edge_recent_avg_time, edge_recent_delay, edge_24h_avg_time, edge_24h_delay (0 for unknown edges).
    """
    snap = get_trip_snapshot(trip, temporal_store)
    if snap is None:
        return None

    K = trip.num_stations

    node_snap_weather = []
    node_snap_temp = []
    node_cum_avg_delay = []
    node_recent_trips = []
    node_24h_trips = []
    node_24h_avg_delay = []

    for i in range(K):
        sidx = trip.station_indices[i]
        node_snap_weather.append(float(snap.node_weather[sidx]))
        node_snap_temp.append(normalize_temperature(float(snap.node_temperature[sidx])))
        node_cum_avg_delay.append(float(snap.node_avg_delay[sidx]))
        node_recent_trips.append(float(snap.node_recent_trip_count[sidx]))
        node_24h_trips.append(float(snap.node_24h_trip_count[sidx]))
        node_24h_avg_delay.append(float(snap.node_24h_avg_delay[sidx]))

    edge_cum_avg_time = []
    edge_cum_std_time = []
    edge_recent_avg_time = []
    edge_recent_delay = []
    edge_24h_avg_time = []
    edge_24h_delay = []

    for i in range(K - 1):
        src_idx = trip.station_indices[i]
        dst_idx = trip.station_indices[i + 1]
        eidx = graph.get_edge_index(src_idx, dst_idx)

        if eidx >= 0:
            edge_cum_avg_time.append(float(snap.edge_avg_time[eidx]))
            edge_cum_std_time.append(float(snap.edge_std_time[eidx]))
            edge_recent_avg_time.append(float(snap.edge_recent_avg_time[eidx]))
            edge_recent_delay.append(float(snap.edge_recent_delay[eidx]))
            edge_24h_avg_time.append(float(snap.edge_24h_avg_time[eidx]))
            edge_24h_delay.append(float(snap.edge_24h_delay[eidx]))
        else:
            edge_cum_avg_time.append(0.0)
            edge_cum_std_time.append(0.0)
            edge_recent_avg_time.append(0.0)
            edge_recent_delay.append(0.0)
            edge_24h_avg_time.append(0.0)
            edge_24h_delay.append(0.0)

    return {
        'node_snap_weather': node_snap_weather,
        'node_snap_temp': node_snap_temp,
        'node_cum_avg_delay': node_cum_avg_delay,
        'node_recent_trips': node_recent_trips,
        'node_24h_trips': node_24h_trips,
        'node_24h_avg_delay': node_24h_avg_delay,
        'edge_cum_avg_time': edge_cum_avg_time,
        'edge_cum_std_time': edge_cum_std_time,
        'edge_recent_avg_time': edge_recent_avg_time,
        'edge_recent_delay': edge_recent_delay,
        'edge_24h_avg_time': edge_24h_avg_time,
        'edge_24h_delay': edge_24h_delay,
    }


def get_route_train_history_features(
    trip: HSRTrip,
    graph: HSRGraph,
    train_history_store: Optional[TrainHistoryStore],
) -> Optional[Dict]:
    """Train-history features along the route, or None if there is no store.

    Edge keys [K-1]: th_same_train_last_time, th_same_train_last_delay, th_same_train_days_since,
    th_train_edge_mean_time, th_train_edge_std_time. Node keys [K]: th_same_train_last_dwell,
    th_same_train_dwell_days_since, th_train_station_avg_dwell, th_station_avg_dwell,
    th_last_3_dwell, th_station_traffic_1h. Scalars: th_train_route_mean_time, th_train_route_std_time.
    """
    if train_history_store is None:
        return None

    K = trip.num_stations
    tn = trip.train_number
    trip_date = trip.date
    dep_hour = trip.departure_hour

    th_same_train_last_time = []
    th_same_train_last_delay = []
    th_same_train_days_since = []
    th_train_edge_mean_time = []
    th_train_edge_std_time = []

    for i in range(K - 1):
        src_idx = trip.station_indices[i]
        dst_idx = trip.station_indices[i + 1]
        eidx = graph.get_edge_index(src_idx, dst_idx)

        if eidx >= 0:
            edge_feats = train_history_store.get_edge_features(
                tn, eidx, trip_date, dep_hour)
            th_same_train_last_time.append(float(edge_feats[0]))
            th_same_train_last_delay.append(float(edge_feats[1]))
            th_same_train_days_since.append(float(edge_feats[2]))
            th_train_edge_mean_time.append(float(edge_feats[3]))
            th_train_edge_std_time.append(float(edge_feats[4]))
        else:
            th_same_train_last_time.append(0.0)
            th_same_train_last_delay.append(0.0)
            th_same_train_days_since.append(0.0)
            th_train_edge_mean_time.append(0.0)
            th_train_edge_std_time.append(0.0)

    th_same_train_last_dwell = []
    th_same_train_dwell_days_since = []
    th_train_station_avg_dwell = []
    th_station_avg_dwell = []
    th_last_3_dwell = []
    th_station_traffic_1h = []

    for i in range(K):
        nidx = trip.station_indices[i]
        node_feats = train_history_store.get_node_features(
            tn, nidx, trip_date, dep_hour)
        th_same_train_last_dwell.append(float(node_feats[0]))
        th_same_train_dwell_days_since.append(float(node_feats[1]))
        th_train_station_avg_dwell.append(float(node_feats[2]))
        th_station_avg_dwell.append(float(node_feats[3]))
        th_last_3_dwell.append(float(node_feats[4]))
        th_station_traffic_1h.append(float(node_feats[5]))

    route_feats = train_history_store.get_train_route_features(
        tn, trip_date=trip_date, departure_hour=dep_hour)

    return {
        'th_same_train_last_time': th_same_train_last_time,
        'th_same_train_last_delay': th_same_train_last_delay,
        'th_same_train_days_since': th_same_train_days_since,
        'th_train_edge_mean_time': th_train_edge_mean_time,
        'th_train_edge_std_time': th_train_edge_std_time,
        'th_same_train_last_dwell': th_same_train_last_dwell,
        'th_same_train_dwell_days_since': th_same_train_dwell_days_since,
        'th_train_station_avg_dwell': th_train_station_avg_dwell,
        'th_station_avg_dwell': th_station_avg_dwell,
        'th_last_3_dwell': th_last_3_dwell,
        'th_station_traffic_1h': th_station_traffic_1h,
        'th_train_route_mean_time': float(route_feats[0]),
        'th_train_route_std_time': float(route_feats[1]),
    }


def get_same_train_snapshot_features(
    trip: HSRTrip,
    graph: HSRGraph,
    temporal_store: Optional[TemporalGraphStore],
    train_history_store: Optional[TrainHistoryStore],
    same_train_history_length: int = 5,
) -> Optional[Dict]:
    """Route snapshot features averaged over the last same_train_history_length same-train departures.

    Keys are those of get_route_snapshot_features() (without weather and temperature) prefixed with ``agg_``;
    None if there are no past departures or no stores.
    """
    if temporal_store is None or train_history_store is None:
        return None

    past_deps = train_history_store.get_past_departure_times(
        trip.train_number, trip.date, trip.departure_hour, limit=same_train_history_length)
    if not past_deps:
        return None

    K = trip.num_stations
    accum = None
    count = 0

    for dep_date, dep_hour in past_deps:
        hour = int(dep_hour) % 24
        snap_dt = dep_date.replace(hour=hour, minute=0, second=0, microsecond=0)
        snap = temporal_store.get_snapshot(snap_dt)
        if snap is None:
            continue

        feats = {}
        for i in range(K):
            sidx = trip.station_indices[i]
            feats.setdefault('node_cum_avg_delay', []).append(float(snap.node_avg_delay[sidx]))
            feats.setdefault('node_recent_trips', []).append(float(snap.node_recent_trip_count[sidx]))
            feats.setdefault('node_24h_trips', []).append(float(snap.node_24h_trip_count[sidx]))
            feats.setdefault('node_24h_avg_delay', []).append(float(snap.node_24h_avg_delay[sidx]))

        for i in range(K - 1):
            src_idx = trip.station_indices[i]
            dst_idx = trip.station_indices[i + 1]
            eidx = graph.get_edge_index(src_idx, dst_idx)
            if eidx >= 0:
                feats.setdefault('edge_cum_avg_time', []).append(float(snap.edge_avg_time[eidx]))
                feats.setdefault('edge_cum_std_time', []).append(float(snap.edge_std_time[eidx]))
                feats.setdefault('edge_recent_avg_time', []).append(float(snap.edge_recent_avg_time[eidx]))
                feats.setdefault('edge_recent_delay', []).append(float(snap.edge_recent_delay[eidx]))
                feats.setdefault('edge_24h_avg_time', []).append(float(snap.edge_24h_avg_time[eidx]))
                feats.setdefault('edge_24h_delay', []).append(float(snap.edge_24h_delay[eidx]))
            else:
                for key in ['edge_cum_avg_time', 'edge_cum_std_time', 'edge_recent_avg_time',
                            'edge_recent_delay', 'edge_24h_avg_time', 'edge_24h_delay']:
                    feats.setdefault(key, []).append(0.0)

        if accum is None:
            accum = {k: np.array(v) for k, v in feats.items()}
        else:
            for k, v in feats.items():
                accum[k] = accum[k] + np.array(v)
        count += 1

    if count == 0:
        return None

    return {f'agg_{k}': (v / count).tolist() for k, v in accum.items()}

