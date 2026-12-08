"""HSR / AVL train / validation / test splits."""

import os
import json
import hashlib
import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, List, Any, Optional
from datetime import datetime

from .hsr_common import (
    HSRTrip,
    HSRGraph,
    read_hsr_data,
    compute_statistics,
    compute_edge_statistics,
    generate_subroutes,
    DEFAULT_HSR_DATA_DIR,
)
from .hsr_feature_utils import (
    get_trip_time_features,
    get_per_station_weather,
    get_per_edge_weather,
    get_route_snapshot_features,
    get_route_train_history_features,
)


@dataclass
class HSRSplitConfig:
    """Configuration for HSR/AVL data splits."""

    data_dir: str = DEFAULT_HSR_DATA_DIR

    min_stations: int = 0           # 0 = no filter
    max_stations: int = 10          # 10 stations = 9 hops
    min_travel_time_minutes: float = 10.0
    max_travel_time_minutes: float = 720.0

    train_ratio: float = 0.7
    val_ratio: float = 0.15         # test gets the remaining dates

    max_total_trips: Optional[int] = None  # if set, random sample (seeded) before splitting

    enable_subroutes: bool = False
    subroute_min_stations: int = 3
    subroute_stride: Optional[int] = None  # None = non-overlapping windows

    build_temporal_snapshots: bool = True
    temporal_lookback_days: int = 7       # window of the "recent" snapshot features
    history_length: int = 24              # number of past hourly snapshots

    build_train_history: bool = False
    train_history_hour_bucket_size: int = 4

    use_route_graph: bool = False

    # k-hop subgraph around the route + snapshots at past same-train departures
    subgraph_hops: int = 2
    same_train_history_length: int = 5    # L past same-train departures

    # CSV with columns trip_id,service_id: each trip's train_number is replaced by its
    # service id before any history is built, so "same train" means "same scheduled service".
    service_id_file: Optional[str] = None
    # 'sample': same-train history from the trips left after the max_total_trips cap;
    # 'all': from every filtered trip. Lookups are strictly before departure in both cases.
    train_history_scope: str = 'sample'
    # False: a trip enters the hourly snapshots after its departure hour;
    # True: after its arrival hour, so no snapshot holds a trip still running.
    snapshot_strict_past: bool = False
    calendar_features: bool = False       # append day-of-week features to order_features
    standardize_features: bool = False    # z-score node/edge/order features with training-split statistics

    seed: int = 42

    def get_cache_key(self) -> str:
        """Hash of the config fields."""
        d = asdict(self)
        # Options in _LATE_OPTION_DEFAULTS are left out of the key while at their default
        for k, default in _LATE_OPTION_DEFAULTS.items():
            if d.get(k) == default:
                d.pop(k)
        config_str = json.dumps(d, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:12]


_LATE_OPTION_DEFAULTS = {
    'service_id_file': None,
    'train_history_scope': 'sample',
    'snapshot_strict_past': False,
    'calendar_features': False,
    'standardize_features': False,
}


def _apply_service_ids(trips: List[HSRTrip], path: str) -> None:
    """Replace each trip's train_number by its service id (trip_id is kept)."""
    import csv
    with open(path, newline='') as f:
        mapping = {row['trip_id']: row['service_id'] for row in csv.DictReader(f)}
    missing = [t.trip_id for t in trips if t.trip_id not in mapping]
    if missing:
        raise ValueError(f"[HSR Splits] {len(missing)} of {len(trips)} trips have no "
                         f"service id in {path} (first: {missing[0]})")
    for t in trips:
        t.train_number = mapping[t.trip_id]
    print(f"[HSR Splits] Applied service ids from {path}: "
          f"{len(set(t.train_number for t in trips))} services for {len(trips)} trips")


_splits_cache: Dict[str, Dict[str, Any]] = {}


def get_hsr_splits(config: HSRSplitConfig = None) -> Dict[str, Any]:
    """Load, filter and split trips by date (same splits for every model; cached per config).

    Returns a dict with 'train', 'val', 'test' (List[HSRTrip]), 'graph' (edge statistics from
    training trips), 'config', 'stats', 'cache_key', and optionally 'temporal_store' and
    'train_history_store'.
    """
    global _splits_cache

    if config is None:
        config = HSRSplitConfig()

    cache_key = config.get_cache_key()

    if cache_key in _splits_cache:
        return _splits_cache[cache_key]

    print(f"[HSR Splits] Loading data from {config.data_dir}...")

    # Relative paths are resolved against the repository root
    if not os.path.isabs(config.data_dir):
        current_dir = os.path.dirname(__file__)
        project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
        data_dir = os.path.join(project_root, config.data_dir)
    else:
        data_dir = config.data_dir

    trips, graph = read_hsr_data(data_dir)
    print(f"[HSR Splits] Loaded {len(trips)} trips, {graph.num_nodes} stations")

    if config.train_history_scope not in ('sample', 'all'):
        raise ValueError(f"train_history_scope must be 'sample' or 'all', got {config.train_history_scope!r}")
    if config.service_id_file:
        sid_path = config.service_id_file
        if not os.path.isabs(sid_path):
            sid_path = os.path.join(os.path.abspath(
                os.path.join(os.path.dirname(__file__), '..', '..')), sid_path)
        if not os.path.exists(sid_path):
            alt = os.path.join(data_dir, os.path.basename(sid_path))
            if os.path.exists(alt):
                sid_path = alt
        _apply_service_ids(trips, sid_path)

    filtered_trips = []
    n_monotonicity_rejected = 0
    for trip in trips:
        # With sub-routes enabled, long trips are kept here and split below
        if trip.num_stations < config.min_stations:
            continue
        if not config.enable_subroutes and trip.num_stations > config.max_stations:
            continue

        travel_time = trip.total_travel_time_minutes
        if travel_time < config.min_travel_time_minutes:
            continue
        if not config.enable_subroutes and travel_time > config.max_travel_time_minutes:
            continue

        if not trip.has_monotonic_times:
            n_monotonicity_rejected += 1
            continue

        filtered_trips.append(trip)

    print(f"[HSR Splits] Filtered to {len(filtered_trips)} trips "
          f"(rejected {n_monotonicity_rejected} with non-monotonic times)")

    # Sub-routes are generated before the date split, so they inherit their parent's date
    if config.enable_subroutes:
        expanded = []
        for trip in filtered_trips:
            subs = generate_subroutes(
                trip,
                min_stations=config.subroute_min_stations,
                max_stations=config.max_stations,
                stride=config.subroute_stride,
            )
            for sub in subs:
                tt = sub.total_travel_time_minutes
                if tt < config.min_travel_time_minutes:
                    continue
                if tt > config.max_travel_time_minutes:
                    continue
                expanded.append(sub)
        print(f"[HSR Splits] Sub-route expansion: {len(filtered_trips)} -> {len(expanded)} trips")
        filtered_trips = expanded

    # Before the max_total_trips cap (used when train_history_scope='all')
    all_filtered_trips = filtered_trips

    if config.max_total_trips is not None and len(filtered_trips) > config.max_total_trips:
        rng = np.random.default_rng(config.seed)
        indices = rng.choice(len(filtered_trips), size=config.max_total_trips, replace=False)
        filtered_trips = [filtered_trips[i] for i in sorted(indices)]
        print(f"[HSR Splits] Limited to {len(filtered_trips)} trips (max_total_trips={config.max_total_trips})")

    # Chronological split: the first train_ratio of dates train, the next val_ratio validate, the rest test
    filtered_trips.sort(key=lambda t: t.date)

    dates = sorted(set(t.date for t in filtered_trips))
    n_dates = len(dates)

    train_date_idx = int(n_dates * config.train_ratio)
    val_date_idx = int(n_dates * (config.train_ratio + config.val_ratio))

    train_dates = set(dates[:train_date_idx])
    val_dates = set(dates[train_date_idx:val_date_idx])
    test_dates = set(dates[val_date_idx:])

    train_trips = [t for t in filtered_trips if t.date in train_dates]
    val_trips = [t for t in filtered_trips if t.date in val_dates]
    test_trips = [t for t in filtered_trips if t.date in test_dates]

    rng = np.random.default_rng(config.seed)
    rng.shuffle(train_trips)
    rng.shuffle(val_trips)
    rng.shuffle(test_trips)

    print(f"[HSR Splits] Train: {len(train_trips)}, Val: {len(val_trips)}, Test: {len(test_trips)}")

    # Edge statistics from training trips only
    graph = compute_edge_statistics(train_trips, graph)

    stats = compute_statistics(train_trips)
    stats['num_train'] = len(train_trips)
    stats['num_val'] = len(val_trips)
    stats['num_test'] = len(test_trips)
    stats['num_nodes'] = graph.num_nodes
    stats['num_edges'] = graph.num_edges

    _check_split_distributions(train_trips, val_trips, test_trips)

    result = {
        'train': train_trips,
        'val': val_trips,
        'test': test_trips,
        'graph': graph,
        'config': config,
        'stats': stats,
        'cache_key': cache_key,
    }

    if config.build_temporal_snapshots:
        from .hsr_temporal import build_daily_snapshots
        # Snapshots use all trips (not only the filtered ones) for weather/edge coverage
        all_trips_sorted = sorted(trips, key=lambda t: t.date)
        temporal_store = build_daily_snapshots(
            all_trips_sorted, graph, config.temporal_lookback_days,
            strict_past=config.snapshot_strict_past
        )
        result['temporal_store'] = temporal_store

    # Train history uses trips from all splits; lookups only return records from before
    # each trip's departure, so val/test trips see no future data.
    if config.build_train_history:
        from .hsr_train_history import build_train_history
        history_src = all_filtered_trips if config.train_history_scope == 'all' else filtered_trips
        all_filtered_sorted = sorted(history_src, key=lambda t: t.date)
        result['train_history_store'] = build_train_history(
            all_filtered_sorted, graph, config.train_history_hour_bucket_size)
        if config.train_history_scope == 'all':
            # Station logs are longer with scope 'all': running means from prefix sums
            result['train_history_store'].enable_fast_node_stats()

    check_all_feature_distributions(result, verbose=True)

    _splits_cache[cache_key] = result

    return result


def _check_split_distributions(
    train: List[HSRTrip],
    val: List[HSRTrip],
    test: List[HSRTrip],
):
    """Print num_stations / travel_time / departure_hour per split; warn on mean shift or KS p < 0.01."""
    splits_data = {'Train': train, 'Val': val, 'Test': test}

    extractors = {
        'num_stations': lambda trips: [t.num_stations for t in trips],
        'travel_time': lambda trips: [t.total_travel_time_minutes for t in trips],
        'departure_hour': lambda trips: [t.departure_hour for t in trips],
    }

    print("[HSR Splits] Distribution check:")
    header = f"  {'Metric':<16} | {'Train':>20} | {'Val':>20} | {'Test':>20}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for metric_name, extractor in extractors.items():
        parts = []
        values_per_split = {}
        for split_name, trips in splits_data.items():
            vals = extractor(trips)
            if vals:
                m, s = np.mean(vals), np.std(vals)
                parts.append(f"{m:7.1f} +/- {s:5.1f}")
                values_per_split[split_name] = np.array(vals)
            else:
                parts.append(f"{'N/A':>20}")

        print(f"  {metric_name:<16} | {parts[0]:>20} | {parts[1]:>20} | {parts[2]:>20}")

        if 'Train' in values_per_split and 'Test' in values_per_split:
            train_mean = np.mean(values_per_split['Train'])
            train_std = np.std(values_per_split['Train'])
            test_mean = np.mean(values_per_split['Test'])
            if train_std > 0 and abs(test_mean - train_mean) > 2.0 * train_std:
                print(f"  Warning: {metric_name} test mean deviates >{2*train_std:.1f} from train mean")

    try:
        from scipy.stats import ks_2samp
        for metric_name, extractor in extractors.items():
            train_vals = np.array(extractor(train))
            test_vals = np.array(extractor(test))
            if len(train_vals) > 0 and len(test_vals) > 0:
                stat, p_value = ks_2samp(train_vals, test_vals)
                if p_value < 0.01:
                    print(f"  Warning: train and test {metric_name} differ "
                          f"(KS stat={stat:.3f}, p={p_value:.4f})")
    except ImportError:
        pass


def _extract_trip_features(
    trip: HSRTrip,
    graph: HSRGraph,
    temporal_store,
    train_history_store,
) -> Dict[str, float]:
    """Feature scalars for one trip (route means for per-node/per-edge features)."""
    feats: Dict[str, float] = {}

    feats['num_stations'] = float(trip.num_stations)
    feats['total_travel_time'] = trip.total_travel_time_minutes
    feats['departure_hour'] = trip.departure_hour

    time_f = get_trip_time_features(trip)
    feats['weekday'] = float(time_f['weekday'])
    feats['is_holiday'] = float(time_f['is_holiday'])
    feats['train_type'] = 1.0 if trip.train_direction == 'up' else 0.0

    sw = get_per_station_weather(trip)
    feats['weather_severity'] = float(np.mean(sw['weather_severity']))
    feats['temperature_norm'] = float(np.mean(sw['temperature_norm']))
    feats['has_weather'] = float(np.mean(sw['has_weather']))

    ew = get_per_edge_weather(trip)
    if ew['edge_weather_severity']:
        feats['edge_weather_severity'] = float(np.mean(ew['edge_weather_severity']))
        feats['edge_temperature_norm'] = float(np.mean(ew['edge_temperature_norm']))
    else:
        feats['edge_weather_severity'] = 0.0
        feats['edge_temperature_norm'] = 0.0

    snap_f = get_route_snapshot_features(trip, graph, temporal_store)
    if snap_f is not None:
        for key in ['node_snap_weather', 'node_snap_temp', 'node_cum_avg_delay',
                     'node_recent_trips', 'node_24h_trips', 'node_24h_avg_delay']:
            vals = snap_f[key]
            feats[key] = float(np.mean(vals)) if vals else 0.0
        for key in ['edge_cum_avg_time', 'edge_cum_std_time', 'edge_recent_avg_time',
                     'edge_recent_delay', 'edge_24h_avg_time', 'edge_24h_delay']:
            vals = snap_f[key]
            feats[key] = float(np.mean(vals)) if vals else 0.0
        feats['snapshot_%nonzero'] = float(np.mean([
            1.0 if snap_f['node_cum_avg_delay'][i] != 0.0 else 0.0
            for i in range(len(snap_f['node_cum_avg_delay']))
        ])) * 100.0 if snap_f['node_cum_avg_delay'] else 0.0

    th_f = get_route_train_history_features(trip, graph, train_history_store)
    if th_f is not None:
        for key in ['th_same_train_last_time', 'th_same_train_last_delay',
                     'th_same_train_days_since', 'th_train_edge_mean_time',
                     'th_train_edge_std_time']:
            vals = th_f[key]
            feats[key] = float(np.mean(vals)) if vals else 0.0
        for key in ['th_same_train_last_dwell', 'th_same_train_dwell_days_since',
                     'th_train_station_avg_dwell', 'th_station_avg_dwell',
                     'th_last_3_dwell', 'th_station_traffic_1h']:
            vals = th_f[key]
            feats[key] = float(np.mean(vals)) if vals else 0.0
        feats['th_train_route_mean_time'] = th_f['th_train_route_mean_time']
        feats['th_train_route_std_time'] = th_f['th_train_route_std_time']
        # Coverage: % of route edges / nodes with a nonzero history value
        edge_nz = [1.0 if v != 0.0 else 0.0 for v in th_f['th_same_train_last_time']]
        feats['TH_edge_%nonzero'] = float(np.mean(edge_nz)) * 100.0 if edge_nz else 0.0
        node_nz = [1.0 if v != 0.0 else 0.0 for v in th_f['th_same_train_last_dwell']]
        feats['TH_node_%nonzero'] = float(np.mean(node_nz)) * 100.0 if node_nz else 0.0

    return feats


def check_all_feature_distributions(
    splits: Dict[str, Any],
    verbose: bool = True,
) -> Dict[str, Dict]:
    """Per-split statistics and KS tests for every trip-level feature of a get_hsr_splits() result.

    Returns feature_name -> {'train'/'val'/'test': {'mean', 'std', 'pct_nonzero', 'min', 'max'},
    'ks_train_test'/'ks_train_val': {'statistic', 'p_value'}}; verbose prints a table.
    """
    graph = splits['graph']
    temporal_store = splits.get('temporal_store')
    train_history_store = splits.get('train_history_store')

    split_features: Dict[str, Dict[str, List[float]]] = {}
    for split_name in ('train', 'val', 'test'):
        trips = splits[split_name]
        feat_lists: Dict[str, List[float]] = {}
        for trip in trips:
            trip_feats = _extract_trip_features(
                trip, graph, temporal_store, train_history_store)
            for k, v in trip_feats.items():
                feat_lists.setdefault(k, []).append(v)
        split_features[split_name] = feat_lists

    all_feature_names = set()
    for fl in split_features.values():
        all_feature_names.update(fl.keys())
    feature_names = sorted(all_feature_names)

    results: Dict[str, Dict] = {}
    for feat in feature_names:
        results[feat] = {}
        for split_name in ('train', 'val', 'test'):
            vals = split_features[split_name].get(feat, [])
            arr = np.array(vals) if vals else np.array([0.0])
            nz = float(np.mean(arr != 0.0)) * 100.0
            results[feat][split_name] = {
                'mean': float(np.mean(arr)),
                'std': float(np.std(arr)),
                'pct_nonzero': nz,
                'min': float(np.min(arr)),
                'max': float(np.max(arr)),
                'values': arr,
            }

    try:
        from scipy.stats import ks_2samp
        has_scipy = True
    except ImportError:
        has_scipy = False

    warnings = []
    for feat in feature_names:
        train_vals = results[feat]['train']['values']
        test_vals = results[feat]['test']['values']
        val_vals = results[feat]['val']['values']

        if has_scipy and len(train_vals) > 1 and len(test_vals) > 1:
            stat_te, p_te = ks_2samp(train_vals, test_vals)
            stat_va, p_va = ks_2samp(train_vals, val_vals)
        else:
            stat_te, p_te = 0.0, 1.0
            stat_va, p_va = 0.0, 1.0

        results[feat]['ks_train_test'] = {'statistic': stat_te, 'p_value': p_te}
        results[feat]['ks_train_val'] = {'statistic': stat_va, 'p_value': p_va}

        train_std = results[feat]['train']['std']
        mean_shift = abs(results[feat]['test']['mean'] - results[feat]['train']['mean'])
        if p_te < 0.01 or (train_std > 0 and mean_shift > 2.0 * train_std):
            warnings.append((feat, p_te, mean_shift, train_std))

    for feat in feature_names:
        for split_name in ('train', 'val', 'test'):
            del results[feat][split_name]['values']

    if verbose:
        n_feats = len(feature_names)
        print(f"\n[HSR Distribution Check] {n_feats} features across Train/Val/Test")
        print("=" * 120)
        header = (f"{'Feature':<28} | {'Train (mean±std)':>18} | {'Val (mean±std)':>18} | "
                  f"{'Test (mean±std)':>18} | {'%nz T/V/Te':>11} | {'KS(T→Te) p':>11}")
        print(header)
        print("-" * 120)

        for feat in feature_names:
            t = results[feat]['train']
            v = results[feat]['val']
            te = results[feat]['test']
            ks_p = results[feat]['ks_train_test']['p_value']

            def _fmt(d):
                return f"{d['mean']:7.1f} ± {d['std']:5.1f}"

            nz_str = f"{t['pct_nonzero']:3.0f}/{v['pct_nonzero']:3.0f}/{te['pct_nonzero']:3.0f}"
            p_str = f"{ks_p:.3f}" if ks_p >= 0.001 else f"{ks_p:.1e}"
            flag = " *" if ks_p < 0.01 else ""
            print(f"{feat:<28} | {_fmt(t):>18} | {_fmt(v):>18} | {_fmt(te):>18} | {nz_str:>11} | {p_str:>11}{flag}")

        print("=" * 120)

        if warnings:
            print(f"Warning: {len(warnings)} features shifted (KS p < 0.01 or mean shift > 2σ):")
            for feat, p, shift, std in warnings:
                std_str = f", shift={shift:.2f} vs 2σ={2*std:.2f}" if std > 0 else ""
                print(f"  - {feat}: KS p={p:.4f}{std_str}")
        else:
            print("No significant distribution shifts detected.")
        print()

    return results


