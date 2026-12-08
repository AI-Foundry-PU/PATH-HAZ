"""HSR and AVL data."""

from .hsr_common import (
    HSRTrip,
    HSRGraph,
    read_hsr_data,
    read_operation_data,
    read_mileage_data,
    build_hsr_graph,
    compute_statistics,
    compute_edge_statistics,
    generate_subroutes,
    DEFAULT_HSR_DATA_DIR,
)

from .hsr_splits import (
    HSRSplitConfig,
    get_hsr_splits,
    check_all_feature_distributions,
)

from .hsr_temporal import (
    DailyGraphSnapshot,
    TemporalGraphStore,
    build_daily_snapshots,
    build_hourly_snapshots,
    build_station_weather_history,
)

from .hsr_feature_utils import (
    get_trip_time_features,
    encode_weather_severity,
    normalize_temperature,
    get_per_station_weather,
    get_per_edge_weather,
    get_trip_snapshot,
    get_route_snapshot_features,
    get_route_train_history_features,
    get_same_train_snapshot_features,
)

from .hsr_train_history import (
    TrainHistoryStore,
    build_train_history,
)

__all__ = [
    'HSRTrip',
    'HSRGraph',
    'read_hsr_data',
    'read_operation_data',
    'read_mileage_data',
    'build_hsr_graph',
    'compute_statistics',
    'compute_edge_statistics',
    'generate_subroutes',
    'DEFAULT_HSR_DATA_DIR',
    'HSRSplitConfig',
    'get_hsr_splits',
    'check_all_feature_distributions',
    'DailyGraphSnapshot',
    'TemporalGraphStore',
    'build_daily_snapshots',
    'build_hourly_snapshots',
    'build_station_weather_history',
    'get_trip_time_features',
    'encode_weather_severity',
    'normalize_temperature',
    'get_per_station_weather',
    'get_per_edge_weather',
    'get_trip_snapshot',
    'get_route_snapshot_features',
    'get_route_train_history_features',
    'get_same_train_snapshot_features',
    'TrainHistoryStore',
    'build_train_history',
]
