"""HSR / AVL datasets and data loaders."""

import os
import sys
import bisect
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from torch.utils.data import Dataset, DataLoader

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


DATASET_DEFAULTS = {
    'hsr': {
        'node_feature_dim': 13,   # replaced by the dims of a converted trip
        'edge_feature_dim': 9,
        'order_feature_dim': 3,
        'max_time': 720.0,        # minutes
        'hazard_init_mean_minutes': 200.0,
    },
}


@dataclass
class ExternalDatasetConfig:
    """PATH-HAZ model and loss settings for an external (HSR-pipeline) dataset."""

    dataset: str = 'hsr'

    node_feature_dim: int = 4
    edge_feature_dim: int = 3
    order_feature_dim: int = 3

    node_embedding_dim: int = 128
    edge_embedding_dim: int = 64
    gnn_hidden_dim: int = 64
    num_gnn_layers: int = 3
    num_heads: int = 4
    state_dim: int = 32

    num_time_bins: int = 200
    max_time: float = 720.0
    closed_world: bool = True
    hazard_init_mean_minutes: float = 200.0

    snapshot_mode: str = 'cross_attention'
    gnn_mode: str = 'standard'
    hazard_mlp_mode: str = 'new'
    include_t0_in_hazard: bool = True

    marginal_nll_weight: float = 1.0
    markov_nll_weight: float = 1.0
    final_nll_weight: float = 1.0
    point_head_weight_loss: float = 50.0
    ibs_weight_loss: float = 0.5

    point_estimate_mode: str = 'z'
    point_detach: bool = False
    point_loss_metric: str = 'mse'
    point_hidden_dims: Tuple[int, ...] = (256, 128, 64)
    hazard_mlp_hidden_dims: List[int] = field(default_factory=lambda: [128, 64, 32])

    @classmethod
    def for_dataset(cls, dataset: str, **overrides) -> 'ExternalDatasetConfig':
        """Config with the dataset defaults plus overrides."""
        if dataset not in DATASET_DEFAULTS:
            raise ValueError(f"Unknown dataset: {dataset}. Supported: {list(DATASET_DEFAULTS.keys())}")

        defaults = DATASET_DEFAULTS[dataset].copy()
        defaults['dataset'] = dataset
        defaults.update(overrides)
        return cls(**defaults)


class ExternalDataAdapter:
    """Transforms HSR-pipeline trips into PATH-HAZ samples."""

    def __init__(self, dataset: str, graph, num_snapshots: int = 1, temporal_store=None,
                 train_history_store=None, use_route_graph: bool = False,
                 subgraph_hops: int = 2,
                 same_train_history_length: int = 5,
                 calendar_features: bool = False):
        self.dataset = dataset
        self.graph = graph
        self.num_snapshots = num_snapshots
        self.temporal_store = temporal_store
        self.train_history_store = train_history_store
        self.use_route_graph = use_route_graph
        self.subgraph_hops = subgraph_hops
        self.same_train_history_length = same_train_history_length
        self.calendar_features = calendar_features
        self.feature_norm = None

        self.target_mean = 0.0
        self.target_std = 1.0

        self._build_node_features()
        self._build_edge_features()

        self._snapshot_cache: Dict = {}

        self._adjacency_list = graph.build_adjacency_list()

        ts_info = f", temporal_store={len(temporal_store)} snapshots" if temporal_store else ""
        sg_info = f", subgraph(hops={subgraph_hops}, L={same_train_history_length})"
        print(f"[ExternalDataAdapter:{dataset}] Initialized with {graph.num_nodes} nodes, {graph.num_edges} edges{ts_info}{sg_info}")

    def set_normalization_stats(self, mean: float, std: float):
        """Set the target mean / std (minutes)."""
        self.target_mean = mean
        self.target_std = std

    def _build_node_features(self):
        N = self.graph.num_nodes

        if self.dataset == 'hsr':
            # lat, lng, is_junction, temperature, weather_severity, has_weather
            features = np.zeros((N, 6))
            for i in range(N):
                if hasattr(self.graph, 'station_coords') and i < len(self.graph.station_coords):
                    features[i, 0] = self.graph.station_coords[i, 0] / 90.0
                    features[i, 1] = self.graph.station_coords[i, 1] / 180.0
                features[i, 2] = 0.0

        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        self._node_features = torch.FloatTensor(features)

    def _build_edge_features(self):
        E = self.graph.num_edges

        if self.dataset == 'hsr':
            # distance, avg_travel_time, direction
            features = np.zeros((E, 3))
            for i, (src, dst) in enumerate(self.graph.edge_list):
                features[i, 0] = self.graph.edge_distances[i] / 1000.0
                if self.graph.edge_avg_times is not None:
                    features[i, 1] = self.graph.edge_avg_times[i] / 120.0
                features[i, 2] = 1.0 if src < dst else 0.0


        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        self._edge_features = torch.FloatTensor(features)
        self._edge_index = torch.LongTensor(self.graph.build_edge_index_tensor())

    def _get_trip_path(self, trip) -> Tuple[List[int], List[int]]:
        if self.dataset == 'hsr':
            path_nodes = trip.station_indices
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        path_edges = []
        for i in range(len(path_nodes) - 1):
            src_idx = path_nodes[i]
            dst_idx = path_nodes[i + 1]
            edge_idx = self.graph.get_edge_index(src_idx, dst_idx)
            path_edges.append(edge_idx if edge_idx >= 0 else 0)

        return path_nodes, path_edges

    def _get_order_features(self, trip, path_nodes=None, path_edges=None) -> torch.Tensor:
        """Order features, all known before departure:
        [departure_hour/24, is_holiday, train_type (G=0, else 0.5)]
        + [route_mean, route_std] + 7 route TH aggregates   (with train_history_store)
        + [dow_sin, dow_cos, is_weekend]                    (with calendar_features)
        """
        if self.dataset == 'hsr':
            hour = getattr(trip, 'departure_hour', 9.0) / 24.0

            train_type = 0.0 if getattr(trip, 'train_number', 'G').startswith('G') else 0.5

            is_holiday = 1.0 if getattr(trip, 'is_holiday', False) else 0.0
            base = torch.FloatTensor([hour, is_holiday, train_type])

            if self.train_history_store is not None:
                route_feats = self._get_train_route_features(trip)
                th_agg = self._get_route_th_aggregates(trip, path_nodes, path_edges)
                base = torch.cat([base, route_feats, th_agg])

            if self.calendar_features:
                dow = trip.date.weekday()
                ang = 2.0 * np.pi * dow / 7.0
                base = torch.cat([base, torch.FloatTensor(
                    [np.sin(ang), np.cos(ang), 1.0 if dow >= 5 else 0.0])])

            return base


        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

    def fit_feature_norm(self, trips, max_trips: int = 3000) -> None:
        """Fit node / edge / order z-score stats on training trips only; constant columns are left as built."""
        self.feature_norm = None
        nodes, edges, orders = [], [], []
        for trip in trips[:max_trips]:
            s = self.convert_trip(trip)
            nodes.append(s['node_features'])
            edges.append(s['edge_features'])
            orders.append(s['order_features'])

        def _stats(x):
            mean, std = x.mean(dim=0), x.std(dim=0)
            const = std < 1e-6
            return (torch.where(const, torch.zeros_like(mean), mean),
                    torch.where(const, torch.ones_like(std), std))

        node_mean, node_std = _stats(torch.cat(nodes, dim=0))
        edge_mean, edge_std = _stats(torch.cat(edges, dim=0))
        order_mean, order_std = _stats(torch.stack(orders, dim=0))
        self.feature_norm = {
            'node_mean': node_mean, 'node_std': node_std,
            'edge_mean': edge_mean, 'edge_std': edge_std,
            'order_mean': order_mean, 'order_std': order_std,
        }
        print(f"[ExternalDataAdapter:{self.dataset}] z-score features fitted on "
              f"{len(nodes)} training trips: node_std={[round(float(v), 4) for v in node_std]}, "
              f"edge_std={[round(float(v), 4) for v in edge_std]}, "
              f"order_std={[round(float(v), 4) for v in order_std]}")

    def _get_target_time(self, trip) -> float:
        if self.dataset == 'hsr':
            return trip.total_travel_time_minutes
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

    def _get_stage_times(self, trip) -> List[float]:
        return trip.get_stage_times()

    def _get_departure_time_minutes(self, trip) -> float:
        if self.dataset == 'hsr':
            return getattr(trip, 'departure_hour', 0.0) * 60.0
        return 0.0

    def build_partial_targets(self, trip, path_nodes: List[int]) -> Dict[str, Any]:
        """Per-node observed arrival / exit times for the Markov NLL."""
        partial_arrival_times = {}
        partial_exit_times = {}

        if self.dataset == 'hsr':
            arrivals = getattr(trip, 'actual_arrivals', [])
            departures = getattr(trip, 'actual_departures', [])
        else:
            arrivals = []
            departures = []

        for i, node_idx in enumerate(path_nodes):
            node_id = str(node_idx)
            if i < len(arrivals):
                partial_arrival_times[node_id] = float(arrivals[i])
            if i < len(departures):
                partial_exit_times[node_id] = float(departures[i])

        return {
            'path_nodes': path_nodes,
            'partial_arrival_times': partial_arrival_times,
            'partial_exit_times': partial_exit_times,
        }

    def _get_train_route_features(self, trip) -> torch.Tensor:
        """[2] route time mean / std of this train's earlier runs."""
        train_number = getattr(trip, 'train_number', None)
        if train_number is not None and self.train_history_store is not None:
            trip_date = getattr(trip, 'date', None)
            dep_hour = getattr(trip, 'departure_hour', None)
            feats = self.train_history_store.get_train_route_features(
                train_number, trip_date=trip_date, departure_hour=dep_hour)
            return torch.from_numpy(feats).float()
        return torch.zeros(2, dtype=torch.float32)

    def _get_route_th_aggregates(self, trip, path_nodes=None, path_edges=None) -> torch.Tensor:
        """[7] route means of train-history features:
        edges: same_train_last_time, same_train_last_delay, same_train_days_since, train_edge_mean_time, train_edge_std_time
        nodes: same_train_last_dwell, station_traffic_1h
        """
        if self.train_history_store is None or path_edges is None or path_nodes is None:
            return torch.zeros(7, dtype=torch.float32)

        train_number = getattr(trip, 'train_number', None)
        departure_hour = getattr(trip, 'departure_hour', 0.0)
        trip_date = getattr(trip, 'date', None)

        if train_number is None or trip_date is None:
            return torch.zeros(7, dtype=torch.float32)

        edge_feats_list = []
        for eidx in path_edges:
            if 0 <= eidx < self.graph.num_edges:
                ef = self.train_history_store.get_edge_features(
                    train_number, eidx, trip_date, departure_hour)
                edge_feats_list.append(ef)
        if edge_feats_list:
            edge_arr = np.array(edge_feats_list)  # [K-1, 5]
            np.clip(edge_arr, -2.0, 2.0, out=edge_arr)
            edge_means = edge_arr.mean(axis=0)
        else:
            edge_means = np.zeros(5)

        node_feats_list = []
        for nidx in path_nodes:
            if 0 <= nidx < self.graph.num_nodes:
                nf = self.train_history_store.get_node_features(
                    train_number, nidx, trip_date, departure_hour)
                node_feats_list.append(nf)
        if node_feats_list:
            node_arr = np.array(node_feats_list)  # [K, 6]
            np.clip(node_arr, -2.0, 2.0, out=node_arr)
            node_dwell_mean = float(node_arr[:, 0].mean())
            node_traffic_mean = float(node_arr[:, 5].mean())
        else:
            node_dwell_mean = 0.0
            node_traffic_mean = 0.0

        agg = np.array([
            edge_means[0],
            edge_means[1],
            edge_means[2],
            edge_means[3],
            edge_means[4],
            node_dwell_mean,
            node_traffic_mean,
        ], dtype=np.float32)

        return torch.from_numpy(agg)

    def _extract_khop_subgraph(self, path_nodes, path_edges, k=2):
        """k-hop BFS subgraph around the route nodes.

        Returns (sorted global node ids, global edge ids, local edge_index [2, E'], local path nodes, local path edges).
        """
        adj = self._adjacency_list

        visited = set(path_nodes)
        frontier = set(path_nodes)
        for _ in range(k):
            next_frontier = set()
            for node in frontier:
                for neighbor in adj.get(node, []):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)
            visited |= next_frontier
            frontier = next_frontier

        subgraph_nodes = sorted(visited)
        node_to_local = {g: l for l, g in enumerate(subgraph_nodes)}

        subgraph_edge_indices = []
        local_src_list = []
        local_dst_list = []
        for eidx, (src, dst) in enumerate(self.graph.edge_list):
            if src in node_to_local and dst in node_to_local:
                subgraph_edge_indices.append(eidx)
                local_src_list.append(node_to_local[src])
                local_dst_list.append(node_to_local[dst])

        if local_src_list:
            edge_index = torch.tensor([local_src_list, local_dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        local_path_nodes = [node_to_local[n] for n in path_nodes]
        edge_global_to_local = {g: l for l, g in enumerate(subgraph_edge_indices)}
        local_path_edges = [edge_global_to_local.get(e, 0) for e in path_edges]

        return (subgraph_nodes, subgraph_edge_indices, edge_index,
                local_path_nodes, local_path_edges)

    def _build_features_at_time(self, trip_date, departure_hour, train_number,
                                subgraph_nodes, subgraph_edge_indices,
                                route_node_set, route_edge_set):
        """Node [K', 13] and edge [E', 12] features at one time point; same-train columns are 0 off the route.

        Node: lat, lng, is_junction (0), snap_temp, snap_weather, snap_has_weather, cum_avg_delay, recent_trip_count, 24h_trip_count, 24h_avg_delay, same_train_carry_fwd_dwell, same_train_dwell_days_since, same_train_has_data
        Edge: distance, train_avg_time, cum_avg_time, cum_std_time, recent_avg_time, recent_delay, 24h_avg_time, 24h_delay, same_train_carry_fwd_time, same_train_carry_fwd_delay, same_train_days_since, same_train_has_data
        """
        K_prime = len(subgraph_nodes)
        E_prime = len(subgraph_edge_indices)

        nf = np.zeros((K_prime, 13), dtype=np.float32)
        for local_i, global_i in enumerate(subgraph_nodes):
            if global_i < len(self.graph.station_coords):
                nf[local_i, 0] = self.graph.station_coords[global_i, 0] / 90.0
                nf[local_i, 1] = self.graph.station_coords[global_i, 1] / 180.0

        # snapshot of the trip's hour slot, built only from trips of earlier slots
        if self.temporal_store is not None:
            dep_hour_int = max(0, min(int(departure_hour), 23))
            trip_slot = trip_date.replace(hour=dep_hour_int, minute=0, second=0, microsecond=0)
            idx = bisect.bisect_right(self.temporal_store.dates, trip_slot)
            if idx > 0:
                snap_date = self.temporal_store.dates[idx - 1]
                snap = self.temporal_store.snapshots[snap_date]
                for local_i, global_i in enumerate(subgraph_nodes):
                    if global_i < len(snap.node_temperature):
                        nf[local_i, 3] = (snap.node_temperature[global_i] + 10.0) / 50.0
                        nf[local_i, 4] = snap.node_weather[global_i]
                        nf[local_i, 5] = snap.node_has_weather[global_i]
                        nf[local_i, 6] = snap.node_avg_delay[global_i] / 30.0
                        max_recent = float(snap.node_recent_trip_count.max()) or 1.0
                        nf[local_i, 7] = snap.node_recent_trip_count[global_i] / max_recent
                        node_24h = getattr(snap, 'node_24h_trip_count', None)
                        if node_24h is not None:
                            max_24h = float(node_24h.max()) or 1.0
                            nf[local_i, 8] = node_24h[global_i] / max_24h
                        node_24h_delay = getattr(snap, 'node_24h_avg_delay', None)
                        if node_24h_delay is not None:
                            nf[local_i, 9] = node_24h_delay[global_i] / 30.0

        if self.train_history_store is not None and train_number is not None:
            for local_i, global_i in enumerate(subgraph_nodes):
                if global_i in route_node_set:
                    th_nf = self.train_history_store.get_node_features(
                        train_number, global_i, trip_date, departure_hour)
                    nf[local_i, 10] = th_nf[0]
                    nf[local_i, 11] = th_nf[1]
                    nf[local_i, 12] = 1.0 if th_nf[0] != 0.0 or th_nf[1] != 0.0 else 0.0

        ef = np.zeros((E_prime, 12), dtype=np.float32)
        for local_i, global_i in enumerate(subgraph_edge_indices):
            ef[local_i, 0] = self.graph.edge_distances[global_i] / 1000.0
            if self.graph.edge_avg_times is not None:
                ef[local_i, 1] = self.graph.edge_avg_times[global_i] / 120.0

        if self.temporal_store is not None:
            dep_hour_int = max(0, min(int(departure_hour), 23))
            trip_slot = trip_date.replace(hour=dep_hour_int, minute=0, second=0, microsecond=0)
            idx = bisect.bisect_right(self.temporal_store.dates, trip_slot)
            if idx > 0:
                snap_date = self.temporal_store.dates[idx - 1]
                snap = self.temporal_store.snapshots[snap_date]
                for local_i, global_i in enumerate(subgraph_edge_indices):
                    if global_i < len(snap.edge_avg_time):
                        has_obs = snap.edge_count[global_i] > 0
                        if has_obs:
                            ef[local_i, 2] = snap.edge_avg_time[global_i] / 120.0
                            ef[local_i, 3] = snap.edge_std_time[global_i] / 30.0
                        has_recent = snap.edge_recent_avg_time[global_i] > 0
                        if has_recent:
                            ef[local_i, 4] = snap.edge_recent_avg_time[global_i] / 120.0
                        ef[local_i, 5] = snap.edge_recent_delay[global_i] / 30.0
                        edge_24h_avg = getattr(snap, 'edge_24h_avg_time', None)
                        if edge_24h_avg is not None and edge_24h_avg[global_i] > 0:
                            ef[local_i, 6] = edge_24h_avg[global_i] / 120.0
                        edge_24h_del = getattr(snap, 'edge_24h_delay', None)
                        if edge_24h_del is not None:
                            ef[local_i, 7] = edge_24h_del[global_i] / 30.0

        if self.train_history_store is not None and train_number is not None:
            for local_i, global_i in enumerate(subgraph_edge_indices):
                if global_i in route_edge_set:
                    th_ef = self.train_history_store.get_edge_features(
                        train_number, global_i, trip_date, departure_hour)
                    ef[local_i, 8] = th_ef[0]
                    ef[local_i, 9] = th_ef[1]
                    ef[local_i, 10] = th_ef[2]
                    ef[local_i, 11] = 1.0 if th_ef[0] != 0.0 or th_ef[2] != 0.0 else 0.0

        np.clip(nf, -2.0, 2.0, out=nf)
        np.clip(ef, -2.0, 2.0, out=ef)
        return torch.from_numpy(nf), torch.from_numpy(ef)

    def _build_same_train_history(self, trip, subgraph_nodes, subgraph_edge_indices,
                                   route_node_set, route_edge_set):
        """Features at the L earlier departures of the same train plus the current one, oldest first.

        Returns node_history [L+1, K', 13], edge_history [L+1, E', 12], snapshot_times [L+1] (minutes of day),
        history_mask [L+1] (0 = padding).
        """
        L = self.same_train_history_length
        train_number = trip.train_number
        trip_date = trip.date
        departure_hour = trip.departure_hour

        past_deps = []
        if self.train_history_store is not None:
            past_deps = self.train_history_store.get_past_departure_times(
                train_number, trip_date, departure_hour, limit=L)

        time_points = list(past_deps) + [(trip_date, departure_hour)]

        node_history_list = []
        edge_history_list = []
        snapshot_times_list = []
        history_mask_list = []

        for dt, dep_hr in time_points:
            nf, ef = self._build_features_at_time(
                dt, dep_hr, train_number,
                subgraph_nodes, subgraph_edge_indices,
                route_node_set, route_edge_set)
            node_history_list.append(nf)
            edge_history_list.append(ef)
            snapshot_times_list.append(dep_hr * 60.0)
            history_mask_list.append(1.0)

        # left-pad by repeating the oldest point with mask 0
        total_needed = L + 1
        while len(node_history_list) < total_needed:
            node_history_list.insert(0, node_history_list[0].clone())
            edge_history_list.insert(0, edge_history_list[0].clone())
            snapshot_times_list.insert(0, snapshot_times_list[0])
            history_mask_list.insert(0, 0.0)

        return {
            'has_temporal_history': True,
            'node_history': torch.stack(node_history_list, dim=0),
            'edge_history': torch.stack(edge_history_list, dim=0),
            'snapshot_times': torch.FloatTensor(snapshot_times_list),
            'history_mask': torch.FloatTensor(history_mask_list),
        }

    def convert_trip(self, trip, device='cpu') -> Dict[str, Any]:
        """Convert an HSR / AVL trip to a PATH-HAZ sample (k-hop subgraph + same-train history)."""
        path_nodes, path_edges = self._get_trip_path(trip)
        order_features = self._get_order_features(trip, path_nodes, path_edges)
        partial_targets = self.build_partial_targets(trip, path_nodes)
        stage_times = self._get_stage_times(trip)

        t0 = self._get_departure_time_minutes(trip)
        target_raw = self._get_target_time(trip)
        target = (target_raw - self.target_mean) / self.target_std if self.target_std > 0 else target_raw

        (subgraph_nodes, subgraph_edge_indices, edge_index,
         local_path_nodes, local_path_edges) = self._extract_khop_subgraph(
            path_nodes, path_edges, k=self.subgraph_hops)

        route_node_set = set(path_nodes)
        route_edge_set = set(path_edges)

        temporal_history = self._build_same_train_history(
            trip, subgraph_nodes, subgraph_edge_indices,
            route_node_set, route_edge_set)

        node_features = temporal_history['node_history'][-1]
        edge_features = temporal_history['edge_history'][-1]

        path_edge_indices_tensor = torch.tensor(local_path_edges, dtype=torch.long)

        if self.feature_norm is not None:
            fn = self.feature_norm

            def _z(x, mean, std):
                return ((x - mean) / std).clamp_(-5.0, 5.0)

            temporal_history['node_history'] = _z(temporal_history['node_history'], fn['node_mean'], fn['node_std'])
            temporal_history['edge_history'] = _z(temporal_history['edge_history'], fn['edge_mean'], fn['edge_std'])
            node_features = temporal_history['node_history'][-1]
            edge_features = temporal_history['edge_history'][-1]
            order_features = _z(order_features, fn['order_mean'], fn['order_std'])

        return {
            'node_features': node_features,
            'edge_features': edge_features,
            'edge_index': edge_index,
            'num_nodes': node_features.shape[0],
            'is_route_graph': True,
            'path_nodes': local_path_nodes,
            'path_edges': local_path_edges,
            'path_edge_indices': path_edge_indices_tensor,
            'order_features': order_features,
            'temporal_history': temporal_history,
            'partial_targets': partial_targets,
            'stage_times': stage_times,
            't0': torch.tensor(t0, dtype=torch.float32),
            'target': torch.tensor(target, dtype=torch.float32),
            'trip_id': getattr(trip, 'trip_id', 'unknown'),
            'num_hops': len(local_path_edges),
            'subgraph_num_nodes': len(subgraph_nodes),
            'route_num_nodes': len(path_nodes),
        }


class ExternalDataset(Dataset):
    """Dataset of external trips, converted on access or precomputed."""

    def __init__(self, trips: List, adapter: ExternalDataAdapter, precompute: bool = False):
        self.trips = trips
        self.adapter = adapter
        self._cache = None

        if precompute:
            import time as _time
            t0 = _time.perf_counter()
            print(f"[ExternalDataset] Pre-computing {len(trips)} samples …", flush=True)
            self._cache = [adapter.convert_trip(trip) for trip in trips]
            elapsed = _time.perf_counter() - t0
            print(f"[ExternalDataset] Done in {elapsed:.1f}s "
                  f"({elapsed/len(trips)*1000:.1f} ms/sample, "
                  f"cache ~{len(trips) * 35 / 1024:.0f} MB)", flush=True)

    def __len__(self):
        return len(self.trips)

    def __getitem__(self, idx):
        if self._cache is not None:
            return self._cache[idx]
        return self.adapter.convert_trip(self.trips[idx])


def create_external_dataloaders(
    dataset: str,
    batch_size: int = 32,
    num_workers: int = 4,
    split_config: Optional[Dict] = None,
    precompute: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, ExternalDataAdapter, ExternalDatasetConfig, Dict]:
    """Return (train_loader, val_loader, test_loader, adapter, config, splits) for an external dataset."""
    from pathhaz.hsr import get_hsr_splits, HSRSplitConfig
    if split_config is None:
        split_config = HSRSplitConfig()
    elif not isinstance(split_config, HSRSplitConfig):
        split_config = HSRSplitConfig(**split_config)
    splits = get_hsr_splits(split_config)

    graph = splits['graph']
    train_trips = splits['train']
    val_trips = splits['val']
    test_trips = splits['test']

    print(f"[PATH-HAZ-{dataset.upper()}] Splits cache_key={splits['cache_key']}")
    print(f"[PATH-HAZ-{dataset.upper()}] Train: {len(train_trips)}, Val: {len(val_trips)}, Test: {len(test_trips)}")

    temporal_store = splits.get('temporal_store', None)
    train_history_store = splits.get('train_history_store', None)
    use_route_graph = getattr(split_config, 'use_route_graph', False)
    num_snapshots = getattr(split_config, 'history_length', 1) if temporal_store is not None else 1
    adapter = ExternalDataAdapter(
        dataset, graph, num_snapshots=num_snapshots, temporal_store=temporal_store,
        train_history_store=train_history_store, use_route_graph=use_route_graph,
        subgraph_hops=getattr(split_config, 'subgraph_hops', 2),
        same_train_history_length=getattr(split_config, 'same_train_history_length', 5),
        calendar_features=getattr(split_config, 'calendar_features', False),
    )

    # target stats come from the training split
    target_mean = splits['stats'].get('travel_time_mean',
                  splits['stats'].get('actual_time_mean',
                  splits['stats'].get('total_time_mean', 100.0)))
    target_std = splits['stats'].get('travel_time_std',
                 splits['stats'].get('actual_time_std',
                 splits['stats'].get('total_time_std', 50.0)))
    adapter.set_normalization_stats(target_mean, target_std)


    if getattr(split_config, 'standardize_features', False):
        adapter.fit_feature_norm(train_trips)

    train_dataset = ExternalDataset(train_trips, adapter, precompute=precompute)
    val_dataset = ExternalDataset(val_trips, adapter, precompute=precompute)
    test_dataset = ExternalDataset(test_trips, adapter, precompute=precompute)

    def collate_fn(batch):
        return batch

    # a precomputed cache gains nothing from workers, only IPC overhead
    dl_workers = 0 if precompute else num_workers

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=dl_workers, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=dl_workers, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=dl_workers, collate_fn=collate_fn
    )

    travel_time_max = splits['stats'].get('travel_time_max',
                      splits['stats'].get('actual_time_max',
                      splits['stats'].get('total_time_max', DATASET_DEFAULTS[dataset]['max_time'])))
    data_max_time = travel_time_max * 1.1
    print(f"[PATH-HAZ-{dataset.upper()}] max_time from data: {travel_time_max:.1f} -> {data_max_time:.1f} min (with 10% buffer)")

    has_dynamic_features = (temporal_store is not None or train_history_store is not None) and dataset == 'hsr'
    if has_dynamic_features and train_trips:
        sample = adapter.convert_trip(train_trips[0])
        actual_node_dim = sample['node_features'].shape[1]
        actual_edge_dim = sample['edge_features'].shape[1]
        actual_order_dim = sample['order_features'].shape[0]
    else:
        actual_node_dim = adapter._node_features.shape[1]
        actual_edge_dim = adapter._edge_features.shape[1]
        actual_order_dim = DATASET_DEFAULTS[dataset]['order_feature_dim']

    config = ExternalDatasetConfig.for_dataset(
        dataset,
        node_feature_dim=actual_node_dim,
        edge_feature_dim=actual_edge_dim,
        order_feature_dim=actual_order_dim,
        hazard_init_mean_minutes=target_mean,
        max_time=data_max_time,
    )

    return train_loader, val_loader, test_loader, adapter, config, splits


