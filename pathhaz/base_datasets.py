"""Logistics dataset."""
import json
import pickle
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
from dataclasses import dataclass, asdict
from torch.utils.data import Dataset, Subset, DataLoader
from torch_geometric.data import Data, Batch
import pandas as pd
import warnings
from datetime import datetime


FEATURES_TO_EXCLUDE = []

from pathhaz.features import NODE_FEATURES, EDGE_FEATURES

DEFAULT_WARMUP_TIME = 7 * 24 * 60  # one week, in minutes


@dataclass 
class TemporalSplitConfig:
    """Chronological train/val/test split by order creation time t0 (minutes)."""
    train_end_time: float  # train: warmup_time <= t0 <= train_end_time
    val_end_time: float    # val: train_end_time < t0 <= val_end_time; test: later
    guard_band: float = 0.0  # gap left out around the split boundaries
    history_length: int = 8   # number of past snapshots (L)
    warmup_time: float = DEFAULT_WARMUP_TIME
    use_temporal_split: bool = True  # False: random split


@dataclass
class DeliveryTimeInstance:
    """One order: graph snapshot, query path, order metadata and delivery-time target (minutes)."""
    node_features: Dict[str, np.ndarray]  # feature name -> values per node
    edge_features: Dict[str, np.ndarray]
    edge_index: np.ndarray  # (2, num_edges)

    query_path_nodes: List[str]  # warehouse IDs
    query_path_edges: List[Tuple[str, str, str]]  # (from, to, link type)
    query_path_edge_indices: List[int]  # columns of edge_index

    order_id: str
    order_size: float
    order_urgency: int
    order_creation_time: float

    actual_delivery_time: float  # minutes from creation to delivery

    snapshot_time: float
    time_delta: float  # time between snapshot and order creation
    simulation_id: str = "default"

    # Optional per-hop targets along the route, minutes from order creation
    partial_arrival_times: Optional[Dict[str, float]] = None  # {node_id: arrival at the node}
    partial_exit_times: Optional[Dict[str, float]] = None      # {node_id: departure from the node, after processing}
    edge_traversal_times: Optional[List[float]] = None         # traversal time of each path edge, in order

@dataclass
class PreprocessedDeliveryInstance(DeliveryTimeInstance):
    """Delivery instance built from one record of a preprocessed instances.pkl."""

    def __init__(self, data: Dict):
        graph_data = data['graph_data']
        self.node_features = graph_data['node_features']
        self.edge_features = graph_data['edge_features']
        self.edge_index = graph_data['edge_index']

        self.path = data['path']

        self.order_id = data['order_id']
        self.order_creation_time = data['order_creation_time']
        self.actual_delivery_time = data['actual_delivery_time']

        self.partial_arrival_times = data.get('partial_arrival_times', None)
        self.partial_exit_times = data.get('partial_exit_times', None)
        self.edge_traversal_times = data.get('edge_traversal_times', None)

        self.sim_id = data['sim_id']
        self.simulation_id = data['sim_id']

        self.snapshot_idx = data.get('snapshot_idx', 0)
        self.original_snapshot_idx = data.get('original_snapshot_idx', 0)

        self.metadata = data.get('metadata', {})


class BaseLogisticsDataset(Dataset):
    """Base class: loads one preprocessed split and its snapshots."""

    def __init__(self,
                 simulation_dirs: Union[str, List[str], None] = None,
                 warmup_time: float = DEFAULT_WARMUP_TIME,
                 task: str = "delivery",
                 include_temporal_history: bool = False,
                 history_length: int = 5,
                 debug: bool = False,
                 preprocessed_dir: str = None,
                 split: str = None,
                 max_delivery_threshold: float = None):
        """
        Args:
            simulation_dirs: unused (data comes from preprocessed_dir)
            warmup_time: warm-up period in minutes (overridden by the split metadata)
            include_temporal_history: add the past history_length snapshots of each instance
            preprocessed_dir: directory with metadata.json and train/val/test subdirectories
            split: 'train', 'val' or 'test'
            max_delivery_threshold: if set, drop deliveries longer than this (minutes)
        """
        self.warmup_time = warmup_time
        self.task = task
        self.include_temporal_history = include_temporal_history
        self.history_length = history_length
        self.debug = debug
        self.max_delivery_threshold = max_delivery_threshold

        self.simulations = {}
        self.instance_indices = []  # per-instance metadata dicts
        self.instances = []
        self.temporal_config = None
        self.loaded_from_preprocessed = False

        if preprocessed_dir is None or split is None:
            raise ValueError("preprocessed_dir and split ('train', 'val' or 'test') are required")
        self._load_from_preprocessed(preprocessed_dir, split)
        self.loaded_from_preprocessed = True

        if self.max_delivery_threshold is not None:
            self._filter_instances_by_threshold()


    def _load_from_preprocessed(self, preprocessed_dir: str, split: str):
        """Load metadata.json, <split>/instances.pkl and <split>/snapshots.pkl."""
        import pickle
        import json

        preprocessed_path = Path(preprocessed_dir)
        if not preprocessed_path.exists():
            raise ValueError(f"Preprocessed directory not found: {preprocessed_dir}")

        split_dir = preprocessed_path / split
        if not split_dir.exists():
            raise ValueError(f"Split '{split}' not found in {preprocessed_dir}")

        print(f"Loading {split} split from {preprocessed_path}")

        metadata_path = preprocessed_path / 'metadata.json'
        if not metadata_path.exists():
            raise ValueError(f"Metadata not found: {metadata_path}")

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        print(f"  created {metadata['created_at']}, task {metadata['task']}, "
              f"{metadata['split_sizes'][split]} instances")

        if self.task != metadata['task']:
            raise ValueError(f"Task mismatch: dataset expects '{self.task}' but preprocessed data is '{metadata['task']}'")

        self.target_mean = metadata['normalization']['target_mean']
        self.target_std = metadata['normalization']['target_std']
        self.warmup_time = metadata['warmup_time']

        # Without max_delivery_time in the metadata it is computed from the instances below
        if 'max_delivery_time' in metadata['normalization']:
            self.max_delivery_time = metadata['normalization']['max_delivery_time']
        else:
            self.max_delivery_time = None

        # time grid step from the preprocessing metadata
        if 'delta_t' in metadata:
            self.delta_t = metadata['delta_t']
            print(f"  delta_t from metadata: {self.delta_t:.1f} min")

        print(f"  target mean {self.target_mean:.2f}, std {self.target_std:.2f}")
        if self.max_delivery_time:
            print(f"  max delivery time {self.max_delivery_time:.2f} min ({self.max_delivery_time/1440:.2f} days)")
        print(f"  warm-up {self.warmup_time:.1f} min ({self.warmup_time / (7*24*60):.2f} weeks)")

        instances_path = split_dir / 'instances.pkl'
        if not instances_path.exists():
            raise ValueError(f"Instances file not found: {instances_path}")

        with open(instances_path, 'rb') as f:
            instances_data = pickle.load(f)

        print(f"  loaded {len(instances_data)} instances")

        snapshots_path = split_dir / 'snapshots.pkl'
        if snapshots_path.exists():
            with open(snapshots_path, 'rb') as f:
                self.snapshots = pickle.load(f)
            print(f"  loaded {len(self.snapshots)} snapshots")
        else:
            self.snapshots = []
            print("Warning: no snapshots.pkl; temporal history unavailable")

        # Stack each snapshot's features once; history lookups then index this cache
        if self.include_temporal_history and len(self.snapshots) > 0:
            print(f"  caching features of {len(self.snapshots)} snapshots")
            self._precompute_graph_cache()
            cache_size_mb = sum(
                cache['node_features'].nbytes + cache['edge_features'].nbytes
                for cache in self._graph_cache.values()
            ) / (1024**2)
            print(f"  graph cache: {len(self._graph_cache)} graphs ({cache_size_mb:.1f} MB)")
        else:
            self._graph_cache = {}

        self.instances = [PreprocessedDeliveryInstance(data) for data in instances_data]

        for i, instance in enumerate(self.instances):
            self.instance_indices.append({
                'instance_idx': i,
                'sim_id': instance.sim_id,
                **(instance.metadata if hasattr(instance, 'metadata') else {})
            })

        # Not in the metadata: 1.1 x the largest target
        if self.max_delivery_time is None:
            targets = []
            if self.task == "delivery":
                for idx_meta in self.instance_indices:
                    targets.append(idx_meta['actual_delivery_time'])
            else:
                for idx_meta in self.instance_indices:
                    if self.target_type == 'min':
                        targets.append(idx_meta['min_delivery_time'])
                    elif self.target_type == 'max':
                        targets.append(idx_meta['max_delivery_time'])
                    elif self.target_type == 'median':
                        targets.append(idx_meta['median_delivery_time'])
                    elif self.target_type == 'p90':
                        targets.append(idx_meta['p90_delivery_time'])
                    else:
                        targets.append(idx_meta['min_delivery_time'])

            self.max_delivery_time = float(np.max(targets)) * 1.1
            print(f"  max_delivery_time from data: {self.max_delivery_time:.1f} min ({self.max_delivery_time/1440:.2f} days)")

        if 'graph_mappings' in metadata:
            self.node_to_idx = {str(k): int(v) for k, v in metadata['graph_mappings']['node_to_idx'].items()}
            self.idx_to_node = {int(k): str(v) for k, v in metadata['graph_mappings']['idx_to_node'].items()}

            # Keys are "<from>_<to>_<type>" strings
            self.edge_to_idx = {}
            for edge_str, idx in metadata['graph_mappings']['edge_to_idx'].items():
                parts = edge_str.split('_')
                if len(parts) >= 3:
                    from_node = '_'.join(parts[:-2]) if len(parts) > 3 else parts[0]
                    to_node = parts[-2]
                    edge_type = parts[-1]
                    self.edge_to_idx[(from_node, to_node, edge_type)] = int(idx)

            self.idx_to_edge = {int(v): k for k, v in self.edge_to_idx.items()}

            print(f"  graph mappings: {len(self.node_to_idx)} nodes, {len(self.edge_to_idx)} edges")
        elif len(self.instances) > 0:
            print("Warning: no graph_mappings in metadata; rebuilding them from the first instance")
            first_instance = self.instances[0]

            node_names = sorted(first_instance.node_features.keys())
            self.node_to_idx = {name: idx for idx, name in enumerate(node_names)}
            self.idx_to_node = {idx: name for idx, name in enumerate(node_names)}

            edge_index = first_instance.edge_index
            max_node_idx = max(edge_index[0].max(), edge_index[1].max())
            if max_node_idx >= len(node_names):
                print(f"Warning: edge_index references node {max_node_idx} but only {len(node_names)} nodes exist; regenerate the preprocessed data")

            self.edge_to_idx = {}
            self.idx_to_edge = {}

            for edge_idx in range(edge_index.shape[1]):
                from_idx = int(edge_index[0, edge_idx])
                to_idx = int(edge_index[1, edge_idx])

                if from_idx < len(node_names) and to_idx < len(node_names):
                    from_node = self.idx_to_node[from_idx]
                    to_node = self.idx_to_node[to_idx]
                    edge_tuple = (from_node, to_node, 'unknown')
                    self.edge_to_idx[edge_tuple] = edge_idx
                    self.idx_to_edge[edge_idx] = edge_tuple

            print(f"  graph mappings (rebuilt): {len(self.node_to_idx)} nodes, {len(self.edge_to_idx)} edges")

        self.simulation_dirs_original = metadata['simulation_dirs']

    def _filter_instances_by_threshold(self):
        """Drop instances whose delivery time exceeds max_delivery_threshold; max_delivery_time becomes the threshold."""
        if self.max_delivery_threshold is None:
            return

        original_count = len(self.instance_indices)

        filtered_indices = []
        kept_instance_indices = set()

        for idx_meta in self.instance_indices:
            if self.task == "delivery":
                delivery_time = idx_meta['actual_delivery_time']
            else:
                if hasattr(self, 'target_type'):
                    if self.target_type == 'min':
                        delivery_time = idx_meta.get('min_delivery_time', float('inf'))
                    elif self.target_type == 'max':
                        delivery_time = idx_meta.get('max_delivery_time', float('inf'))
                    elif self.target_type == 'median':
                        delivery_time = idx_meta.get('median_delivery_time', float('inf'))
                    elif self.target_type == 'p90':
                        delivery_time = idx_meta.get('p90_delivery_time', float('inf'))
                    else:
                        delivery_time = idx_meta.get('min_delivery_time', float('inf'))
                else:
                    delivery_time = idx_meta.get('min_delivery_time', float('inf'))

            if delivery_time <= self.max_delivery_threshold:
                filtered_indices.append(idx_meta)
                if 'instance_idx' in idx_meta:
                    kept_instance_indices.add(idx_meta['instance_idx'])

        self.instance_indices = filtered_indices

        # Keep self.instances aligned with instance_indices
        if self.loaded_from_preprocessed and hasattr(self, 'instances'):
            filtered_instances = [inst for i, inst in enumerate(self.instances) if i in kept_instance_indices]
            self.instances = filtered_instances

            for new_idx, idx_meta in enumerate(self.instance_indices):
                idx_meta['instance_idx'] = new_idx

        filtered_count = original_count - len(self.instance_indices)

        if filtered_count > 0:
            print(f"Dropped {filtered_count}/{original_count} instances with delivery time > {self.max_delivery_threshold:.1f} min ({self.max_delivery_threshold/1440:.2f} days); {len(self.instance_indices)} remain")

            old_max_time = self.max_delivery_time
            self.max_delivery_time = self.max_delivery_threshold
            print(f"  max_delivery_time: {old_max_time:.1f} -> {self.max_delivery_time:.1f} min ({self.max_delivery_time/1440:.2f} days)")

    def _extract_temporal_history_preprocessed(self, snapshot_idx: int, sim_id: str,
                                                history_length: int) -> Dict[str, torch.Tensor]:
        """The last history_length snapshots of the same simulation up to and including snapshot_idx.

        Returns node_history (T, N, D_node), edge_history (T, E, D_edge), history_timestamps
        (T,) relative to warm-up, snapshot_times (T,) absolute, and actual_history_length.
        Missing early snapshots are padded at the front (see below).
        """
        if not self.snapshots or len(self.snapshots) == 0:
            return {'has_temporal_history': False, 'history_length': 0, 'reason': 'no_snapshots_loaded'}

        current_snapshot = self.snapshots[snapshot_idx]
        current_timestamp = current_snapshot['original_timestamp']
        current_original_idx = current_snapshot['original_snapshot_idx']

        # Same simulation, up to and including the current snapshot (no later ones)
        historical_snapshots = []
        for snap in self.snapshots:
            if (snap['sim_id'] == sim_id and
                snap['original_snapshot_idx'] <= current_original_idx):
                historical_snapshots.append(snap)

        historical_snapshots.sort(key=lambda s: s['original_snapshot_idx'])

        selected_snapshots = historical_snapshots[-history_length:]
        actual_length = len(selected_snapshots)

        # No snapshot selected: the history is zero padding (below)
        if actual_length == 0:
            if history_length == 0:
                return {'has_temporal_history': False, 'history_length': 0, 'reason': 'history_length_zero'}

        node_history = []
        edge_history = []
        timestamps = []
        snapshot_times_absolute = []

        cache_hits = 0
        cache_misses = 0

        for snap in selected_snapshots:
            cache_key = (snap['sim_id'], snap['original_snapshot_idx'])

            if hasattr(self, '_graph_cache') and cache_key in self._graph_cache:
                cached = self._graph_cache[cache_key]
                node_history.append(cached['node_features'])
                edge_history.append(cached['edge_features'])
                timestamps.append(snap['original_timestamp'] - self.warmup_time)
                snapshot_times_absolute.append(snap['original_timestamp'])
                cache_hits += 1
            else:
                # Not cached: stack the selected features here
                all_node_features = sorted(snap['node_features'].keys())
                all_edge_features = sorted(snap['edge_features'].keys())

                if self.allowed_node_features is not None:
                    selected_node_features = [name for name in all_node_features
                                             if name in self.allowed_node_features and name not in FEATURES_TO_EXCLUDE]
                else:
                    selected_node_features = [name for name in all_node_features
                                             if name not in FEATURES_TO_EXCLUDE]

                if self.allowed_edge_features is not None:
                    selected_edge_features = [name for name in all_edge_features
                                             if name in self.allowed_edge_features and name not in FEATURES_TO_EXCLUDE]
                else:
                    selected_edge_features = [name for name in all_edge_features
                                             if name not in FEATURES_TO_EXCLUDE]

                if selected_node_features:
                    node_features = np.stack([
                        snap['node_features'][name]
                        for name in selected_node_features
                    ], axis=1)
                else:
                    num_nodes = len(snap['node_features'][all_node_features[0]])
                    node_features = np.zeros((num_nodes, 0))
                node_history.append(node_features)

                if selected_edge_features:
                    edge_features = np.stack([
                        snap['edge_features'][name]
                        for name in selected_edge_features
                    ], axis=1)
                else:
                    num_edges = len(snap['edge_features'][all_edge_features[0]])
                    edge_features = np.zeros((num_edges, 0))
                edge_history.append(edge_features)

                timestamps.append(snap['original_timestamp'] - self.warmup_time)
                snapshot_times_absolute.append(snap['original_timestamp'])
                cache_misses += 1

        # Cache hit rate, printed once
        if not hasattr(self, '_cache_debug_logged'):
            total_accesses = cache_hits + cache_misses
            if total_accesses > 0:
                hit_rate = (cache_hits / total_accesses) * 100
                print(f"Graph cache hits (first sample): {cache_hits}/{total_accesses} ({hit_rate:.1f}%)")
                if cache_misses > 0:
                    print(f"Warning: {cache_misses} graph cache misses (expected 0)")
            self._cache_debug_logged = True

        if actual_length < history_length:
            if actual_length == 0:
                # Dimensions from the first snapshot
                first_snap = self.snapshots[0]
                all_node_features = sorted(first_snap['node_features'].keys())
                all_edge_features = sorted(first_snap['edge_features'].keys())

                if self.allowed_node_features is not None:
                    selected_node_features = [name for name in all_node_features
                                             if name in self.allowed_node_features and name not in FEATURES_TO_EXCLUDE]
                else:
                    selected_node_features = [name for name in all_node_features
                                             if name not in FEATURES_TO_EXCLUDE]

                if self.allowed_edge_features is not None:
                    selected_edge_features = [name for name in all_edge_features
                                             if name in self.allowed_edge_features and name not in FEATURES_TO_EXCLUDE]
                else:
                    selected_edge_features = [name for name in all_edge_features
                                             if name not in FEATURES_TO_EXCLUDE]

                num_nodes = len(first_snap['node_features'][all_node_features[0]])
                num_edges = len(first_snap['edge_features'][all_edge_features[0]])
                node_feat_dim = len(selected_node_features)
                edge_feat_dim = len(selected_edge_features)

                base_timestamp = current_timestamp - self.warmup_time
            else:
                num_nodes = node_history[0].shape[0]
                num_edges = edge_history[0].shape[0]
                node_feat_dim = node_history[0].shape[1]
                edge_feat_dim = edge_history[0].shape[1]
                base_timestamp = timestamps[0]

            pad_length = history_length - actual_length
            # Pad at the front with copies of the earliest snapshot (zeros if there is none)
            if actual_length > 0:
                node_padding = [node_history[0].copy() for _ in range(pad_length)]
                edge_padding = [edge_history[0].copy() for _ in range(pad_length)]
            else:
                node_padding = [np.zeros((num_nodes, node_feat_dim)) for _ in range(pad_length)]
                edge_padding = [np.zeros((num_edges, edge_feat_dim)) for _ in range(pad_length)]

            node_history = node_padding + node_history
            edge_history = edge_padding + edge_history
            # Padded relative timestamps are spaced 30 min apart
            timestamps = [base_timestamp - 30.0 * (i+1) for i in range(pad_length)][::-1] + timestamps

            earliest_time = snapshot_times_absolute[0] if snapshot_times_absolute else current_timestamp
            snapshot_times_absolute = [earliest_time] * pad_length + snapshot_times_absolute

        node_history_tensor = torch.FloatTensor(np.stack(node_history, axis=0))
        edge_history_tensor = torch.FloatTensor(np.stack(edge_history, axis=0))
        timestamp_tensor = torch.FloatTensor(timestamps)
        snapshot_times_tensor = torch.FloatTensor(snapshot_times_absolute)

        return {
            'node_history': node_history_tensor,
            'edge_history': edge_history_tensor,
            'history_timestamps': timestamp_tensor,
            'snapshot_times': snapshot_times_tensor,
            'has_temporal_history': True,
            'history_length': history_length,
            'actual_history_length': actual_length
        }

    def _precompute_graph_cache(self, verbose=True):
        """Stack the selected node/edge features of every snapshot once.

        Keyed by (sim_id, original_snapshot_idx). verbose=False silences progress output (workers).
        """
        import time

        self._graph_cache = {}

        first_snap = self.snapshots[0]
        all_node_features = sorted(first_snap['node_features'].keys())
        all_edge_features = sorted(first_snap['edge_features'].keys())

        if self.allowed_node_features is not None:
            selected_node_features = [name for name in all_node_features
                                     if name in self.allowed_node_features and name not in FEATURES_TO_EXCLUDE]
        else:
            selected_node_features = [name for name in all_node_features
                                     if name not in FEATURES_TO_EXCLUDE]

        if self.allowed_edge_features is not None:
            selected_edge_features = [name for name in all_edge_features
                                     if name in self.allowed_edge_features and name not in FEATURES_TO_EXCLUDE]
        else:
            selected_edge_features = [name for name in all_edge_features
                                     if name not in FEATURES_TO_EXCLUDE]

        start_time = time.time()
        for snap_idx, snap in enumerate(self.snapshots):
            cache_key = (snap['sim_id'], snap['original_snapshot_idx'])

            if cache_key in self._graph_cache:
                continue

            node_features_list = []
            for feat_name in selected_node_features:
                node_features_list.append(snap['node_features'][feat_name])
            node_feats = np.column_stack(node_features_list) if node_features_list else np.zeros((0, 0))

            edge_features_list = []
            for feat_name in selected_edge_features:
                edge_features_list.append(snap['edge_features'][feat_name])
            edge_feats = np.column_stack(edge_features_list) if edge_features_list else np.zeros((0, 0))

            self._graph_cache[cache_key] = {
                'node_features': node_feats,
                'edge_features': edge_feats,
                'edge_index': snap['edge_index'],
                'timestamp': snap['original_timestamp'],
                'original_snapshot_idx': snap['original_snapshot_idx']
            }

            if verbose and ((snap_idx + 1) % 50 == 0 or snap_idx == len(self.snapshots) - 1):
                elapsed = time.time() - start_time
                rate = (snap_idx + 1) / elapsed if elapsed > 0 else 0
                print(f"  Cached {snap_idx + 1}/{len(self.snapshots)} graphs ({rate:.1f} graphs/sec)", end='\r')

        if verbose:
            print()

    def __len__(self):
        return len(self.instance_indices)

    def _create_feature_mappings(self):
        """Feature name -> column index in the tensors of __getitem__ (same NODE/EDGE_FEATURES filtering)."""
        if not self.instance_indices and not (hasattr(self, 'loaded_from_preprocessed') and self.loaded_from_preprocessed):
            return

        if hasattr(self, 'loaded_from_preprocessed') and self.loaded_from_preprocessed and hasattr(self, 'instances') and len(self.instances) > 0:
            first_instance = self.instances[0]

            if hasattr(first_instance, 'edge_features'):
                all_edge_features = sorted([name for name in first_instance.edge_features.keys()
                                           if name not in FEATURES_TO_EXCLUDE])
                all_node_features = sorted([name for name in first_instance.node_features.keys()
                                           if name not in FEATURES_TO_EXCLUDE])
            else:
                all_edge_features = sorted([name for name in first_instance['graph_data']['edge_features'].keys()
                                           if name not in FEATURES_TO_EXCLUDE])
                all_node_features = sorted([name for name in first_instance['graph_data']['node_features'].keys()
                                           if name not in FEATURES_TO_EXCLUDE])

            if hasattr(self, 'allowed_edge_features') and self.allowed_edge_features is not None:
                edge_feature_names = [name for name in all_edge_features
                                     if name in self.allowed_edge_features]
            else:
                edge_feature_names = all_edge_features

            if hasattr(self, 'allowed_node_features') and self.allowed_node_features is not None:
                node_feature_names = [name for name in all_node_features
                                     if name in self.allowed_node_features]
            else:
                node_feature_names = all_node_features

            self.edge_feature_name_to_idx = {name: idx for idx, name in enumerate(edge_feature_names)}
            self.node_feature_name_to_idx = {name: idx for idx, name in enumerate(node_feature_names)}

            if self.debug:
                print(f"Edge feature mapping created from preprocessed data: "
                      f"{len(edge_feature_names)} features, "
                      f"avg_travel_time at index {self.edge_feature_name_to_idx.get('avg_travel_time', -1)}")
            return


    def __getitem__(self, idx):
        """Implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement __getitem__")


class LogisticsDeliveryDataset(BaseLogisticsDataset):
    """Delivery-time dataset; node/edge features restricted to NODE_FEATURES / EDGE_FEATURES."""

    def __init__(self,
                 simulation_dirs: Union[str, List[str], None] = None,
                 warmup_time: float = DEFAULT_WARMUP_TIME,
                 delta_t: float = 1440.0,
                 min_path_length: int = 0,
                 max_instances_per_snapshot: int = 5000,
                 include_temporal_history: bool = False,
                 history_length: int = 5,
                 debug: bool = False,
                 preprocessed_dir: str = None,
                 split: str = None,
                 max_delivery_threshold: float = None):
        """
        delta_t (minutes) is replaced by the value in the split metadata when present;
        min_path_length and max_instances_per_snapshot are unused. Other arguments as in
        BaseLogisticsDataset.
        """
        self.delta_t = delta_t
        self.min_path_length = min_path_length
        self.allowed_node_features = NODE_FEATURES
        self.allowed_edge_features = EDGE_FEATURES
        self.allowed_order_features = None
        self.max_instances_per_snapshot = max_instances_per_snapshot

        super().__init__(
            simulation_dirs=simulation_dirs,
            warmup_time=warmup_time,
            task="delivery",
            include_temporal_history=include_temporal_history,
            history_length=history_length,
            debug=debug,
            preprocessed_dir=preprocessed_dir,
            split=split,
            max_delivery_threshold=max_delivery_threshold
        )

        self._create_feature_mappings()

    def __getitem__(self, idx):
        """One instance as a dict of tensors; target is standardized with target_mean / target_std."""
        if self.loaded_from_preprocessed:
            instance = self.instances[idx]

            all_node_features = sorted(instance.node_features.keys())
            all_edge_features = sorted(instance.edge_features.keys())

            if self.allowed_node_features is not None:
                selected_node_features = [name for name in all_node_features
                                         if name in self.allowed_node_features and name not in FEATURES_TO_EXCLUDE]
            else:
                selected_node_features = [name for name in all_node_features
                                         if name not in FEATURES_TO_EXCLUDE]

            if self.allowed_edge_features is not None:
                selected_edge_features = [name for name in all_edge_features
                                         if name in self.allowed_edge_features and name not in FEATURES_TO_EXCLUDE]
            else:
                selected_edge_features = [name for name in all_edge_features
                                         if name not in FEATURES_TO_EXCLUDE]

            if selected_node_features:
                node_feature_tensor = torch.FloatTensor(
                    np.stack([instance.node_features[name] for name in selected_node_features], axis=1)
                )
            else:
                num_nodes = len(instance.node_features[all_node_features[0]])
                node_feature_tensor = torch.FloatTensor(np.zeros((num_nodes, 0)))

            if selected_edge_features:
                edge_feature_tensor = torch.FloatTensor(
                    np.stack([instance.edge_features[name] for name in selected_edge_features], axis=1)
                )
            else:
                num_edges = len(instance.edge_features[all_edge_features[0]])
                edge_feature_tensor = torch.FloatTensor(np.zeros((num_edges, 0)))

            edge_index_tensor = torch.LongTensor(instance.edge_index)

            path_edge_indices = torch.LongTensor(instance.metadata['path_edge_indices'])

            order_features = torch.FloatTensor([
                float(instance.metadata['order_size']),
                float(instance.metadata['order_urgency']),
                float(instance.metadata['time_delta'])
            ])

            target = (instance.actual_delivery_time - self.target_mean) / self.target_std
            target_tensor = torch.FloatTensor([target])

            data_dict = {
                'node_features': node_feature_tensor,
                'edge_features': edge_feature_tensor,
                'edge_index': edge_index_tensor,
                'path_edge_indices': path_edge_indices,
                'order_path_edge_indices': [path_edge_indices],
                'order_features': order_features.unsqueeze(0),  # (1, 3): size, urgency, time_delta
                'target': target_tensor,
                'order_id': instance.order_id,
                't0': torch.tensor(instance.order_creation_time - self.warmup_time, dtype=torch.float32),
                'snapshot_time': torch.tensor(float(instance.metadata['snapshot_time']) - self.warmup_time, dtype=torch.float32),
                'simulation_id': instance.sim_id,
                'target_mean': self.target_mean,
                'target_std': self.target_std
            }

            # Per-hop targets, with path_node_ids to match them to path positions (not a model input)
            path_node_ids = instance.metadata['path_nodes']

            if hasattr(instance, 'partial_arrival_times') and instance.partial_arrival_times is not None:
                if 'partial_targets' not in data_dict:
                    data_dict['partial_targets'] = {}
                data_dict['partial_targets']['partial_arrival_times'] = instance.partial_arrival_times
                data_dict['partial_targets']['path_node_ids'] = path_node_ids
            if hasattr(instance, 'partial_exit_times') and instance.partial_exit_times is not None:
                if 'partial_targets' not in data_dict:
                    data_dict['partial_targets'] = {}
                data_dict['partial_targets']['partial_exit_times'] = instance.partial_exit_times
                data_dict['partial_targets']['path_node_ids'] = path_node_ids
            if hasattr(instance, 'edge_traversal_times') and instance.edge_traversal_times is not None:
                if 'partial_targets' not in data_dict:
                    data_dict['partial_targets'] = {}
                data_dict['partial_targets']['edge_traversal_times'] = instance.edge_traversal_times

            if self.include_temporal_history:
                if self.snapshots and len(self.snapshots) > 0:
                    temporal_data = self._extract_temporal_history_preprocessed(
                        instance.snapshot_idx,
                        instance.sim_id,
                        self.history_length
                    )
                    data_dict['temporal_history'] = temporal_data
                else:
                    data_dict['temporal_history'] = None

            return data_dict

    def get_statistics(self) -> Dict[str, Any]:
        """Instance count and path-length / delivery-time summaries."""
        if self.loaded_from_preprocessed:
            if not self.instances:
                return {'num_instances': 0}

            path_lengths = [len(inst.path) for inst in self.instances]
            delivery_times = [inst.actual_delivery_time for inst in self.instances]

            return {
                'num_instances': len(self.instances),
                'num_snapshots': len(self.snapshots) if hasattr(self, 'snapshots') else 0,
                'path_length': {
                    'min': min(path_lengths) if path_lengths else 0,
                    'max': max(path_lengths) if path_lengths else 0,
                    'mean': np.mean(path_lengths) if path_lengths else 0,
                    'std': np.std(path_lengths) if path_lengths else 0
                },
                'delivery_time': {
                    'min': min(delivery_times) if delivery_times else 0,
                    'max': max(delivery_times) if delivery_times else 0,
                    'mean': np.mean(delivery_times) if delivery_times else 0,
                    'std': np.std(delivery_times) if delivery_times else 0
                }
            }
        else:
            if not self.instance_indices:
                return {'num_instances': 0}

            total_snapshots = sum(len(sim_data.get('snapshots', []))
                                 for sim_data in self.simulations.values())

            path_lengths = [len(idx_meta['path_nodes']) for idx_meta in self.instance_indices]
            delivery_times = [idx_meta['actual_delivery_time'] for idx_meta in self.instance_indices]
            time_deltas = [idx_meta['time_delta'] for idx_meta in self.instance_indices]

            return {
                'num_instances': len(self.instance_indices),
                'num_snapshots': total_snapshots,
                'path_length': {
                    'min': min(path_lengths) if path_lengths else 0,
                    'max': max(path_lengths) if path_lengths else 0,
                    'mean': np.mean(path_lengths) if path_lengths else 0,
                    'std': np.std(path_lengths) if path_lengths else 0
                },
                'delivery_time': {
                    'min': min(delivery_times) if delivery_times else 0,
                    'max': max(delivery_times) if delivery_times else 0,
                    'mean': np.mean(delivery_times) if delivery_times else 0,
                    'std': np.std(delivery_times) if delivery_times else 0
                },
                'time_delta': {
                    'min': min(time_deltas) if time_deltas else 0,
                    'max': max(time_deltas) if time_deltas else 0,
                    'mean': np.mean(time_deltas) if time_deltas else 0,
                    'std': np.std(time_deltas) if time_deltas else 0
                },
                'orders_per_snapshot': {
                    'mean': len(self.instance_indices) / total_snapshots if total_snapshots else 0,
                    'total': len(self.instance_indices)
                }
            }

    @staticmethod
    def collate_fn(batch_list):
        """A single sample is returned as is, several as a list."""
        if len(batch_list) == 1:
            return batch_list[0]

        return batch_list


__all__ = [
    'BaseLogisticsDataset',
    'LogisticsDeliveryDataset',
    'DeliveryTimeInstance',
    'TemporalSplitConfig',
    'DEFAULT_WARMUP_TIME',
    'FEATURES_TO_EXCLUDE',
]
