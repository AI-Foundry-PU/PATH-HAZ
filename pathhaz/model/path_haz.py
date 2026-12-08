"""PATH-HAZ model."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GraphConv, NNConv, GINEConv
from torch_geometric.data import Data, Batch
from typing import Dict, List, Tuple, Optional, Union, Literal
import numpy as np
from collections import defaultdict
import math
from pathhaz.model.model import FeatureNormalizer


class TemporalGNNEncoder(nn.Module):
    """Snapshot encoder GNN_λ: each snapshot 𝒢_w(t) is encoded independently, H_w(t) = GNN(𝒢_w(t))."""

    def __init__(self,
                 node_feature_dim: int,
                 edge_feature_dim: int,
                 node_embedding_dim: int = 128,
                 edge_embedding_dim: int = 64,
                 gnn_hidden_dim: int = 256,
                 num_gnn_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()

        self.gnn_layers = nn.ModuleList()
        self.gnn_projections = nn.ModuleList()  # residual projections

        for i in range(num_gnn_layers):
            if i == 0:
                in_dim = node_embedding_dim
                out_dim = gnn_hidden_dim
            else:
                in_dim = gnn_hidden_dim
                out_dim = gnn_hidden_dim

            gnn_layer = GATv2Conv(
                in_channels=in_dim,
                out_channels=out_dim // num_heads if i < num_gnn_layers - 1 else out_dim,
                heads=num_heads if i < num_gnn_layers - 1 else 1,
                edge_dim=edge_embedding_dim,
                concat=True if i < num_gnn_layers - 1 else False,
                dropout=dropout,
                bias=True
            )
            self.gnn_layers.append(gnn_layer)

            if in_dim != out_dim:
                projection = nn.Linear(in_dim, out_dim, bias=False)
                nn.init.xavier_uniform_(projection.weight, gain=1.0)
            else:
                projection = nn.Identity()
            self.gnn_projections.append(projection)

        self.gnn_layer_norms = nn.ModuleList([
            nn.LayerNorm(gnn_hidden_dim) for _ in range(num_gnn_layers)
        ])
        self.edge_updates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gnn_hidden_dim * 2 + edge_embedding_dim, gnn_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(gnn_hidden_dim, edge_embedding_dim)
            ) for _ in range(num_gnn_layers)
        ])

        # Input embeddings of the raw node / edge features
        self.static_embedding = nn.ModuleDict({
            'node': nn.Sequential(
                nn.Linear(node_feature_dim, node_embedding_dim // 2),
                nn.LayerNorm(node_embedding_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(node_embedding_dim // 2, node_embedding_dim),
                nn.LayerNorm(node_embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            ),
            'edge': nn.Sequential(
                nn.Linear(edge_feature_dim, edge_embedding_dim // 2),
                nn.LayerNorm(edge_embedding_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(edge_embedding_dim // 2, edge_embedding_dim),
                nn.LayerNorm(edge_embedding_dim),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5)
            )
        })

        self.num_gnn_layers = num_gnn_layers
        self.dropout = dropout

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.static_embedding.values():
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight, gain=1.5)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

        # attribute names differ across PyG versions
        for layer in self.gnn_layers:
            try:
                if hasattr(layer, 'lin_src') and layer.lin_src is not None:
                    nn.init.xavier_uniform_(layer.lin_src.weight, gain=1.0)
                if hasattr(layer, 'lin_dst') and layer.lin_dst is not None:
                    nn.init.xavier_uniform_(layer.lin_dst.weight, gain=1.0)
                if hasattr(layer, 'lin_edge') and layer.lin_edge is not None:
                    nn.init.xavier_uniform_(layer.lin_edge.weight, gain=1.0)
                if hasattr(layer, 'lin') and layer.lin is not None:
                    nn.init.xavier_uniform_(layer.lin.weight, gain=1.0)
            except AttributeError:
                pass

            try:
                if hasattr(layer, 'att_src') and layer.att_src is not None:
                    nn.init.xavier_uniform_(layer.att_src, gain=1.0)
                if hasattr(layer, 'att_dst') and layer.att_dst is not None:
                    nn.init.xavier_uniform_(layer.att_dst, gain=1.0)
            except AttributeError:
                pass


    def process_graph_structure(self,
                               node_embeddings: torch.Tensor,
                               edge_embeddings: torch.Tensor,
                               edge_index: torch.Tensor):
        """Residual GATv2 layers with edge updates; returns node [N, D_gnn] and edge [E, D_edge] features."""
        x = node_embeddings
        edge_attr = edge_embeddings

        for i, (gnn_layer, projection, layer_norm) in enumerate(
            zip(self.gnn_layers, self.gnn_projections, self.gnn_layer_norms)
        ):
            residual = projection(x)

            x = gnn_layer(x, edge_index, edge_attr=edge_attr)

            x = x + residual
            x = layer_norm(x)

            if i < self.num_gnn_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout * 0.5, training=self.training)

            if hasattr(self, 'edge_updates'):
                src, dst = edge_index
                edge_input = torch.cat([x[src], x[dst], edge_attr], dim=-1)
                edge_attr = self.edge_updates[i](edge_input)

        return x, edge_attr

    def forward(self,
                node_features_snapshots: List[torch.Tensor],
                edge_features_snapshots: List[torch.Tensor],
                edge_index: torch.Tensor,
                return_per_snapshot: bool = False):
        """
        Encode snapshots given as lists of [N, D_n] node and [E, D_e] edge features on a shared edge_index [2, E].

        return_per_snapshot=True encodes all T snapshots in one pass -> [T, N, D_gnn], [T, E, D_edge];
        otherwise only the last snapshot is encoded -> [N, D_gnn], [E, D_edge].
        """
        T = len(node_features_snapshots)
        if T == 0:
            raise ValueError("No snapshots provided")

        if return_per_snapshot:
            N = node_features_snapshots[0].size(0)
            E = edge_features_snapshots[0].size(0)
            device = edge_index.device

            node_feats_all = torch.cat(node_features_snapshots, dim=0)
            edge_feats_all = torch.cat(edge_features_snapshots, dim=0)

            node_emb_all = self.static_embedding['node'](node_feats_all)
            edge_emb_all = self.static_embedding['edge'](edge_feats_all)

            # disjoint union of the T snapshots: snapshot t gets node offset t*N
            per_E = edge_index.size(1)
            offsets = (torch.arange(T, device=device)
                       .repeat_interleave(per_E) * N)
            edge_index_batched = edge_index.repeat(1, T) + offsets.unsqueeze(0)

            node_out_all, edge_out_all = self.process_graph_structure(
                node_emb_all, edge_emb_all, edge_index_batched
            )

            node_embs_snap = node_out_all.view(T, N, -1).contiguous()
            edge_feats_snap = edge_out_all.view(T, E, -1).contiguous()

            return node_embs_snap, edge_feats_snap
        else:
            node_emb = self.static_embedding['node'](node_features_snapshots[-1])
            edge_emb = self.static_embedding['edge'](edge_features_snapshots[-1])

            node_output, edge_output = self.process_graph_structure(
                node_emb, edge_emb, edge_index
            )

            return node_output, edge_output


class ZPointHead(nn.Module):
    """
    Regression head T̂ = MLP(z_{2K-1}) on the final path state.

    output_mode: 'linear' (raw output, for normalized targets), 'softplus' (T̂ ≥ 0),
    'sigmoid' (max_time * sigmoid, bounded).
    """

    def __init__(
        self,
        state_dim: int,
        hidden: tuple = (128, 64),
        dropout: float = 0.1,
        max_time: float = 7 * 1440.0,
        output_mode: str = 'linear',
    ):
        super().__init__()
        self.max_time = max_time
        self.output_mode = output_mode

        assert output_mode in ['sigmoid', 'linear', 'softplus'], \
            f"output_mode must be 'sigmoid', 'linear', or 'softplus', got {output_mode}"

        layers = []
        prev_dim = state_dim
        for h_dim in hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                if self.output_mode == 'sigmoid':
                    nn.init.xavier_uniform_(m.weight, gain=0.8)
                    nn.init.zeros_(m.bias)
                else:
                    nn.init.xavier_uniform_(m.weight, gain=0.8)
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [d_z] or [B, d_z] -> prediction [] or [B]."""
        if z.dim() == 1:
            z = z.unsqueeze(0)
            was_1d = True
        else:
            was_1d = False

        raw = self.mlp(z).squeeze(-1)

        if self.output_mode == 'sigmoid':
            pred = self.max_time * torch.sigmoid(raw)
        elif self.output_mode == 'linear':
            pred = raw
        elif self.output_mode == 'softplus':
            pred = F.softplus(raw)
        else:
            pred = raw

        if was_1d:
            pred = pred.squeeze(0)

        return pred


class ConditionalAttentionHead(nn.Module):
    """
    Stage-wise conditional hazard head and path composition (T = number of time bins, M in the paper).

    For step i and start bin j:
      step embedding  f^θ_{j,i} = MLP^θ(z_{i-1}, jδ, H̃_j, O), H̃_j = cross-attention over the snapshots
      hazard          q^{(i)}_{k|j} = σ(MLP_φ(jδ, (k-j)δ, ξ(t_0 + jδ), f^θ_{j,i}))
      conditional PMF p^{(i)}_{m|j} = q^{(i)}_{m|j} ∏_{j<k<m} (1 - q^{(i)}_{k|j})
      marginal        p^{(i)}_m = Σ_j p^{(i)}_{m|j} p^{(i-1)}_j
      path state      z_i = z_{i-1} + ζ(W Σ_j p^{(i-1)}_j f^θ_{j,i} + b)
    In the code the hazard is `p` and the conditional PMF matrix is `q` ([B, T, T], q_matrices).
    """

    def __init__(self,
                 state_dim: int,
                 order_dim: int,
                 gnn_hidden_dim: int,
                 edge_input_dim: int,
                 node_stage_feat_dim: int,
                 edge_stage_feat_dim: int,
                 num_time_bins: int = 200,
                 max_time: float = 8*1440.0,
                 bin_edges: Optional[torch.Tensor] = None,
                 closed_world: bool = True,
                 hazard_init_mean_minutes: Optional[float] = None,
                 use_monotonic_state: bool = True,
                 include_node_dwell: bool = True,
                 snapshot_mode: str = 'cross_attention',
                 temporal_encoder=None,
                 hazard_mlp_hidden_dims: list = None,
                 feature_mlp_hidden_dims: list = None,
                 node_normalizer=None,
                 edge_normalizer=None,
                 include_t0_in_hazard: bool = True,
                 hazard_mlp_mode: str = 'new',
                 use_stage_position: bool = True,
                 weather_attention_dim: int = 16,
                 use_snapshot_age: bool = False,
                 use_bin_relative_age: bool = False,
                 use_candidate_tod_in_query: bool = False):
        """
        Args:
            edge_input_dim: dimension of the encoded edge features.
            node_stage_feat_dim / edge_stage_feat_dim: size of f^θ for visit / traversal steps.
            bin_edges: optional [T+1] non-uniform bin edges; overrides num_time_bins and max_time.
            closed_world: add each conditional-PMF row's missing mass to the last bin (rows sum to 1).
            hazard_init_mean_minutes: if set, the hazard bias is initialised for this mean step duration.
            use_monotonic_state: Softplus on the state increment (Δz ≥ 0).
            include_t0_in_hazard: feed ξ(t_0 + jδ) (week and day position) to the hazard MLP.
            use_stage_position: 2-dim initial/intermediate/final tag on visit steps.
            weather_attention_dim: attention dimension d_a.
        """
        super().__init__()

        if hazard_mlp_hidden_dims is None:
            hazard_mlp_hidden_dims = [128, 64]
        if feature_mlp_hidden_dims is None:
            feature_mlp_hidden_dims = []

        self.state_dim = state_dim
        self.order_dim = order_dim
        self.gnn_hidden_dim = gnn_hidden_dim
        self.edge_input_dim = edge_input_dim
        self.node_stage_feat_dim = node_stage_feat_dim
        self.edge_stage_feat_dim = edge_stage_feat_dim
        self.include_node_dwell = include_node_dwell
        self.snapshot_mode = snapshot_mode
        self.temporal_encoder = temporal_encoder
        self.use_monotonic_state = use_monotonic_state
        self.node_normalizer = node_normalizer
        self.edge_normalizer = edge_normalizer
        self.include_t0_in_hazard = include_t0_in_hazard
        self.hazard_mlp_mode = hazard_mlp_mode
        self.closed_world = closed_world
        # The initial/intermediate/final tag depends on the total path length, so a step's inputs
        # depend on the untraversed suffix (breaks prefix equivariance). False gives the step
        # embedding of Algorithm 1, which conditions the visit branch only on the step type g(i).
        self.use_stage_position = use_stage_position

        self.weather_attention_dim = weather_attention_dim

        self.use_snapshot_age = use_snapshot_age
        self._age_key_extra = 1 if use_snapshot_age else 0
        self.use_candidate_tod_in_query = use_candidate_tod_in_query
        self._cand_tod_query_extra = 1 if use_candidate_tod_in_query else 0
        self.use_bin_relative_age = use_bin_relative_age

        if bin_edges is None:
            edges = torch.linspace(0.0, max_time, steps=num_time_bins + 1)
        else:
            edges = bin_edges.detach().float()
            num_time_bins = edges.numel() - 1
            max_time = float(edges[-1])

        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = edges[1:] - edges[:-1]

        self.num_time_bins = num_time_bins
        self.max_time = max_time
        self.delta_t = max_time / num_time_bins  # average bin width

        self.register_buffer('time_edges', edges)
        self.register_buffer('time_grid', centers)
        self.register_buffer('bin_widths', widths)

        if snapshot_mode != 'cross_attention':
            raise ValueError(f"snapshot_mode must be 'cross_attention', got {snapshot_mode}")

        if snapshot_mode == 'cross_attention':
            cross_attn_query_dim = state_dim + 1 + order_dim + 1 + self._cand_tod_query_extra  # z + time + O + stage_type [+ cand_tod]
            cross_attn_key_dim = gnn_hidden_dim + 1 + self._age_key_extra  # H + tod [+ age]
            cross_attn_key_dim_edge = edge_input_dim + 1 + self._age_key_extra  # edge + tod [+ age]
            age_str = " + snapshot age" if use_snapshot_age else ""
            ctod_str = " + candidate time of day" if use_candidate_tod_in_query else ""
            print(f"[ConditionalAttentionHead] cross-attention{age_str}{ctod_str}: "
                  f"query_dim={cross_attn_query_dim}, key_dim(node)={cross_attn_key_dim}, "
                  f"key_dim(edge)={cross_attn_key_dim_edge}, attn_dim={weather_attention_dim}")
            self.cross_attn_query_proj = nn.Linear(cross_attn_query_dim, weather_attention_dim)
            self.cross_attn_key_proj = nn.Linear(cross_attn_key_dim, weather_attention_dim)
            self.cross_attn_value_proj_node = nn.Linear(gnn_hidden_dim, gnn_hidden_dim)
            self.cross_attn_value_proj_edge = nn.Linear(edge_input_dim, edge_input_dim)
            self.cross_attn_key_proj_edge = nn.Linear(cross_attn_key_dim_edge, weather_attention_dim)
            self.cross_attn_scale = weather_attention_dim ** 0.5

        if snapshot_mode == 'cross_attention' and use_bin_relative_age:
            # additive attention bias from the bin-to-snapshot relative age; zero output layer = no-op at init
            self.cross_attn_age_bias = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, 1)
            )
            nn.init.zeros_(self.cross_attn_age_bias[-1].weight)
            nn.init.zeros_(self.cross_attn_age_bias[-1].bias)
            print(f"[ConditionalAttentionHead] cross_attention: bin_relative_age bias enabled")

        # f^θ for visit steps: (z_{i-1}, jδ, H̃_j, O [, position tag]);
        # the position tag is a drop-last one-hot of initial/intermediate/final (2 dims)
        stage_position_dim = 2 if use_stage_position else 0
        self.stage_position_dim = stage_position_dim
        node_feat_mlp_input_dim = state_dim + 1 + gnn_hidden_dim + order_dim + stage_position_dim
        self.node_feat_mlp = self._build_feature_mlp(
            node_feat_mlp_input_dim, node_stage_feat_dim, feature_mlp_hidden_dims
        )

        # f^θ for traversal steps: (z_{i-1}, jδ, H̃_j^edge, O)
        edge_feat_mlp_input_dim = state_dim + 1 + edge_input_dim + order_dim
        self.edge_feat_mlp = self._build_feature_mlp(
            edge_feat_mlp_input_dim, edge_stage_feat_dim, feature_mlp_hidden_dims
        )

        # (W_z, b_z) projecting the averaged step embedding to Δz; Softplus as ζ gives Δz ≥ 0
        if use_monotonic_state:
            self.node_delta_proj = nn.Sequential(
                nn.Linear(node_stage_feat_dim, state_dim),
                nn.Softplus()
            )
            self.edge_delta_proj = nn.Sequential(
                nn.Linear(edge_stage_feat_dim, state_dim),
                nn.Softplus()
            )
        else:
            self.node_delta_proj = nn.Sequential(
                nn.Linear(node_stage_feat_dim, state_dim)
            )
            self.edge_delta_proj = nn.Sequential(
                nn.Linear(edge_stage_feat_dim, state_dim)
            )

        # small init keeps the early state increments small
        for m in (self.node_delta_proj, self.edge_delta_proj):
            nn.init.xavier_uniform_(m[0].weight, gain=0.5)
            nn.init.zeros_(m[0].bias)

        # Hazard MLP φ input: (jδ, (k-j)δ) [+ ξ(t_0 + jδ): week, day] + f^θ_{j,i}
        if hazard_mlp_mode != 'new':
            raise ValueError(f"hazard_mlp_mode must be 'new', got {hazard_mlp_mode}")

        time_features = 2
        t0_dim = 2 if include_t0_in_hazard else 0

        self.hazard_mlp_node = self._build_hazard_mlp(
            time_features + t0_dim + node_stage_feat_dim, hazard_mlp_hidden_dims
        )

        self.hazard_mlp_edge = self._build_hazard_mlp(
            time_features + t0_dim + edge_stage_feat_dim, hazard_mlp_hidden_dims
        )

        if hazard_init_mean_minutes is not None:
            if isinstance(hazard_init_mean_minutes, bool):
                raise ValueError(
                    "hazard_init_mean_minutes must be a mean duration in minutes (e.g. 1800) or None, got a bool."
                )

            import math
            w_med = float(widths.median().item())

            # per-bin hazard p0 ≈ (median bin width) / (mean duration)
            p0_base = w_med / float(hazard_init_mean_minutes)

            # closed world: require (1-p0)^T < 0.01, i.e. p0 > 1 - 0.01^(1/T), so little mass reaches the last bin
            if self.closed_world:
                tail_target = 0.01
                p0_min = 1.0 - math.pow(tail_target, 1.0 / num_time_bins)
                p0 = max(p0_min, p0_base)
                adjustment = "boosted" if p0 > p0_base else "base"
            else:
                p0 = p0_base
                adjustment = "base"

            p0 = max(1e-3, min(0.30, p0))

            b0 = math.log(p0 / (1.0 - p0))
            print(f"[ConditionalAttentionHead Init] hazard init: mean duration {hazard_init_mean_minutes:.1f} min, "
                  f"median bin width {w_med:.1f} min, base p0 {p0_base:.4f}")
            if self.closed_world:
                print(f"  closed-world min p0 {p0_min:.4f} ((1-p0)^{num_time_bins} < {tail_target})")
            print(f"  p0 {p0:.4f} [{adjustment}], bias b0 {b0:.4f}, "
                  f"expected row sum {1.0 - math.pow(1.0 - p0, num_time_bins):.3f}")
            with torch.no_grad():
                self.hazard_mlp_node[-1].bias.fill_(b0)
                self.hazard_mlp_edge[-1].bias.fill_(b0)

                # hazards at all-zero inputs
                sample_input_node = torch.zeros(10, self.hazard_mlp_node[0].in_features)
                sample_input_edge = torch.zeros(10, self.hazard_mlp_edge[0].in_features)
                sample_logits_node = self.hazard_mlp_node(sample_input_node).squeeze(-1)
                sample_logits_edge = self.hazard_mlp_edge(sample_input_edge).squeeze(-1)
                sample_p_node = torch.sigmoid(sample_logits_node)
                sample_p_edge = torch.sigmoid(sample_logits_edge)

                print(f"  zero-input hazard: node mean={sample_p_node.mean():.4f} std={sample_p_node.std():.4f}, "
                      f"edge mean={sample_p_edge.mean():.4f} std={sample_p_edge.std():.4f}")
                if abs(sample_p_node.mean().item() - p0) > 0.005:
                    print(f"  Warning: zero-input node hazard {sample_p_node.mean():.4f} differs from p0 {p0:.4f}")
        else:
            print("[ConditionalAttentionHead Init] No hazard calibration (hazard_init_mean_minutes is None); default initialization.")

        # all (j, k) pairs with k > j
        j_indices = torch.arange(num_time_bins).unsqueeze(1).expand(num_time_bins, num_time_bins)
        k_indices = torch.arange(num_time_bins).unsqueeze(0).expand(num_time_bins, num_time_bins)
        valid_mask = k_indices > j_indices
        j_valid = j_indices[valid_mask]
        k_valid = k_indices[valid_mask]
        self.register_buffer('j_valid_cache', j_valid)
        self.register_buffer('k_valid_cache', k_valid)

        # bin centers scaled to [-1, 1]
        time_scaled = 2.0 * (centers / self.max_time) - 1.0
        self.register_buffer('time_scaled', time_scaled)

        triu_mask = torch.triu(torch.ones(num_time_bins, num_time_bins, dtype=torch.bool), diagonal=1)
        self.register_buffer('triu_mask', triu_mask)

    def _encode_t0_features_batched(self, t0: torch.Tensor) -> torch.Tensor:
        """ξ(t): [B] absolute minutes -> [B, 2] position within the week and within the day, in [0, 1)."""
        day_of_week = torch.remainder(t0, 7 * 1440) / (7 * 1440)

        time_of_day = torch.remainder(t0, 1440) / 1440

        return torch.stack([day_of_week, time_of_day], dim=1)


    def _time_to_bin(self, t: torch.Tensor) -> torch.Tensor:
        """Bin index in [0, T-1] of continuous times t (any shape), from time_edges."""
        idx = torch.bucketize(t.float().reshape(-1), self.time_edges, right=True) - 1
        return idx.clamp(0, self.num_time_bins - 1).reshape(t.shape)

    def _build_feature_mlp(self, input_dim: int, output_dim: int, hidden_dims: list) -> nn.Module:
        """Step-embedding MLP f^θ (Linear/ReLU, no LayerNorm); Δz ≥ 0 comes from the delta projection."""
        if not hidden_dims:
            return nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.ReLU(),
                nn.Linear(output_dim, output_dim)
            )

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        return nn.Sequential(*layers)

    def _build_hazard_mlp(self, input_dim: int, hidden_dims: list) -> nn.Module:
        """Hazard MLP φ (Linear/ReLU) -> one logit."""
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        mlp = nn.Sequential(*layers)

        # Hidden gain 0.5 and output gain 0.2: smaller gains give hazards that barely vary across samples
        for i, layer in enumerate(mlp):
            if isinstance(layer, nn.Linear) and i < len(mlp) - 1:
                nn.init.xavier_uniform_(layer.weight, gain=0.5)
                nn.init.constant_(layer.bias, 0.0)

        nn.init.xavier_uniform_(mlp[-1].weight, gain=0.2)
        nn.init.constant_(mlp[-1].bias, -4.5)

        return mlp

    def _compute_cross_attention_batched(self,
                                          grid_times: torch.Tensor,
                                          t0: torch.Tensor,
                                          snapshot_times: torch.Tensor,
                                          node_embs_snap: torch.Tensor,
                                          edge_feats_snap: torch.Tensor,
                                          z_prev: torch.Tensor,
                                          order_features: torch.Tensor,
                                          stage_type: str,
                                          node_idx: torch.Tensor = None,
                                          edge_idx: torch.Tensor = None) -> torch.Tensor:
        """
        Graph context H̃_j: cross-attention of each grid bin j over the L snapshots of the current node/edge.

        Query [z_{i-1}; jδ; O; step type (; candidate ToD)], key [snapshot embedding;
        snapshot ToD (; age)], value = projected snapshot embedding.
        Shapes: grid_times [T], t0 [B], snapshot_times [B, L] (0 = padding), node_embs_snap [B, L, N, D_gnn],
        edge_feats_snap [B, L, E, D_edge]. Returns [B, T, D].
        """
        device = grid_times.device
        B = t0.size(0)
        T = grid_times.numel()
        L = snapshot_times.size(1)
        b_arange = torch.arange(B, device=device)

        time_scaled = (2.0 * (grid_times / self.max_time) - 1.0).to(device)
        stage_val = 1.0 if stage_type == 'node' else 0.0
        stage_indicator = torch.full((B, T, 1), stage_val, device=device)

        query_parts = [
            z_prev.unsqueeze(1).expand(B, T, -1),
            time_scaled.view(1, T, 1).expand(B, T, 1),
            order_features.unsqueeze(1).expand(B, T, -1),
            stage_indicator,
        ]

        # candidate time of day, on the same scale as the snapshot ToD in the keys
        if self.use_candidate_tod_in_query:
            abs_grid_b = t0.unsqueeze(1) + grid_times.unsqueeze(0)
            cand_tod = ((abs_grid_b % 1440.0) / 1440.0).unsqueeze(-1)
            query_parts.append(cand_tod)

        query_input = torch.cat(query_parts, dim=-1)
        queries = self.cross_attn_query_proj(query_input.reshape(B*T, -1)).reshape(B, T, -1)  # [B, T, d_a]

        snap_tod = ((snapshot_times % 1440.0) / 1440.0).unsqueeze(-1)

        if self.use_snapshot_age:
            snap_age = ((t0.unsqueeze(1) - snapshot_times) / self.max_time).clamp(min=0).unsqueeze(-1)

        if stage_type == 'node':
            idx_clamped = node_idx.clamp(min=0) if node_idx is not None else torch.zeros(B, device=device, dtype=torch.long)
            snap_feats = node_embs_snap[b_arange.unsqueeze(1),
                                         torch.arange(L, device=device).unsqueeze(0).expand(B, L),
                                         idx_clamped.unsqueeze(1).expand(B, L), :]  # [B, L, D_gnn]
            key_parts = [snap_feats, snap_tod]
            if self.use_snapshot_age:
                key_parts.append(snap_age)
            key_input = torch.cat(key_parts, dim=-1)
            keys = self.cross_attn_key_proj(key_input.reshape(B*L, -1)).reshape(B, L, -1)  # [B, L, d_a]
            values = self.cross_attn_value_proj_node(snap_feats.reshape(B*L, -1)).reshape(B, L, -1)  # [B, L, D_gnn]
        else:
            idx_clamped = edge_idx.clamp(min=0) if edge_idx is not None else torch.zeros(B, device=device, dtype=torch.long)
            snap_feats = edge_feats_snap[b_arange.unsqueeze(1),
                                          torch.arange(L, device=device).unsqueeze(0).expand(B, L),
                                          idx_clamped.unsqueeze(1).expand(B, L), :]  # [B, L, D_edge]
            key_parts = [snap_feats, snap_tod]
            if self.use_snapshot_age:
                key_parts.append(snap_age)
            key_input = torch.cat(key_parts, dim=-1)
            keys = self.cross_attn_key_proj_edge(key_input.reshape(B*L, -1)).reshape(B, L, -1)  # [B, L, d_a]
            values = self.cross_attn_value_proj_edge(snap_feats.reshape(B*L, -1)).reshape(B, L, -1)  # [B, L, D_edge]

        attn_scores = torch.bmm(queries, keys.transpose(1, 2)) / self.cross_attn_scale  # [B, T, L]

        if self.use_bin_relative_age:
            abs_grid = t0.unsqueeze(1) + grid_times.unsqueeze(0)
            bin_rel_age = (abs_grid.unsqueeze(2) - snapshot_times.unsqueeze(1)) / self.max_time
            bin_rel_age = bin_rel_age.clamp(min=0)
            age_bias = self.cross_attn_age_bias(bin_rel_age.unsqueeze(-1)).squeeze(-1)
            attn_scores = attn_scores + age_bias

        # padded snapshots (time 0) are masked out
        valid = (snapshot_times != 0)
        if not valid.all():
            attn_scores = attn_scores.masked_fill(~valid.unsqueeze(1), float('-inf'))

        alpha = F.softmax(attn_scores, dim=-1)  # [B, T, L]
        # a sample without valid snapshots gets softmax over all -inf = NaN; set its weights to 0
        alpha = alpha.nan_to_num(nan=0.0)
        hist_feats = torch.bmm(alpha, values)  # [B, T, D]

        return hist_feats

    def _compute_upstream_features_batched(
        self,
        z_prev: torch.Tensor,
        order_features: torch.Tensor,
        node_embs_snap: torch.Tensor,
        edge_feats_snap: torch.Tensor,
        snapshot_times: torch.Tensor,
        t0: torch.Tensor,
        stage_type: str,
        node_idx: torch.Tensor = None,
        edge_idx: torch.Tensor = None,
        active: torch.Tensor = None,
        stage_position: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Step embeddings f^θ_{j,i} for every start bin j: [B, T, feat_dim].

        z_prev [B, state_dim], order_features [B, order_dim], node_idx / edge_idx [B] (-1 = none),
        active [B] bool, stage_position [B, 2] (visit steps only).
        """
        device = z_prev.device
        B = z_prev.size(0)
        T = self.time_grid.numel()

        if self.snapshot_mode != 'cross_attention':
            raise NotImplementedError('snapshot_mode must be cross_attention')

        hist_feats = self._compute_cross_attention_batched(
            self.time_grid, t0, snapshot_times,
            node_embs_snap, edge_feats_snap,
            z_prev, order_features, stage_type,
            node_idx=node_idx, edge_idx=edge_idx)
        if stage_type == 'node':
            idx = node_idx.clone() if node_idx is not None else torch.full((B,), -1, device=device, dtype=torch.long)
        else:
            idx = edge_idx.clone() if edge_idx is not None else torch.full((B,), -1, device=device, dtype=torch.long)

        # zero the graph context of invalid / inactive samples
        valid = (idx >= 0)
        if active is not None:
            valid = valid & active
        hist_feats = hist_feats * valid.view(B, 1, 1)

        z_prev_exp = z_prev.unsqueeze(1).expand(B, T, -1)
        order_exp = order_features.unsqueeze(1).expand(B, T, -1)
        time_scaled = (2.0 * (self.time_grid / self.max_time) - 1.0).to(device)
        time_exp = time_scaled.view(1, T, 1).expand(B, T, 1)

        if self.use_stage_position and stage_position is not None and stage_type == 'node':
            position_exp = stage_position.unsqueeze(1).expand(B, T, -1)
            mlp_in = torch.cat([z_prev_exp, time_exp, hist_feats, order_exp, position_exp], dim=-1)
        else:
            mlp_in = torch.cat([z_prev_exp, time_exp, hist_feats, order_exp], dim=-1)

        if stage_type == 'node':
            out = self.node_feat_mlp(mlp_in.reshape(B*T, -1)).reshape(B, T, -1)
        else:
            out = self.edge_feat_mlp(mlp_in.reshape(B*T, -1)).reshape(B, T, -1)

        return out

    def _compute_hazard_logits_batched(self,
                                       upstream_features: torch.Tensor,
                                       t0: torch.Tensor,
                                       stage_type: str,
                                       chunk_size: Optional[int] = None
                                       ) -> torch.Tensor:
        """
        Hazard logits u^{(i)}_{k|j} = MLP_φ(jδ, (k-j)δ, [ξ(t_0 + jδ)], f^θ_{j,i}) for all k > j.

        upstream_features: [B, T, feat_dim] step embeddings, t0: [B]. Returns [B, T, T] with -inf for k ≤ j.
        """
        from typing import Optional
        device = upstream_features.device
        B, T, F = upstream_features.shape
        jv = self.j_valid_cache
        kv = self.k_valid_cache
        N_valid = jv.numel()

        logits = upstream_features.new_full((B, T, T), float('-inf'))

        mlp = self.hazard_mlp_node if stage_type == 'node' else self.hazard_mlp_edge
        time_scaled = self.time_scaled.to(device)
        j_times = time_scaled[jv].unsqueeze(1)
        k_times = time_scaled[kv].unsqueeze(1)

        feats = upstream_features[:, jv, :]                                       # [B, N_valid, F]
        feats = feats.reshape(B * N_valid, F)

        j_in = j_times.repeat(B, 1)
        k_in = k_times.repeat(B, 1)
        gap_in = (k_in - j_in)

        time_inputs = [j_in, gap_in]

        if self.include_t0_in_hazard:
            j_abs_times = t0.unsqueeze(1) + self.time_grid[jv].unsqueeze(0)
            j_abs_times_flat = j_abs_times.reshape(B * N_valid)
            t0_feats_batch = self._encode_t0_features_batched(j_abs_times_flat)

        input_components = time_inputs.copy()

        if self.include_t0_in_hazard:
            input_components.append(t0_feats_batch)

        input_components.append(feats)

        inp = torch.cat(input_components, dim=1)

        try:
            all_logits = mlp(inp).squeeze(-1).reshape(B, N_valid)
        except RuntimeError as e:
            # on OOM, retry in chunks of rows
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                if chunk_size is None:
                    chunk_size = 200_000  # in (B*N_valid) rows
                out = upstream_features.new_empty(B*N_valid)
                for s in range(0, B*N_valid, chunk_size):
                    e_ = min(s + chunk_size, B*N_valid)
                    out[s:e_] = mlp(inp[s:e_]).squeeze(-1)
                all_logits = out.reshape(B, N_valid)
            else:
                raise

        b_idx = torch.arange(B, device=device)[:, None]
        J = jv.unsqueeze(0).expand(B, -1)
        K = kv.unsqueeze(0).expand(B, -1)
        logits[b_idx, J, K] = all_logits
        return logits

    def _hazards_to_q_batched(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Conditional PMF p^{(i)}_{m|j} = q^{(i)}_{m|j} ∏_{j<k<m} (1 - q^{(i)}_{k|j}) from hazard logits [B, T, T].

        Returns [B, T, T]; with closed_world each row sums to 1 (missing mass in the last bin),
        otherwise rows may sum to < 1.
        """
        B, T, _ = logits.shape
        device = logits.device
        mask = self.triu_mask.to(device).unsqueeze(0)

        # clamp keeps log1p(-p) finite
        p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6) * mask

        # survival of row j up to m-1: exp(Σ_{j<k<m} log(1 - p_k)) via shifted cumsum minus the row-j prefix
        log1m = torch.log1p(-p)
        csum = torch.cumsum(log1m, dim=2)
        csum_shift = torch.cat([torch.zeros(B, T, 1, device=device, dtype=csum.dtype), csum[:, :, :-1]], dim=2)
        j_prefix = torch.diagonal(csum_shift, dim1=1, dim2=2).unsqueeze(2)
        survival = torch.exp(csum_shift - j_prefix)
        q = p * survival * mask

        if self.closed_world:
            row_sums = q.sum(dim=2, keepdim=True)

            # renormalize rows that exceed 1 through floating-point error
            overs = (row_sums > 1.0 + 1e-6).squeeze(2)
            if overs.any():
                q[overs] = q[overs] / row_sums.squeeze(2)[overs].unsqueeze(1)
                row_sums[overs.unsqueeze(2)] = 1.0

            tail = (1.0 - row_sums).clamp_min(0.0)
            q = q.clone()
            q[:, :, -1] = q[:, :, -1] + tail.squeeze(2)

        return q

    def forward_batched(self,
                        order_features: torch.Tensor,
                        route_nodes: torch.Tensor,
                        route_edges: torch.Tensor,
                        node_embs_snap: torch.Tensor,
                        edge_feats_snap: torch.Tensor,
                        snapshot_times: torch.Tensor,
                        t0: torch.Tensor,
                        initial_state: Optional[torch.Tensor] = None,
                        return_q_matrices: bool = False
                        ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Roll the path out over its 2K-1 steps (visit, traversal, ..., visit) for a batch.

        Args:
            order_features: [B, order_dim]
            route_nodes: [B, Rn_max] node indices, -1 padded
            route_edges: [B, Re_max] edge indices, -1 padded (may be empty)
            node_embs_snap: [B, L, N_max, D_gnn] snapshot node embeddings
            edge_feats_snap: [B, L, E_max, D_edge] snapshot edge embeddings
            snapshot_times: [B, L] absolute snapshot times (0 = padding)
            t0: [B] absolute departure times
            initial_state: optional [B, state_dim] z_0 (zeros by default)

        Returns:
            final PMF [B, T], stage marginals list of [B, T], path states list of [B, state_dim],
            and with return_q_matrices the conditional PMFs, list of [B, T, T].
        """
        device = order_features.device
        B = order_features.size(0)
        T = self.num_time_bins

        if initial_state is None:
            # requires_grad keeps z in the autograd graph even when no step is active
            z_current = torch.zeros(B, self.state_dim, device=device, requires_grad=True)
        else:
            z_current = initial_state

        # p^{(0)}: all mass in bin 0 (T_0 = 0)
        P_current = torch.zeros(B, T, device=device)
        P_current[:, 0] = 1.0

        # K nodes -> 2K-1 steps (K visits, K-1 traversals)
        num_nodes_per_route = (route_nodes >= 0).sum(dim=1)
        S_max = int((2 * num_nodes_per_route - 1).clamp_min(0).max().item()) if B > 0 else 0

        stage_pmfs: List[torch.Tensor] = []
        stage_states: List[torch.Tensor] = []
        q_matrices: List[torch.Tensor] = []

        for s in range(S_max):
            is_node_stage = (s % 2 == 0)
            stage_idx = s // 2

            if is_node_stage:
                if not self.include_node_dwell:
                    stage_pmfs.append(P_current.clone())
                    stage_states.append(z_current.clone())
                    continue

                active = stage_idx < num_nodes_per_route
                idx = torch.where(active, route_nodes[:, stage_idx], torch.full_like(route_nodes[:, 0], -1))
                stage_type = 'node'

                # drop-last one-hot position tag: initial [1, 0], intermediate [0, 1], final [0, 0]
                final_node_stage = 2 * (num_nodes_per_route - 1)
                stage_position = torch.zeros(B, 2, device=device)

                if s == 0:
                    stage_position[:, 0] = 1.0
                else:
                    is_final = (s >= final_node_stage)
                    is_intermediate = ~is_final
                    stage_position[is_intermediate, 1] = 1.0
            else:
                active = stage_idx < (num_nodes_per_route - 1)
                if route_edges.numel() == 0 or route_edges.size(1) <= stage_idx:
                    idx = torch.full_like(route_nodes[:, 0], -1)
                else:
                    idx = route_edges[:, stage_idx]
                idx = torch.where(active, idx, torch.full_like(idx, -1))
                stage_type = 'edge'
                stage_position = None

            upstream = self._compute_upstream_features_batched(
                z_prev=z_current,
                order_features=order_features,
                node_embs_snap=node_embs_snap,
                edge_feats_snap=edge_feats_snap,
                snapshot_times=snapshot_times,
                t0=t0,
                stage_type=stage_type,
                node_idx=idx if is_node_stage else None,
                edge_idx=idx if not is_node_stage else None,
                active=active,
                stage_position=stage_position if is_node_stage else None
            )                                                             # [B, T, feat_dim]

            logits = self._compute_hazard_logits_batched(
                upstream, t0, stage_type
            )
            q = self._hazards_to_q_batched(logits)

            # marginal: p^{(i)}_m = Σ_j p^{(i-1)}_j p^{(i)}_{m|j}
            P_before = P_current
            P_next = torch.bmm(P_before.unsqueeze(1), q).squeeze(1)

            # path state: z_i = z_{i-1} + ζ(W Σ_j p^{(i-1)}_j f^θ_{j,i} + b)
            delta_feat = (upstream * P_before.unsqueeze(-1)).sum(dim=1)           # [B, feat_dim]
            delta_z = (self.node_delta_proj if is_node_stage else self.edge_delta_proj)(delta_feat)  # [B, state_dim]
            z_next = z_current + delta_z

            # routes shorter than s keep their PMF and state
            active_col = active.unsqueeze(1)
            P_current = torch.where(active_col, P_next, P_current)
            z_current = torch.where(active_col, z_next, z_current)

            stage_pmfs.append(P_current.clone())
            stage_states.append(z_current.clone())
            q_matrices.append(q.clone())

        if return_q_matrices:
            return P_current, stage_pmfs, stage_states, q_matrices
        return P_current, stage_pmfs, stage_states

    def _extract_observed_stage_times(self,
                                      partial_targets: Union[Dict, List[Dict]],
                                      final_delivery_time: torch.Tensor,
                                      is_batched: bool) -> Union[List[float], torch.Tensor]:
        """
        Observed stage times (see _construct_stage_sequence) from partial_targets
        ('path_nodes', 'partial_arrival_times', 'partial_exit_times') and the final delivery time.

        Returns a list of floats, or with is_batched a [B, max_stages] tensor padded with -1.
        """
        if is_batched:
            if not isinstance(partial_targets, list):
                partial_targets = [partial_targets]

            B = len(partial_targets)
            max_stages = 0

            for pt in partial_targets:
                # datasets use either 'path_nodes' or 'path_node_ids'
                path_nodes = pt.get('path_nodes', pt.get('path_node_ids', []))
                num_nodes = len(path_nodes)
                # K nodes -> 2K stage times s_0, ..., s_{2K-1}
                num_stages = 2 * num_nodes
                max_stages = max(max_stages, num_stages)

            device = final_delivery_time.device if isinstance(final_delivery_time, torch.Tensor) else 'cpu'
            observed_times = torch.full((B, max_stages), -1.0, device=device)

            for b, pt in enumerate(partial_targets):
                path_nodes = pt.get('path_nodes', pt.get('path_node_ids', []))
                arrival_times = pt.get('partial_arrival_times', {})
                exit_times = pt.get('partial_exit_times', {})

                stage_times = self._construct_stage_sequence(
                    path_nodes, arrival_times, exit_times,
                    final_delivery_time[b].item() if isinstance(final_delivery_time, torch.Tensor) else final_delivery_time
                )

                for stage_idx, time in enumerate(stage_times):
                    if stage_idx < max_stages:
                        observed_times[b, stage_idx] = time

            return observed_times

        else:
            path_nodes = partial_targets.get('path_nodes', partial_targets.get('path_node_ids', []))
            arrival_times = partial_targets.get('partial_arrival_times', {})
            exit_times = partial_targets.get('partial_exit_times', {})
            final_time = final_delivery_time.item() if isinstance(final_delivery_time, torch.Tensor) else final_delivery_time

            return self._construct_stage_sequence(path_nodes, arrival_times, exit_times, final_time)

    def _construct_stage_sequence(self,
                                  path_nodes: List,
                                  arrival_times: Dict,
                                  exit_times: Dict,
                                  final_time: float) -> List[float]:
        """
        Chronological stage times for a path of K nodes v1..vK:
            s_0 = 0 (at origin v1), s_1 = exit v1, s_2 = arrive v2, s_3 = exit v2, ...,
            s_{2K-2} = arrive vK, s_{2K-1} = final_time.
        Missing arrival/exit times are skipped. arrival_times / exit_times map str(node_id) -> minutes.
        """
        # without path_nodes: all available times in time order
        if not path_nodes or len(path_nodes) == 0:
            stage_times = [0.0]

            all_times = []
            for node_id, time in exit_times.items():
                all_times.append(('exit', float(time), node_id))
            for node_id, time in arrival_times.items():
                all_times.append(('arrival', float(time), node_id))

            all_times.sort(key=lambda x: x[1])

            for event_type, time, node_id in all_times:
                stage_times.append(time)

            if final_time > stage_times[-1]:
                stage_times.append(float(final_time))

            return stage_times

        K = len(path_nodes)
        stage_times = [0.0]

        if K >= 1:
            exit_v1 = exit_times.get(str(path_nodes[0]), None)
            if exit_v1 is not None:
                stage_times.append(float(exit_v1))

        for i in range(1, K - 1):
            node_id_str = str(path_nodes[i])

            arrival = arrival_times.get(node_id_str, None)
            if arrival is not None:
                stage_times.append(float(arrival))

            exit_time = exit_times.get(node_id_str, None)
            if exit_time is not None:
                stage_times.append(float(exit_time))

        if K >= 2:
            arrival_dest = arrival_times.get(str(path_nodes[-1]), None)
            if arrival_dest is not None:
                stage_times.append(float(arrival_dest))

            stage_times.append(float(final_time))

        return stage_times

    def compute_nll_markov(self,
                          q_matrices: List[torch.Tensor],
                          observed_stage_times: Union[List[float], torch.Tensor],
                          reduction: str = 'mean') -> torch.Tensor:
        """
        Markov-factorised NLL  -Σ_i log p^{(i)}_{m_i | j_{i-1}},  with j_{i-1}, m_i the bins of the observed
        times of consecutive stages.

        q_matrices: list of [B, T, T] conditional PMFs; observed_stage_times: [B, num_stages] (-1 = missing).
        Returns a scalar (reduction='mean') or [B] ('none').
        """
        if len(q_matrices) == 0:
            raise ValueError("q_matrices cannot be empty")

        is_batched = q_matrices[0].dim() == 3

        if not is_batched:
            raise NotImplementedError('q_matrices must be batched')
        return self._compute_nll_markov_batched(q_matrices, observed_stage_times, reduction)

    def _compute_nll_markov_batched(self,
                                    q_matrices: List[torch.Tensor],
                                    observed_times: torch.Tensor,
                                    reduction: str = 'mean') -> torch.Tensor:
        """Batched Markov NLL; observed_times [B, num_stages] padded with -1."""
        B = observed_times.size(0)
        num_stages = observed_times.size(1)
        device = q_matrices[0].device

        nll_total = torch.zeros(B, device=device)

        for i in range(1, num_stages):
            t_prev = observed_times[:, i - 1]
            t_curr = observed_times[:, i]

            j_indices = self._time_to_bin(t_prev)
            m_indices = self._time_to_bin(t_curr)

            valid_mask = (t_prev >= 0) & (t_curr >= 0)

            batch_idx = torch.arange(B, device=device)
            q_matrix = q_matrices[i - 1]  # [B, T, T]
            probs = q_matrix[batch_idx, j_indices, m_indices]

            # floor at 1e-6 bounds the per-transition NLL
            nll_terms = -torch.log(probs.clamp(min=1e-6))
            nll_terms = nll_terms * valid_mask.float()

            nll_total += nll_terms

        if reduction == 'mean':
            return nll_total.mean()
        else:
            return nll_total

    def compute_nll(self,
                    data_or_pmf,
                    target_time: torch.Tensor,
                    partial_targets: Optional[Dict] = None,
                    censored=None,
                    reduction: str = 'mean',
                    temporal_encoder=None,
                    use_markov_loss: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Markov NLL from precomputed outputs.

        Args:
            data_or_pmf: dict with 'final_pmf' [B, T] and 'q_matrices' (list of [B, T, T])
            target_time: [B] delivery times in minutes
            partial_targets: dict or list of dicts with 'path_nodes', 'partial_arrival_times', 'partial_exit_times'
            censored, temporal_encoder: unused
            reduction: 'mean' (scalar) or 'none' ([B])
            use_markov_loss: must be True; the Markov NLL is the only supported loss
        """
        if isinstance(data_or_pmf, dict) and ('final_pmf' in data_or_pmf):
            final_pmf = data_or_pmf['final_pmf']
            stage_pmfs = data_or_pmf.get('stage_pmfs', None)
            q_matrices = data_or_pmf.get('q_matrices', None)

            if use_markov_loss and q_matrices is not None and partial_targets is not None:
                try:
                    observed_stage_times = self._extract_observed_stage_times(
                        partial_targets, target_time, final_pmf.dim() == 2
                    )

                    if isinstance(observed_stage_times, torch.Tensor):
                        num_valid_stages = (observed_stage_times >= 0).sum(dim=1).max().item()
                    else:
                        num_valid_stages = len(observed_stage_times)

                    if num_valid_stages >= 2:
                        markov_loss = self.compute_nll_markov(
                            q_matrices, observed_stage_times, reduction=reduction
                        )
                        return markov_loss
                    else:
                        raise ValueError(
                            f"Markov NLL needs at least 2 observed stages, got {num_valid_stages}; "
                            f"observed times: {observed_stage_times}"
                        )
                except Exception as e:
                    raise RuntimeError(f"Conditional NLL failed: {type(e).__name__}: {e}") from e

            raise NotImplementedError('compute_nll requires use_markov_loss=True with q_matrices and partial_targets')
        raise NotImplementedError('compute_nll expects a dict with final_pmf and q_matrices')

class PathHaz(nn.Module):
    """
    PATH-HAZ model: TemporalGNNEncoder over the historical snapshots, ConditionalAttentionHead for the
    stage-wise PMFs, and an optional ZPointHead on the final path state.
    """

    def __init__(self,
                 node_feature_dim: int = 41,
                 edge_feature_dim: int = 29,
                 order_feature_dim: int = 3,

                 node_embedding_dim: int = 128,
                 edge_embedding_dim: int = 64,

                 gnn_hidden_dim: int = 256,
                 num_gnn_layers: int = 3,
                 num_heads: int = 4,

                 state_dim: int = 64,

                 task: Literal['delivery'] = 'delivery',

                 num_time_bins: int = 200,
                 max_time: float = 8*1440.0,
                 bin_edges: Optional[torch.Tensor] = None,
                 closed_world: bool = True,
                 hazard_init_mean_minutes: Optional[float] = None,
                 use_monotonic_state: bool = True,
                 handle_censoring: bool = True,
                 snapshot_mode: str = 'cross_attention',
                 gnn_mode: Literal['standard'] = 'standard',

                 use_fixed_initialization: bool = False,
                 use_gradient_clipping: bool = False,

                 hazard_mlp_hidden_dims: List[int] = None,
                 feature_mlp_hidden_dims: List[int] = None,
                 include_t0_in_hazard: bool = True,
                 hazard_mlp_mode: str = 'new',

                 point_estimate_mode: str = 'none',
                 point_detach: bool = True,
                 point_loss_metric: str = 'huber',
                 point_huber_delta: float = 90.0,
                 point_hidden_dims: tuple = (128, 64),
                 point_output_mode: str = 'linear',

                 use_stage_position: bool = True,

                 weather_attention_dim: int = 16,
                 use_snapshot_age: bool = False,
                 use_bin_relative_age: bool = False,
                 use_candidate_tod_in_query: bool = False,
                 dropout: float = 0.1,
                 mlp_layers: int = 2):
        """
        Args (others are passed to ConditionalAttentionHead):
            point_estimate_mode: 'z' adds a ZPointHead on z_{2K-1}, 'none' builds no point head.
            point_detach: detach z before the point head (no gradient into the survival stack).
            point_output_mode: ZPointHead output mode ('linear', 'softplus', 'sigmoid').
            gnn_mode, snapshot_mode, hazard_mlp_mode: only 'standard', 'cross_attention', 'new'.
        """
        super().__init__()

        self.task = task
        self.handle_censoring = handle_censoring
        self.snapshot_mode = snapshot_mode
        self.gnn_mode = gnn_mode
        self.state_dim = state_dim
        self.num_time_bins = num_time_bins
        self.gnn_hidden_dim = gnn_hidden_dim
        self.edge_feature_dim = edge_feature_dim

        allowed_modes = ['none', 'z']
        if point_estimate_mode not in allowed_modes:
            raise ValueError(f"point_estimate_mode must be one of {allowed_modes}, got '{point_estimate_mode}'")

        self.point_estimate_mode = point_estimate_mode
        self.use_point_head_z = (point_estimate_mode == 'z')
        self.point_detach = point_detach
        self.point_loss_metric = point_loss_metric
        self.point_huber_delta = point_huber_delta
        self.point_hidden_dims = point_hidden_dims

        if self.point_estimate_mode != 'none':
            print(f"[PathHaz Init] Point head enabled: mode={self.point_estimate_mode}, metric={point_loss_metric}, detach={point_detach}")

        self.use_fixed_initialization = use_fixed_initialization
        self.use_gradient_clipping = use_gradient_clipping

        self.weather_attention_dim = weather_attention_dim

        # +1 input column: path indicator (zero-padded in _batch_prepare_all_snapshots)
        node_input_dim = node_feature_dim + 1
        edge_input_dim = edge_feature_dim + 1

        self.node_normalizer = FeatureNormalizer(node_input_dim)
        self.edge_normalizer = FeatureNormalizer(edge_input_dim)


        encoder_node_dim = node_input_dim
        print(f"[PathHaz Init] encoder: node_feature_dim={encoder_node_dim}, gnn_mode={gnn_mode}")

        if gnn_mode != 'standard':
            raise ValueError(f"gnn_mode must be 'standard', got {gnn_mode}")
        self.view_encoder = TemporalGNNEncoder(
            node_feature_dim=encoder_node_dim,
            edge_feature_dim=edge_input_dim,
            node_embedding_dim=node_embedding_dim,
            edge_embedding_dim=edge_embedding_dim,
            gnn_hidden_dim=gnn_hidden_dim,
            num_gnn_layers=num_gnn_layers,
            num_heads=num_heads,
            dropout=dropout
        )

        self.view_encoders = nn.ModuleList([self.view_encoder])

        self.output_head = ConditionalAttentionHead(
                state_dim=state_dim,
                order_dim=order_feature_dim,
                gnn_hidden_dim=gnn_hidden_dim,
                edge_input_dim=edge_embedding_dim,  # encoded edge dim, not the raw feature dim
                node_stage_feat_dim=128,
                edge_stage_feat_dim=128,
                num_time_bins=num_time_bins,
                max_time=max_time,
                bin_edges=bin_edges,
                closed_world=closed_world,
                hazard_init_mean_minutes=hazard_init_mean_minutes,
                use_monotonic_state=use_monotonic_state,
                include_node_dwell=True,
                snapshot_mode=snapshot_mode,
                temporal_encoder=self.view_encoder,
                hazard_mlp_hidden_dims=hazard_mlp_hidden_dims,
                feature_mlp_hidden_dims=feature_mlp_hidden_dims,
                node_normalizer=self.node_normalizer,
                edge_normalizer=self.edge_normalizer,
                include_t0_in_hazard=include_t0_in_hazard,
                hazard_mlp_mode=hazard_mlp_mode,
                use_stage_position=use_stage_position,
                weather_attention_dim=weather_attention_dim,
                use_snapshot_age=use_snapshot_age,
                use_bin_relative_age=use_bin_relative_age,
                use_candidate_tod_in_query=use_candidate_tod_in_query,
            )
        bin_rel_age_info = f", bin_relative_age=ON" if use_bin_relative_age else ""
        print(f"[PathHaz Init] output head: ConditionalAttentionHead (T={num_time_bins} bins, snapshot_mode={snapshot_mode}{bin_rel_age_info})")

        self.point_output_mode = point_output_mode

        if self.point_estimate_mode == 'z':
            self.z_point_head = ZPointHead(
                state_dim=state_dim,
                hidden=point_hidden_dims,
                dropout=dropout,
                max_time=max_time,
                output_mode=point_output_mode,
            )
            print(f"[PathHaz Init] z point head: hidden={point_hidden_dims}, output_mode={point_output_mode}, max_time={max_time/1440:.1f} days")
        else:
            self.z_point_head = None


    def _batch_prepare_all_snapshots(self, samples):
        """Normalize all snapshots of all samples in one pass (a zero path-indicator column is appended)."""
        B = len(samples)
        sample_data = []
        for d in samples:
            if isinstance(d, dict):
                sample_data.append({
                    'node_features': d['node_features'], 'edge_features': d['edge_features'],
                    'edge_index': d['edge_index'], 'order_features': d['order_features'],
                    't0': d.get('snapshot_time', torch.tensor(0.0, device=d['node_features'].device)),
                    'temporal_data': d['temporal_history'], 'path_edge_indices': d.get('path_edge_indices'),
                    'path_nodes': d.get('path_nodes', []), 'path_edges': d.get('path_edges', [])
                })
            else:
                sample_data.append({
                    'node_features': d.x, 'edge_features': d.edge_attr, 'edge_index': d.edge_index,
                    'order_features': getattr(d, 'order_features', torch.zeros(1, 3, device=d.x.device)),
                    't0': getattr(d, 'snapshot_time', torch.tensor(0.0, device=d.x.device)),
                    'temporal_data': d.temporal_history, 'path_edge_indices': None,
                    'path_nodes': getattr(d, 'path_nodes', []), 'path_edges': getattr(d, 'path_edges', [])
                })

        all_node_snapshots, all_edge_snapshots, snapshot_info = [], [], []
        for sample_idx, data in enumerate(sample_data):
            temporal_data = data['temporal_data']
            if temporal_data is None or not temporal_data.get('has_temporal_history', False):
                raise ValueError(f"Sample {sample_idx} missing temporal_history")
            node_history = temporal_data['node_history']
            edge_history = temporal_data['edge_history']
            T_snap, N_i, Dn = node_history.shape
            _, E_i, De = edge_history.shape
            node_history_padded = torch.cat([node_history, torch.zeros(T_snap, N_i, 1, device=node_history.device)], dim=2)
            edge_history_padded = torch.cat([edge_history, torch.zeros(T_snap, E_i, 1, device=edge_history.device)], dim=2)
            for t in range(T_snap):
                all_node_snapshots.append(node_history_padded[t])
                all_edge_snapshots.append(edge_history_padded[t])
                snapshot_info.append({'sample_idx': sample_idx, 'snapshot_idx': t, 'N': N_i, 'E': E_i,
                                      'T_snap': T_snap, 'edge_index': data['edge_index']})

        all_nodes_flat = torch.cat([n.reshape(-1, n.shape[-1]) for n in all_node_snapshots], dim=0)
        all_edges_flat = torch.cat([e.reshape(-1, e.shape[-1]) for e in all_edge_snapshots], dim=0)
        all_nodes_normalized = self.node_normalizer(all_nodes_flat)
        all_edges_normalized = self.edge_normalizer(all_edges_flat)

        node_feats_all, edge_feats_all = [], []
        node_offset, edge_offset = 0, 0
        for info in snapshot_info:
            N, E = info['N'], info['E']
            node_feats_all.append(all_nodes_normalized[node_offset:node_offset+N])
            edge_feats_all.append(all_edges_normalized[edge_offset:edge_offset+E])
            node_offset += N
            edge_offset += E

        return node_feats_all, edge_feats_all, {'sample_data': sample_data, 'snapshot_info': snapshot_info, 'B': B}

    def _batch_encode_all_snapshots(self, node_feats_all, edge_feats_all, metadata):
        """
        Encode all snapshots of all samples with one GNN call: snapshots of a shared graph are batched
        directly, graphs of different sizes as one disjoint union.
        """
        snapshot_info = metadata['snapshot_info']

        N_set = set(info['N'] for info in snapshot_info)
        E_set = set(info['E'] for info in snapshot_info)
        all_same_topology = len(N_set) == 1 and len(E_set) == 1

        if all_same_topology:
            edge_index = snapshot_info[0]['edge_index']
            node_embs_concat, edge_embs_concat = self.view_encoder.forward(
                node_features_snapshots=node_feats_all,
                edge_features_snapshots=edge_feats_all,
                edge_index=edge_index,
                return_per_snapshot=True,
            )
            node_embs_all = [node_embs_concat[i] for i in range(node_embs_concat.size(0))]
            edge_embs_all = [edge_embs_concat[i] for i in range(edge_embs_concat.size(0))]
        else:
            device = node_feats_all[0].device

            node_feats_cat = torch.cat(node_feats_all, dim=0)
            edge_feats_cat = torch.cat(edge_feats_all, dim=0)

            # disjoint-union edge_index with cumulative node offsets
            edge_indices = []
            node_offset = 0
            for info in snapshot_info:
                ei = info['edge_index']
                edge_indices.append(ei + node_offset)
                node_offset += info['N']
            edge_index_batched = torch.cat(edge_indices, dim=1)

            # the union is encoded as a single "snapshot"
            result_nodes, result_edges = self.view_encoder.forward(
                node_features_snapshots=[node_feats_cat],
                edge_features_snapshots=[edge_feats_cat],
                edge_index=edge_index_batched,
                return_per_snapshot=True,
            )
            node_embs_cat = result_nodes.squeeze(0)
            edge_embs_cat = result_edges.squeeze(0)

            node_sizes = [info['N'] for info in snapshot_info]
            edge_sizes = [info['E'] for info in snapshot_info]
            node_embs_all = list(torch.split(node_embs_cat, node_sizes, dim=0))
            edge_embs_all = list(torch.split(edge_embs_cat, edge_sizes, dim=0))

        return node_embs_all, edge_embs_all

    def _split_by_sample(self, node_embs_all, edge_embs_all, metadata):
        """Regroup the flat list of snapshot embeddings per sample: lists of [L_b, N_b, D]."""
        B, snapshot_info = metadata['B'], metadata['snapshot_info']
        node_embs_by_sample = [[] for _ in range(B)]
        edge_feats_by_sample = [[] for _ in range(B)]
        for snap_idx, info in enumerate(snapshot_info):
            sample_idx = info['sample_idx']
            node_embs_by_sample[sample_idx].append(node_embs_all[snap_idx])
            edge_feats_by_sample[sample_idx].append(edge_embs_all[snap_idx])
        node_embs_list = [torch.stack(node_embs_by_sample[i], dim=0) for i in range(B)]
        edge_feats_list = [torch.stack(edge_feats_by_sample[i], dim=0) for i in range(B)]
        return node_embs_list, edge_feats_list

    def forward(self, data: Union[Dict[str, torch.Tensor], Data, Batch, List[Union[Dict[str, torch.Tensor], Data]]], return_individual: bool = False, return_embeddings: bool = False, return_pmf: bool = False, return_stage_pmfs: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Batched forward over a list of samples (dicts or Data) or a PyG Batch; every sample needs a temporal_history.

        Returns:
            default: point prediction [B] from the z point head.
            return_stage_pmfs: (final_pmf [B, T], stage_pmfs, stage_states, q_matrices, stage_marginal_pmfs).
            return_pmf only: (final_pmf, q_matrices).
            q_matrices are the conditional PMFs p^{(i)}_{m|j}, list of [B, T, T].
        """
        from torch.nn.utils.rnn import pad_sequence

        def _to_list(batch_like):
            from torch_geometric.data import Batch as PygBatch
            if isinstance(batch_like, PygBatch):
                return batch_like.to_data_list()
            if isinstance(batch_like, list):
                return batch_like
            return [batch_like]

        use_batched_path = False
        if self.task == 'delivery' and (isinstance(data, (Batch, list))):
            samples = _to_list(data)
            device = next(self.parameters()).device

            can_use_batched = True
            for idx, d in enumerate(samples):
                temporal_data = d.get('temporal_history') if isinstance(d, dict) else getattr(d, 'temporal_history', None)
                if temporal_data is None or not isinstance(temporal_data, dict):
                    can_use_batched = False
                    break
                has_hist = temporal_data.get('has_temporal_history', False)
                if not has_hist:
                    can_use_batched = False
                    break

            if not can_use_batched:
                raise NotImplementedError('every sample must have temporal history')

            use_batched_path = True

            import os
            import time

            B = len(samples)
            node_embs_list = [None] * B
            edge_feats_list = [None] * B
            snap_times_list = [None] * B
            route_nodes_list = [None] * B
            route_edges_list = [None] * B
            t0_list = [None] * B
            order_list = [None] * B

            N_max, E_max, T_snap = 0, 0, 0
            Dg, De = None, None

            node_feats_all, edge_feats_all, metadata = self._batch_prepare_all_snapshots(samples)


            node_embs_all, edge_embs_all = self._batch_encode_all_snapshots(node_feats_all, edge_feats_all, metadata)


            node_embs_list, edge_feats_list = self._split_by_sample(node_embs_all, edge_embs_all, metadata)


            sample_data = metadata['sample_data']
            snap_times_list, route_nodes_list, route_edges_list, t0_list, order_list = [], [], [], [], []

            for data in sample_data:
                if data['path_edge_indices'] is not None:
                    pe = data['path_edge_indices']
                    pe = pe.tolist() if isinstance(pe, torch.Tensor) else pe
                    path_edges = pe or []
                    if path_edges:
                        edge_index = data['edge_index']
                        valid_edges = [e for e in path_edges if e < edge_index.size(1)]
                        path_nodes = [edge_index[0, valid_edges[0]].item()] + edge_index[1, valid_edges].tolist() if valid_edges else []
                    else:
                        path_nodes = []
                else:
                    path_nodes, path_edges = data['path_nodes'], data['path_edges']

                # snapshots outside history_mask get time 0 (= padding)
                _snap_t = data['temporal_data']['snapshot_times']
                _hist_mask = data['temporal_data'].get('history_mask')
                if _hist_mask is not None:
                    _snap_t = _snap_t.clone()
                    _snap_t[~_hist_mask.bool()] = 0.0
                snap_times_list.append(_snap_t)
                route_nodes_list.append(torch.tensor(path_nodes, dtype=torch.long, device=device) if path_nodes else torch.empty(0, dtype=torch.long, device=device))
                route_edges_list.append(torch.tensor(path_edges if 'path_edges' in locals() else [], dtype=torch.long, device=device) if ('path_edges' in locals() and path_edges) else torch.empty(0, dtype=torch.long, device=device))
                t0_list.append(data['t0'] if isinstance(data['t0'], torch.Tensor) else torch.tensor(data['t0'], device=device))
                order_list.append(data['order_features'].squeeze(0))

            snap_times_list = [t.to(device) for t in snap_times_list]
            t0_list = [t.to(device) for t in t0_list]
            order_list = [o.to(device) for o in order_list]

            N_max = max(ne.size(1) for ne in node_embs_list)
            E_max = max(ef.size(1) for ef in edge_feats_list)
            T_snap = node_embs_list[0].size(0)
            Dg = node_embs_list[0].size(2)
            De = edge_feats_list[0].size(2)

            node_embs_snap = torch.zeros(B, T_snap, N_max, Dg, device=device)
            edge_feats_snap = torch.zeros(B, T_snap, E_max, De, device=device)
            snapshot_times_batched = torch.zeros(B, T_snap, device=device)

            for b in range(B):
                ne = node_embs_list[b]; ee = edge_feats_list[b]; st = snap_times_list[b]
                Tb, Nb, Db = ne.shape
                Te, Eb, De_ = ee.shape
                node_embs_snap[b, :Tb, :Nb, :] = ne
                edge_feats_snap[b, :Te, :Eb, :] = ee
                snapshot_times_batched[b, :st.numel()] = st

            def _pad_indices(idxs, pad=-1):
                return pad_sequence([x if x.numel() else torch.tensor([pad], device=device, dtype=torch.long) for x in idxs],
                                    batch_first=True, padding_value=pad)
            route_nodes = _pad_indices(route_nodes_list, pad=-1)
            route_edges = _pad_indices(route_edges_list, pad=-1)
            order_features = torch.stack(order_list, dim=0)
            t0 = torch.stack([t if isinstance(t, torch.Tensor) else torch.tensor(t, device=device) for t in t0_list], dim=0).float()

            forward_result = self.output_head.forward_batched(
                order_features=order_features,
                route_nodes=route_nodes,
                route_edges=route_edges,
                node_embs_snap=node_embs_snap,
                edge_feats_snap=edge_feats_snap,
                snapshot_times=snapshot_times_batched,
                t0=t0,
                return_q_matrices=(return_pmf or return_stage_pmfs)
            )


            if return_pmf or return_stage_pmfs:
                final_pmf, stage_pmfs, stage_states, q_matrices = forward_result

                # marginals p^{(i)}_· of the rollout (used by the marginal NLL)
                stage_marginal_pmfs = stage_pmfs

                if return_stage_pmfs:
                    return final_pmf, stage_pmfs, stage_states, q_matrices, stage_marginal_pmfs
                return final_pmf, q_matrices
            else:
                final_pmf, stage_pmfs, stage_states = forward_result

            z_final = stage_states[-1]
            z_in = z_final.detach() if self.point_detach else z_final
            exp_t = self.z_point_head(z_in)

            return exp_t

        raise NotImplementedError('input must be a Batch or a list of samples')

    def register_gradient_hooks(self):
        """Record gradient statistics of the encoder weights in self.gradient_stats."""
        self.gradient_stats = {}

        def gradient_hook(name):
            def hook(grad):
                if grad is None:
                    return grad
                if name not in self.gradient_stats:
                    self.gradient_stats[name] = []
                self.gradient_stats[name].append({
                    'mean': grad.abs().mean().item(),
                    'max': grad.abs().max().item(),
                    'min': grad.abs().min().item(),
                    'std': grad.std().item() if grad.numel() > 1 else 0.0,
                    'has_nan': torch.isnan(grad).any().item(),
                    'has_inf': torch.isinf(grad).any().item()
                })
                return grad
            return hook

        key_modules = [
            ('view_encoders', self.view_encoders if hasattr(self, 'view_encoders') else None),
        ]

        for module_name, module in key_modules:
            if module is not None:
                for name, param in module.named_parameters():
                    if param.requires_grad and 'weight' in name:
                        param.register_hook(gradient_hook(f"{module_name}.{name}"))
