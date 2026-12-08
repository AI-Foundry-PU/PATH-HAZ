"""Feature normalization and the predictor wrapper."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from typing import Dict, List, Tuple, Optional, Union
import numpy as np


class FeatureNormalizer(nn.Module):
    """Standardizes features with running statistics; buffers resize to the input dimension."""

    def __init__(self, feature_dim: int = None, epsilon: float = 1e-8, momentum: float = 0.1, freeze_after_init: bool = True):
        super().__init__()
        self.epsilon = epsilon
        self.momentum = momentum
        self.freeze_after_init = freeze_after_init

        # without feature_dim the buffers start at size 1 and are resized on the first forward
        initial_dim = feature_dim if feature_dim is not None else 1
        self.register_buffer('running_mean', torch.zeros(initial_dim))
        self.register_buffer('running_std', torch.ones(initial_dim))
        self.register_buffer('initialized', torch.tensor(False))
        self.register_buffer('frozen', torch.tensor(False))
        self.register_buffer('_feature_dim', torch.tensor(initial_dim))

        self._expected_dim = feature_dim

    def _resize_buffers(self, new_dim: int, device: torch.device):
        """Reset the buffers to a new feature dimension."""
        if new_dim != self._feature_dim.item():
            self.running_mean = torch.zeros(new_dim, device=device)
            self.running_std = torch.ones(new_dim, device=device)
            self.initialized = torch.tensor(False, device=device)
            self.frozen = torch.tensor(False, device=device)
            self._feature_dim = torch.tensor(new_dim, device=device)

            # re-register so the resized tensors stay in the state_dict
            self.register_buffer('running_mean', self.running_mean)
            self.register_buffer('running_std', self.running_std)
            self.register_buffer('initialized', self.initialized)
            self.register_buffer('frozen', self.frozen)
            self.register_buffer('_feature_dim', self._feature_dim)

    def load_state_dict(self, state_dict, strict=True):
        """Resize the buffers to the checkpoint's feature dimension, then load."""
        if 'running_mean' in state_dict:
            checkpoint_dim = state_dict['running_mean'].shape[0]
            current_dim = self._feature_dim.item()

            if checkpoint_dim != current_dim:
                # shapes only; values come from super().load_state_dict()
                device = self.running_mean.device if self.running_mean.numel() > 0 else torch.device('cpu')
                self.running_mean = torch.zeros(checkpoint_dim, device=device)
                self.running_std = torch.ones(checkpoint_dim, device=device)
                self._feature_dim = torch.tensor(checkpoint_dim, device=device)

                self.register_buffer('running_mean', self.running_mean)
                self.register_buffer('running_std', self.running_std)
                self.register_buffer('_feature_dim', self._feature_dim)

        super().load_state_dict(state_dict, strict=strict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [num_rows, num_features] -> normalized tensor of the same shape."""
        if x.dim() != 2:
            raise ValueError(f"FeatureNormalizer expects 2D input, got shape {x.shape}")

        batch_size, num_features = x.shape

        if num_features != self._feature_dim.item():
            self._resize_buffers(num_features, x.device)

        if self.running_mean.device != x.device:
            self.running_mean = self.running_mean.to(x.device)
            self.running_std = self.running_std.to(x.device)
            self.initialized = self.initialized.to(x.device)
            self.frozen = self.frozen.to(x.device)
            self._feature_dim = self._feature_dim.to(x.device)

        if self.training and not self.frozen.item():
            with torch.no_grad():
                batch_mean = x.mean(dim=0)
                batch_std = x.std(dim=0)

                # first batch initializes the statistics, later batches update an EMA
                if not self.initialized.item():
                    self.running_mean.copy_(batch_mean)
                    self.running_std.copy_(batch_std.clamp(min=self.epsilon))
                    self.initialized.fill_(True)
                else:
                    self.running_mean.mul_(1 - self.momentum).add_(batch_mean * self.momentum)
                    self.running_std.mul_(1 - self.momentum).add_(batch_std.clamp(min=self.epsilon) * self.momentum)

        std_mask = self.running_std > self.epsilon

        is_binary = (self.running_std < 0.01) | (torch.abs(self.running_std - 0.5) < 0.1)

        normalize_mask = std_mask & ~is_binary

        normalized = x.clone()

        if normalize_mask.any():
            mean_vals = self.running_mean[normalize_mask]
            std_vals = self.running_std[normalize_mask]
            normalized[:, normalize_mask] = (x[:, normalize_mask] - mean_vals) / (std_vals + self.epsilon)

        if hasattr(self, '_debug_counter'):
            self._debug_counter += 1
        else:
            self._debug_counter = 0


        return normalized

    def freeze(self):
        """Stop updating the statistics."""
        self.frozen.fill_(True)

    def unfreeze(self):
        """Resume updating the statistics."""
        self.frozen.fill_(False)


class DeliveryTimePredictor:
    """Wrapper for evaluation and inference."""

    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device

    def evaluate(self, dataloader, criterion=F.mse_loss) -> Dict[str, float]:
        """MSE, RMSE and MAE in minutes over a dataloader."""
        self.model.eval()

        total_loss = 0
        total_mae = 0
        num_samples = 0

        # a survival head outputs real minutes, so only the targets are denormalized
        use_survival = hasattr(self.model, 'stats_head') or hasattr(self.model, 'output_head')

        def _to_device_tree(obj, device):
            """Recursively move nested dict/list/tensor structures to device."""
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif isinstance(obj, dict):
                return {k: _to_device_tree(v, device) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [_to_device_tree(item, device) for item in obj]
            else:
                return obj

        with torch.no_grad():
            for batch_data in dataloader:
                if isinstance(batch_data, list):
                    samples_on_device = []
                    for sample in batch_data:
                        if isinstance(sample, dict):
                            sample = _to_device_tree(sample, self.device)
                        else:
                            sample = sample.to(self.device)
                        samples_on_device.append(sample)

                    if hasattr(self.model, 'forward'):
                        model_output = self.model(samples_on_device,
                                                  return_individual=False,
                                                  return_embeddings=False)
                        predictions = model_output[0] if isinstance(model_output, tuple) else model_output
                    else:
                        batch_predictions = []
                        for sample in samples_on_device:
                            pred = self.model(sample)
                            batch_predictions.append(pred.squeeze())
                        predictions = torch.stack(batch_predictions)

                    batch_targets = []
                    for sample in samples_on_device:
                        if isinstance(sample, dict):
                            target = sample['target']
                        else:
                            target = sample.target if hasattr(sample, 'target') else sample.y
                        batch_targets.append(target.squeeze())
                    targets = torch.stack(batch_targets)

                    if hasattr(self, 'target_mean') and hasattr(self, 'target_std'):
                        if use_survival:
                            targets = targets * self.target_std + self.target_mean
                        else:
                            predictions = predictions * self.target_std + self.target_mean
                            targets = targets * self.target_std + self.target_mean

                    batch_size = len(samples_on_device)
                    loss = criterion(predictions, targets)
                    mae = F.l1_loss(predictions, targets)

                    total_loss += loss.item() * batch_size
                    total_mae += mae.item() * batch_size
                    num_samples += batch_size
                else:
                    if isinstance(batch_data, dict):
                        batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                                    for k, v in batch_data.items()}
                        batch_size = 1
                    else:
                        batch_data = batch_data.to(self.device)
                        batch_size = batch_data.num_graphs if hasattr(batch_data, 'num_graphs') else 1

                    predictions = self.model(batch_data)

                    if isinstance(batch_data, dict):
                        targets = batch_data['target']
                    else:
                        targets = batch_data.target if hasattr(batch_data, 'target') else batch_data.y

                    predictions = predictions.squeeze()
                    targets = targets.squeeze()

                    if hasattr(self, 'target_mean') and hasattr(self, 'target_std'):
                        if use_survival:
                            targets = targets * self.target_std + self.target_mean
                        else:
                            predictions = predictions * self.target_std + self.target_mean
                            targets = targets * self.target_std + self.target_mean

                    loss = criterion(predictions, targets)
                    mae = F.l1_loss(predictions, targets)

                    total_loss += loss.item() * batch_size
                    total_mae += mae.item() * batch_size
                    num_samples += batch_size

        return {
            'mse': total_loss / num_samples,
            'rmse': np.sqrt(total_loss / num_samples),
            'mae': total_mae / num_samples
        }

    def predict(self, batch_data: Union[Dict[str, torch.Tensor], Data]) -> torch.Tensor:
        """Predictions for one batch in eval mode."""
        self.model.eval()

        if isinstance(batch_data, dict):
            batch_data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch_data.items()}
        else:
            batch_data = batch_data.to(self.device)

        with torch.no_grad():
            predictions = self.model(batch_data)

        return predictions


def create_path_haz_model(dataset_sample: Dict[str, torch.Tensor],
                      task: str = 'delivery',
                      **kwargs):
    """
    Build a PathHaz model with input dimensions read from dataset_sample
    ('node_features' [N, F_n], 'edge_features' [E, F_e], 'order_features' [D]); kwargs override the defaults.
    """
    from .path_haz import PathHaz

    node_feature_dim = dataset_sample['node_features'].size(1)
    edge_feature_dim = dataset_sample['edge_features'].size(1)
    order_feature_dim = dataset_sample['order_features'].size(-1) if dataset_sample['order_features'].dim() > 1 else dataset_sample['order_features'].size(0)

    default_params = {
        'node_feature_dim': node_feature_dim,
        'edge_feature_dim': edge_feature_dim,
        'order_feature_dim': order_feature_dim,
        'node_embedding_dim': 128,
        'edge_embedding_dim': 64,
        'gnn_hidden_dim': 256,
        'num_gnn_layers': 3,
        'num_heads': 4,
        'state_dim': 64,
        'task': task,
        'dropout': 0.1,
        'mlp_layers': 2,
        'include_t0_in_hazard': True
    }

    default_params.update(kwargs)

    return PathHaz(**default_params)


