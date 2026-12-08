"""Train PATH-HAZ on HSR and AVL."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch_geometric.data import Data, Batch
import numpy as np
from pathlib import Path
import json
import argparse
from datetime import datetime
try:
    import wandb
except ImportError:
    wandb = None
from tqdm import tqdm
from scipy.stats import pearsonr
import warnings
import sys
import os
import time
from collections import defaultdict

from pathhaz.model.model import create_path_haz_model, DeliveryTimePredictor
from pathhaz.model.path_haz import PathHaz
from pathhaz.base_datasets import LogisticsDeliveryDataset
from pathhaz.metrics import compute_expected_calibration_error, compute_crps, compute_d_calibration


class TrainingProfiler:
    """Per-section timer for the training loop."""
    def __init__(self):
        self.times = defaultdict(list)
        self.enabled = False  # set from PROFILE_TRAINING below

    def time_section(self, name):
        """Context manager for timing code sections."""
        class TimerContext:
            def __init__(self, profiler, section_name):
                self.profiler = profiler
                self.section = section_name
                self.start = None

            def __enter__(self):
                if self.profiler.enabled:
                    torch.cuda.synchronize() if torch.cuda.is_available() else None
                    self.start = time.perf_counter()
                return self

            def __exit__(self, *args):
                if self.profiler.enabled and self.start is not None:
                    torch.cuda.synchronize() if torch.cuda.is_available() else None
                    elapsed = time.perf_counter() - self.start
                    self.profiler.times[self.section].append(elapsed)

        return TimerContext(self, name)

    def report(self, epoch, num_batches):
        """Print profiling report."""
        if not self.enabled or not self.times:
            return

        print()
        print(f"PROFILING REPORT - Epoch {epoch} ({num_batches} batches)")

        total_time = sum(sum(times) for times in self.times.values())
        results = []

        for section, times in self.times.items():
            section_total = sum(times)
            avg_ms = (section_total / len(times)) * 1000 if times else 0
            pct = (section_total / total_time * 100) if total_time > 0 else 0
            results.append((section, section_total, avg_ms, len(times), pct))

        results.sort(key=lambda x: x[1], reverse=True)

        print(f"{'Section':<30} {'Total (s)':<12} {'Avg (ms)':<12} {'Count':<8} {'%':<8}")
        print("-" * 90)

        for section, total_s, avg_ms, count, pct in results:
            print(f"{section:<30} {total_s:>10.2f}  {avg_ms:>10.1f}  {count:>6}   {pct:>6.1f}%")

        print("-" * 90)
        print(f"{'TOTAL':<30} {total_time:>10.2f}")

        if total_time > 0:
            it_per_sec = num_batches / total_time
            sec_per_it = total_time / num_batches
            print(f"\nThroughput: {it_per_sec:.2f} it/s ({sec_per_it*1000:.1f} ms/it)")

        print()

        self.times.clear()

_training_profiler = TrainingProfiler()
_training_profiler.enabled = os.environ.get('PROFILE_TRAINING', '0') == '1'
if _training_profiler.enabled:
    print("Training profiling enabled (PROFILE_TRAINING=1)")

# PCGrad (--multi_task_method pcgrad) uses the Nash-MTL library (github.com/AvivNavon/nash-mtl),
# which is not included: clone it into pathhaz/third_party/nash_mtl to use PCGrad (see README).
NASH_MTL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'third_party', 'nash_mtl'))
if NASH_MTL_PATH not in sys.path:
    sys.path.insert(0, NASH_MTL_PATH)

try:
    from methods.weight_methods import METHODS, WeightMethods
    MULTI_TASK_METHODS_AVAILABLE = True
except ImportError:
    MULTI_TASK_METHODS_AVAILABLE = False


def _to_device_tree(obj, device):
    """Recursively move tensors (including those in lists/dicts) to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device_tree(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: _to_device_tree(v, device) for k, v in obj.items()}
    return obj

def delivery_collate_fn_single(batch):
    """Unwrap a batch of one sample; collate larger batches with LogisticsDeliveryDataset.collate_fn."""
    if len(batch) == 1:
        return batch[0]
    else:
        return LogisticsDeliveryDataset.collate_fn(batch)


def train_epoch(predictor, dataloader, optimizer, epoch, args, accumulate_grad_batches=1,
                multi_task_method=None, multi_task_weighter=None, global_step=0, loss_computer=None):
    """Train one epoch; return the mean per-sample main loss (markov_nll if present, else the total).

    Args:
        accumulate_grad_batches: batches per optimizer step
        multi_task_method: 'weighted_sum' or 'pcgrad'
        multi_task_weighter: WeightMethods instance (pcgrad), else None
        loss_computer: LossComputer instance (required)
    """
    predictor.model.train()
    total_loss = 0
    total_main_loss = 0
    num_samples = 0

    use_survival = hasattr(predictor.model, 'stats_head') or hasattr(predictor.model, 'output_head')

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    optimizer.zero_grad()

    for batch_idx, batch_data in enumerate(progress_bar):
        try:
            with _training_profiler.time_section("01_batch_prep"):
                if isinstance(batch_data, list):
                    if len(batch_data) == 1:
                        batch_data = batch_data[0]
                        samples_to_process = [batch_data]
                    else:
                        samples_to_process = batch_data
                else:
                    samples_to_process = [batch_data]

                use_true_batching = (
                    len(samples_to_process) >= 1 and
                    isinstance(predictor.model, PathHaz) and
                    use_survival and
                    hasattr(predictor.model, 'output_head') and
                    hasattr(predictor.model.output_head, 'forward_batched')
                )

            if use_true_batching:
                with _training_profiler.time_section("02_data_to_device"):
                    samples_on_device = []
                    for s in samples_to_process:
                        if isinstance(s, dict):
                            s_device = _to_device_tree(s, predictor.device)
                            samples_on_device.append(s_device)
                        else:
                            s_device = s.to(predictor.device)
                            samples_on_device.append(s_device)

                if batch_idx == 0 and epoch == 0:
                    print(f"\n[BATCH DEBUG - Epoch {epoch}, Batch {batch_idx}]")
                    print(f"  Batch size: {len(samples_on_device)}")
                    if len(samples_on_device) > 0 and isinstance(samples_on_device[0], dict):
                        print(f"  Sample keys: {list(samples_on_device[0].keys())}")
                        print(f"  Target values (first 3): {[s['target'].item() if hasattr(s['target'], 'item') else s['target'] for s in samples_on_device[:3]]}")
                        if 'path' in samples_on_device[0]:
                            print(f"  Path lengths (first 3): {[len(s['path']) for s in samples_on_device[:3]]}")

                with _training_profiler.time_section("03_forward_pass"):
                    forward_result = predictor.model(samples_on_device, return_pmf=True, return_stage_pmfs=True)
                    final_pmf, stage_pmfs, stage_states, q_matrices, stage_marginal_pmfs = forward_result

                if batch_idx == 0 and epoch == 0:
                    print(f"  PMF shape {tuple(final_pmf.shape)}, mean {final_pmf.mean().item():.4f}, "
                          f"std {final_pmf.std().item():.4f}, row sums (first 3) {final_pmf.sum(dim=1)[:3].tolist()}")

                targets_list = []
                for s in samples_on_device:
                    if isinstance(s, dict):
                        targets_list.append(s['target'])
                    else:
                        targets_list.append(s.target if hasattr(s, 'target') else s.y)

                targets = torch.stack([t.squeeze() if t.dim() > 0 else t for t in targets_list])  # [B]

                # Denormalize targets (survival head expects real minutes)
                targets_denorm = targets * predictor.target_std + predictor.target_mean

                partial_targets_batch = []
                for s in samples_on_device:
                    if isinstance(s, dict) and 'partial_targets' in s:
                        partial_targets_batch.append(s['partial_targets'])

                if len(partial_targets_batch) == len(samples_on_device):
                    partial_targets = partial_targets_batch
                else:
                    partial_targets = None

                if batch_idx == 0 and epoch == 0:
                    print(f"  Partial targets: {len(partial_targets) if partial_targets else 0}/{len(samples_on_device)} samples have partial_targets")

                with _training_profiler.time_section("04_loss_computation"):
                    if loss_computer is not None:
                        outputs = {
                            'final_pmf': final_pmf,
                            'stage_pmfs': stage_pmfs,
                            'q_matrices': q_matrices,
                            'stage_marginal_pmfs': stage_marginal_pmfs,
                        }

                        if hasattr(predictor.model, 'point_estimate_mode') and len(stage_states) > 0:
                            point_mode = predictor.model.point_estimate_mode

                            if point_mode == 'z' and predictor.model.z_point_head is not None:
                                # regression head on the final route state
                                z_final = stage_states[-1]  # [B, state_dim]
                                z_in = z_final.detach() if predictor.model.point_detach else z_final
                                point_pred_z = predictor.model.z_point_head(z_in)  # [B] in real minutes

                                # Normalize for loss computation (makes loss scale ~1)
                                point_pred_z_norm = (point_pred_z - predictor.target_mean) / predictor.target_std
                                outputs['zpoint_pred'] = point_pred_z_norm

                        stage_times = None

                        losses_dict = loss_computer.compute_losses(
                            outputs=outputs,
                            targets=targets_denorm,
                            stage_times=stage_times if stage_times else None,
                            bin_edges=predictor.model.output_head.time_edges,
                            survival_head=predictor.model.output_head,
                            use_markov_loss=args.use_markov_loss,
                            partial_targets=partial_targets
                        )

                        # main loss for logging: markov_nll if present, else the total
                        main_loss = losses_dict.get('markov_nll', losses_dict.get('total'))

                        if batch_idx == 0:
                            print(f"[Batch {batch_idx}] Losses: " + ', '.join([f"{k}={v.item():.4f}" for k, v in losses_dict.items() if v > 0]) + f"total={losses_dict.get('total', 0):.4f}" )

                        if multi_task_weighter is not None:
                            individual_losses = [loss_val for loss_name, loss_val in losses_dict.items()
                                               if loss_name != 'total' and loss_val > 0]

                            if len(individual_losses) > 1:
                                task_losses = torch.stack(individual_losses)

                                shared_params = [p for p in predictor.model.parameters() if p.requires_grad]

                                # PCGrad writes the gradients itself
                                if multi_task_method == 'pcgrad':
                                    loss, extra_outputs = multi_task_weighter.backward(
                                        losses=task_losses,
                                        shared_parameters=shared_params
                                    )
                                    # PCGrad returns loss=None; log the total
                                    loss = losses_dict['total']
                                else:
                                    loss, extra_outputs = multi_task_weighter.get_weighted_loss(
                                        losses=task_losses,
                                        shared_parameters=shared_params
                                    )

                                if 'weights' in extra_outputs and batch_idx % 100 == 0:
                                    weights = extra_outputs['weights']
                                    loss_names = [name for name in losses_dict.keys() if name != 'total' and losses_dict[name] > 0]
                                    weights_str = ', '.join([f'{name}={w:.3f}' for name, w in zip(loss_names, weights)])
                                    print(f"  Multi-task weights: {weights_str}")
                            else:
                                loss = losses_dict['total']
                        else:
                            loss = losses_dict['total']

                        if batch_idx == 0 and epoch == 0:
                            print(f"  LossComputer breakdown:")
                            for loss_name, loss_value in losses_dict.items():
                                if loss_name != 'total' and loss_value > 0:
                                    print(f"    {loss_name}: {loss_value:.4f}")
                            print(f"    total: {loss:.4f}")

                        if hasattr(args, 'use_wandb') and args.use_wandb:
                            import wandb
                            wandb_dict = {f'train/{loss_name}': loss_value
                                         for loss_name, loss_value in losses_dict.items()
                                         if loss_value > 0}
                            if wandb_dict:
                                wandb_dict['epoch'] = epoch
                                wandb.log(wandb_dict)
                    else:
                        raise RuntimeError('train_epoch: loss_computer is required')
                    batch_size = len(samples_on_device)

                    if batch_idx == 0 and epoch == 0:
                        bin_centers = predictor.model.output_head.time_grid
                        preds = (final_pmf * bin_centers).sum(dim=1)

                        pred_bins = final_pmf.argmax(dim=1)[:3]
                        target_bins = []
                        for t in targets_denorm[:3]:
                            bin_idx = predictor.model.output_head._time_to_bin(t.unsqueeze(0)).item()
                            target_bins.append(bin_idx)

                        delta_t = predictor.model.output_head.delta_t
                        print(f"  delta_t (avg): {delta_t:.2f} min")
                        print(f"  Predictions (first 3): {preds[:3].tolist()}, targets: {targets_denorm[:3].tolist()} min")
                        print(f"  PMF argmax bins (first 3): {pred_bins.tolist()}, target bins: {target_bins}")
                        print(f"  Loss: {loss.item():.4f}")
                        if len(samples_on_device) >= 2:
                            th0 = samples_on_device[0].get('temporal_history', {})
                            th1 = samples_on_device[1].get('temporal_history', {})
                            if 'snapshots' in th0 and 'snapshots' in th1:
                                print(f"  Temporal history lengths: sample0={len(th0['snapshots'])}, sample1={len(th1['snapshots'])}")
                        print()

                    total_main_loss += main_loss.item() * batch_size

                loss = loss / accumulate_grad_batches

                with _training_profiler.time_section("05_backward_pass"):
                    loss.backward()

                with _training_profiler.time_section("06_optimizer_step"):
                    if (batch_idx + 1) % accumulate_grad_batches == 0:
                        # --grad_clip_norm or --grad_clip_max_norm; > 0 enables clipping
                        _clip = getattr(args, 'grad_clip_max_norm', None) or getattr(args, 'grad_clip_norm', None)
                        if _clip and _clip > 0:
                            torch.nn.utils.clip_grad_norm_(
                                predictor.model.parameters(),
                                max_norm=float(_clip),
                            )
                        optimizer.step()
                        optimizer.zero_grad()

                total_loss += main_loss.item() * batch_size
                num_samples += batch_size

                loss_value = main_loss.item()
                postfix_dict = {
                    'loss': f'{loss_value:.4f}',
                    'avg_loss': f'{total_loss/num_samples:.4f}',
                }
                progress_bar.set_postfix(postfix_dict)

                continue

            raise RuntimeError('train_epoch: PathHaz model with survival head required')

        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            print(f"Batch data keys: {batch_data.keys() if isinstance(batch_data, dict) else 'Not a dict'}")
            raise
    
    if (batch_idx + 1) % accumulate_grad_batches != 0:
        optimizer.step()
        optimizer.zero_grad()

    if num_samples == 0:
        raise RuntimeError("train_epoch: the training loader gave no batches (is the training split empty?)")

    _training_profiler.report(epoch, batch_idx + 1)

    return total_loss / num_samples


def evaluate_with_predictions(predictor, dataloader, denormalize=True):
    """Evaluate on dataloader; return ({'mse', 'rmse', 'mae'}, predictions, targets) as numpy arrays."""
    predictor.model.eval()

    all_predictions = []
    all_targets = []

    use_survival = hasattr(predictor.model, 'stats_head') or hasattr(predictor.model, 'output_head')

    with torch.no_grad():
        for batch_data in dataloader:
            if isinstance(batch_data, list):
                if len(batch_data) == 1:
                    samples_to_process = [batch_data[0]]
                else:
                    samples_to_process = batch_data
            else:
                samples_to_process = [batch_data]

            samples_on_device = []
            for sample in samples_to_process:
                if isinstance(sample, dict):
                    sample = _to_device_tree(sample, predictor.device)
                else:
                    sample = sample.to(predictor.device)
                samples_on_device.append(sample)

            supports_return_params = isinstance(predictor.model, PathHaz)

            if hasattr(predictor.model, 'forward'):
                if supports_return_params:
                    model_output = predictor.model(samples_on_device, return_individual=False, return_embeddings=False)
                    if isinstance(model_output, tuple):
                        predictions = model_output[0]
                    else:
                        predictions = model_output
                else:
                    batch_predictions = []
                    for sample in samples_on_device:
                        pred = predictor.model(sample)
                        if not isinstance(pred, torch.Tensor):
                            pred = torch.tensor(pred, device=predictor.device)
                        batch_predictions.append(pred.squeeze())
                    predictions = torch.stack(batch_predictions)
            else:
                batch_predictions = []
                for sample in samples_on_device:
                    pred = predictor.model(sample)
                    if not isinstance(pred, torch.Tensor):
                        pred = torch.tensor(pred, device=predictor.device)
                    batch_predictions.append(pred.squeeze())
                predictions = torch.stack(batch_predictions)

            if not isinstance(predictions, torch.Tensor):
                predictions = torch.tensor(predictions, device=predictor.device)

            if predictions.dim() > 1:
                predictions = predictions.squeeze(-1)

            batch_targets = []
            for sample in samples_on_device:
                if isinstance(sample, dict):
                    target = sample['target']
                else:
                    target = sample.target if hasattr(sample, 'target') else sample.y
                if target.dim() == 0:
                    target = target.unsqueeze(0)
                batch_targets.append(target.squeeze())
            targets = torch.stack(batch_targets) if len(batch_targets) > 1 else batch_targets[0].unsqueeze(0)

            # targets are still normalized here (survival-head predictions are already in minutes)
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)

    if denormalize and hasattr(predictor, 'target_mean'):
        # survival-head predictions are in minutes; denormalize the targets only
        if use_survival:
            all_targets = all_targets * predictor.target_std + predictor.target_mean
        else:
            all_predictions = all_predictions * predictor.target_std + predictor.target_mean
            all_targets = all_targets * predictor.target_std + predictor.target_mean

        print(f"\nDenormalized with target_mean={predictor.target_mean:.2f}, target_std={predictor.target_std:.2f} "
              f"(survival head: {use_survival}): predictions mean={all_predictions.mean().item():.2f}, "
              f"std={all_predictions.std().item():.2f}; targets mean={all_targets.mean().item():.2f}, "
              f"std={all_targets.std().item():.2f}")

    mse = F.mse_loss(all_predictions, all_targets).item()
    mae = F.l1_loss(all_predictions, all_targets).item()
    rmse = np.sqrt(mse)

    all_predictions = all_predictions.numpy()
    all_targets = all_targets.numpy()

    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae
    }

    return metrics, all_predictions, all_targets


def compute_calibration_metrics(predictor, dataloader, max_samples=5000, device='cuda'):
    """CRPS, D-calibration, quantile-coverage error and ECE of the predicted PMFs on up to max_samples samples.

    Returns a dict (crps, d_cal_normalized, d_cal_chi2, d_cal_p_value, d_cal_last_bin,
    d_cal_last_bin_deficit, mean_quantile_error, ece, n_samples_evaluated), or None without PMFs.
    """
    predictor.model.eval()

    all_pmfs = []
    all_targets = []
    n_samples = 0

    if hasattr(predictor.model, 'output_head'):
        time_grid = predictor.model.output_head.time_grid.cpu().numpy()
    else:
        print("Warning: model has no output_head; skipping calibration metrics")
        return None

    with torch.no_grad():
        for batch_data in dataloader:
            if n_samples >= max_samples:
                break

            if isinstance(batch_data, list):
                samples_to_process = batch_data if len(batch_data) > 1 else [batch_data[0]]
            else:
                samples_to_process = [batch_data]

            samples_on_device = []
            for sample in samples_to_process:
                if isinstance(sample, dict):
                    sample = _to_device_tree(sample, device)
                else:
                    sample = sample.to(device)
                samples_on_device.append(sample)

            try:
                forward_result = predictor.model(samples_on_device, return_pmf=True, return_stage_pmfs=True)

                if isinstance(forward_result, tuple) and len(forward_result) >= 5:
                    final_pmf = forward_result[0]
                elif isinstance(forward_result, tuple):
                    final_pmf = forward_result[0]
                else:
                    final_pmf = forward_result

                if isinstance(final_pmf, list):
                    final_pmf = torch.stack(final_pmf)

                if final_pmf.dim() == 1:
                    final_pmf = final_pmf.unsqueeze(0)

                batch_targets = []
                for sample in samples_on_device:
                    if isinstance(sample, dict):
                        target = sample['target']
                    else:
                        target = sample.target if hasattr(sample, 'target') else sample.y
                    if target.dim() == 0:
                        target = target.unsqueeze(0)
                    batch_targets.append(target.squeeze())
                targets = torch.stack(batch_targets) if len(batch_targets) > 1 else batch_targets[0].unsqueeze(0)

                if hasattr(predictor, 'target_mean'):
                    targets = targets * predictor.target_std + predictor.target_mean

                all_pmfs.append(final_pmf.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                n_samples += len(targets)

            except Exception as e:
                continue

    if len(all_pmfs) == 0:
        return None

    all_pmfs = np.concatenate(all_pmfs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    if len(all_targets) > max_samples:
        all_pmfs = all_pmfs[:max_samples]
        all_targets = all_targets[:max_samples]

    N = len(all_targets)

    crps = compute_crps(all_pmfs, all_targets, time_grid)

    d_cal_results = compute_d_calibration(all_pmfs, all_targets, time_grid, n_bins=10)
    d_cal_normalized = d_cal_results['d_cal_normalized']
    chi2_stat = d_cal_results['d_cal_statistic']
    p_value = d_cal_results['d_cal_p_value']
    bin_counts = d_cal_results['bin_counts']
    expected_count = d_cal_results['expected_count']

    cdf = np.cumsum(all_pmfs, axis=1)
    quantile_errors = []
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        predicted_quantiles = np.zeros(N)
        for i in range(N):
            # Find time where CDF crosses q
            idx = np.searchsorted(cdf[i], q)
            if idx >= len(time_grid):
                predicted_quantiles[i] = time_grid[-1]
            elif idx == 0:
                predicted_quantiles[i] = time_grid[0]
            else:
                t_low, t_high = time_grid[idx-1], time_grid[idx]
                c_low, c_high = cdf[i, idx-1], cdf[i, idx]
                if c_high > c_low:
                    predicted_quantiles[i] = t_low + (q - c_low) / (c_high - c_low) * (t_high - t_low)
                else:
                    predicted_quantiles[i] = t_low

        # Actual coverage: fraction of targets below predicted quantile
        actual_coverage = np.mean(all_targets <= predicted_quantiles)
        quantile_errors.append(abs(actual_coverage - q))

    mean_quantile_error = np.mean(quantile_errors)

    ece = compute_expected_calibration_error(all_pmfs, all_targets, time_grid, n_bins=10)

    return {
        'crps': float(crps),
        'd_cal_normalized': float(d_cal_normalized),
        'd_cal_chi2': float(chi2_stat),
        'd_cal_p_value': float(p_value),
        'd_cal_last_bin': int(bin_counts[-1]),
        'd_cal_last_bin_deficit': int(bin_counts[-1] - expected_count),
        'mean_quantile_error': float(mean_quantile_error),
        'ece': float(ece),
        'n_samples_evaluated': N
    }



def _rng_state():
    """State of every RNG stream used in an epoch (Python, NumPy, torch, CUDA).

    Stored in the resume checkpoint so that a resumed run draws the same shuffling and
    dropout as an uninterrupted run with the same seed.
    """
    import random
    import numpy as np
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else None),
    }


def _restore_rng_state(st):
    import random
    import numpy as np
    if not st:
        return False
    random.setstate(st['python'])
    np.random.set_state(st['numpy'])
    torch.set_rng_state(st['torch'].cpu()
                        if hasattr(st['torch'], 'cpu') else st['torch'])
    if st.get('torch_cuda') is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([t.cpu() for t in st['torch_cuda']])
        except Exception as e:
            print(f"   warning: could not restore CUDA RNG state: {e}")
    return True


def main(args):
    """Load the splits, train with early stopping, then evaluate the best checkpoint on the test split."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    if args.use_wandb:
        config_dict = {k: v for k, v in vars(args).items()
                      if v is not None and not callable(v) and not k.startswith('_')}

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        microseconds = datetime.now().microsecond
        pid = os.getpid()

        wandb_kwargs = {
            'project': args.wandb_project,
            'name': f"{args.model}_delivery_{timestamp}_{microseconds:06d}_{pid}"
        }

        if args.wandb_group:
            wandb_kwargs['group'] = args.wandb_group

        if args.wandb_tags:
            wandb_kwargs['tags'] = [tag.strip() for tag in args.wandb_tags.split(',')]

        # config is added with setdefaults, so values already in wandb.config take precedence
        wandb.init(**wandb_kwargs)

        wandb.config.setdefaults(config_dict)

        wandb.define_metric("epoch")
        wandb.define_metric("train_loss", step_metric="epoch")
        wandb.define_metric("val_rmse", step_metric="epoch")
        wandb.define_metric("val_mae", step_metric="epoch")
        wandb.define_metric("lr", step_metric="epoch")
        wandb.define_metric("test_rmse", step_metric="epoch")
        wandb.define_metric("test_mae", step_metric="epoch")
        wandb.define_metric("test_correlation", step_metric="epoch")

        wandb.define_metric("val_crps", step_metric="epoch")
        wandb.define_metric("val_d_cal", step_metric="epoch")
        wandb.define_metric("val_d_cal_last_bin", step_metric="epoch")
        wandb.define_metric("val_quantile_error", step_metric="epoch")
        wandb.define_metric("val_ece", step_metric="epoch")

        wandb.define_metric("test_crps", step_metric="epoch")
        wandb.define_metric("test_d_cal", step_metric="epoch")
        wandb.define_metric("test_d_cal_last_bin", step_metric="epoch")
        wandb.define_metric("test_quantile_error", step_metric="epoch")
        wandb.define_metric("test_ece", step_metric="epoch")

        wandb.define_metric("train/*", step_metric="epoch")

        # copy wandb.config (which may override the command line) back into args
        for key, value in wandb.config.items():
            if hasattr(args, key):
                if key == 'point_hidden_dims' and isinstance(value, (list, tuple)):
                    setattr(args, key, [int(v) for v in value])
                else:
                    setattr(args, key, value)

    # without a point-head loss, predictions come from the PMF
    point_head_active = False
    if hasattr(args, 'loss_terms') and args.loss_terms:
        point_head_active = 'point_head' in args.loss_terms

    if not point_head_active and args.point_estimate_mode != 'none':
        original_mode = args.point_estimate_mode

        args.point_estimate_mode = 'none'

        print(f"\nWarning: point_head loss inactive, so point_estimate_mode '{original_mode}' -> 'none' (no point head is built)\n")

    # HSR / AVL: splits and loaders from pathhaz.model.external_datasets
    preprocessed_splits_loaded = False
    if args.dataset is not None:
        from pathhaz.model.external_datasets import create_external_dataloaders

        print(f"\nLoading external dataset: {args.dataset.upper()}")
        split_config = {
            'data_dir': args.hsr_data_dir,
            'max_total_trips': args.max_total_trips,
            'max_stations': args.max_stations,
            'min_stations': args.min_stations,
            'min_travel_time_minutes': args.min_travel_time_minutes,
            'max_travel_time_minutes': args.max_travel_time_minutes,
            'enable_subroutes': args.enable_subroutes,
            'build_temporal_snapshots': args.build_temporal_snapshots,
            'build_train_history': args.build_train_history,
            'use_route_graph': args.use_route_graph,
            'history_length': args.history_length,
            'subgraph_hops': args.subgraph_hops,
            'same_train_history_length': args.same_train_history_length,
            'temporal_lookback_days': args.temporal_lookback_days,
            'train_history_hour_bucket_size': args.train_history_hour_bucket_size,
            'service_id_file': args.service_id_file,
            'train_history_scope': args.train_history_scope,
            'snapshot_strict_past': args.snapshot_strict_past,
            'calendar_features': args.calendar_features,
            'standardize_features': args.standardize_features,
            'seed': args.seed,
        }
        # Drop None values so HSRSplitConfig keeps its own defaults
        split_config = {k: v for k, v in split_config.items() if v is not None}

        train_loader_ext, val_loader_ext, test_loader_ext, ext_adapter, ext_config, splits = \
            create_external_dataloaders(
                args.dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                split_config=split_config,
                precompute=False,
            )
        train_dataset = train_loader_ext.dataset
        val_dataset = val_loader_ext.dataset
        test_dataset = test_loader_ext.dataset
        dataset = train_dataset

        # attributes the trainer reads from every dataset
        for ds in (train_dataset, val_dataset, test_dataset):
            ds.target_mean = ext_adapter.target_mean
            ds.target_std = ext_adapter.target_std
            ds.max_delivery_time = ext_config.max_time
            ds.include_temporal_history = bool(args.use_temporal_history)
            ds.snapshots = []
            ds.get_statistics = lambda _adapter=ext_adapter, _ds=ds: {
                'num_instances': len(_ds),
                'delivery_time': {
                    'mean': float(_adapter.target_mean),
                    'std': float(_adapter.target_std),
                },
                'path_length': {'mean': 0.0, 'std': 0.0},
            }

        target_mean = ext_adapter.target_mean
        target_std = ext_adapter.target_std
        preprocessed_splits_loaded = True
        print(f"Split sizes train/val/test: {len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}, "
              f"target_mean={target_mean:.2f}, target_std={target_std:.2f}, max_time={ext_config.max_time:.1f}")

    target_mean = dataset.target_mean
    target_std = dataset.target_std

    # HSR / AVL samples are dicts; the batch is kept as a list
    collate_fn = lambda b: b

    stats = dataset.get_statistics()
    print(f"\nDataset statistics: {stats['num_instances']} instances, "
          f"delivery time {stats['delivery_time']['mean']:.1f} ± {stats['delivery_time']['std']:.1f} min, "
          f"path length {stats['path_length']['mean']:.1f} ± {stats['path_length']['std']:.1f}")

    sample_targets = []
    for i in range(min(100, len(dataset))):
        sample = dataset[i]
        sample_targets.append(sample['target'].item())

    print(f"Normalized targets of the first {len(sample_targets)} samples: mean {np.mean(sample_targets):.1f}, "
          f"std {np.std(sample_targets):.1f}, min {np.min(sample_targets):.1f}, max {np.max(sample_targets):.1f}")

    
    print(f"\nDataset splits:")
    print(f"  Train: {len(train_dataset)} instances")
    print(f"  Val: {len(val_dataset)} instances")
    print(f"  Test: {len(test_dataset)} instances")

    # Subsample each split to at most --max_samples_per_split instances
    if args.max_samples_per_split is not None and args.max_samples_per_split > 0:
        print(f"\nSubsampling each split to at most {args.max_samples_per_split} samples")
        from torch.utils.data import Subset

        if len(train_dataset) > args.max_samples_per_split:
            train_indices = torch.randperm(len(train_dataset))[:args.max_samples_per_split].tolist()
            train_dataset = Subset(train_dataset, train_indices)
            print(f"  Train subsampled: {len(train_dataset)} instances")

        if len(val_dataset) > args.max_samples_per_split:
            val_indices = torch.randperm(len(val_dataset))[:args.max_samples_per_split].tolist()
            val_dataset = Subset(val_dataset, val_indices)
            print(f"  Val subsampled: {len(val_dataset)} instances")

        if len(test_dataset) > args.max_samples_per_split:
            test_indices = torch.randperm(len(test_dataset))[:args.max_samples_per_split].tolist()
            test_dataset = Subset(test_dataset, test_indices)
            print(f"  Test subsampled: {len(test_dataset)} instances")

        print(f"\n  Split sizes after subsampling:")
        print(f"    Train: {len(train_dataset)} instances")
        print(f"    Val: {len(val_dataset)} instances")
        print(f"    Test: {len(test_dataset)} instances")

        if args.save_order_ids:
            print(f"\n  Extracting order IDs from the subsampled splits")

            def extract_order_ids(dataset, split_name):
                """Extract order IDs from a dataset (handles Subset wrapper)."""
                order_ids = []
                for i in range(len(dataset)):
                    try:
                        sample = dataset[i]
                        if isinstance(sample, dict) and 'order_id' in sample:
                            order_ids.append(sample['order_id'])
                        else:
                            order_ids.append(f"unknown_{i}")
                    except Exception as e:
                        order_ids.append(f"error_{i}")
                return order_ids

            if args.save_path:
                base_path = args.save_path.replace('.pt', '')
            else:
                base_path = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            order_ids_file = f"{base_path}_order_ids.json"

            order_ids_data = {
                'timestamp': datetime.now().isoformat(),
                'seed': args.seed,
                'max_samples_per_split': args.max_samples_per_split,
                'preprocessed_dir': args.preprocessed_dir,
                'train': {
                    'size': len(train_dataset),
                    'order_ids': extract_order_ids(train_dataset, 'train')
                },
                'val': {
                    'size': len(val_dataset),
                    'order_ids': extract_order_ids(val_dataset, 'val')
                },
                'test': {
                    'size': len(test_dataset),
                    'order_ids': extract_order_ids(test_dataset, 'test')
                }
            }

            with open(order_ids_file, 'w') as f:
                json.dump(order_ids_data, f, indent=2)

            print(f"  Order IDs saved to: {order_ids_file}")
            print(f"     Train: {len(order_ids_data['train']['order_ids'])} order IDs")
            print(f"     Val: {len(order_ids_data['val']['order_ids'])} order IDs")
            print(f"     Test: {len(order_ids_data['test']['order_ids'])} order IDs")

    def worker_init_fn(worker_id):
        """Build the graph cache in each worker process (workers do not share the main process cache)."""
        import torch
        worker_info = torch.utils.data.get_worker_info()
        dataset = worker_info.dataset

        if hasattr(dataset, 'snapshots') and hasattr(dataset, 'include_temporal_history'):
            if dataset.include_temporal_history and len(dataset.snapshots) > 0:
                dataset._precompute_graph_cache(verbose=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=not (args.use_temporal_split or args.preprocessed_dir),
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False,
        persistent_workers=True if args.num_workers > 0 else False,
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None
    )
    
    sample_data = dataset[0]

    # Get max_time from dataset (which may have been filtered by max_delivery_threshold)
    max_time = getattr(dataset, 'max_delivery_time', 8*1440.0)
    if args.max_delivery_threshold is not None:
        print(f"Survival-head max_time: {max_time:.1f} min ({max_time/1440:.2f} days), after max_delivery_threshold")
    else:
        print(f"Survival-head max_time: {max_time:.1f} min ({max_time/1440:.2f} days)")

    bin_edges = None  # uniform bins of width max_time / num_time_bins
    print(f"Uniform time bins: {args.num_time_bins} bins of {max_time / args.num_time_bins:.2f} min on [0, {max_time:.1f}] min")

    hazard_init_mean_minutes = None
    if args.hazard_init_calibrate and hasattr(dataset, 'target_mean'):
        hazard_init_mean_minutes = dataset.target_mean
        print(f"Hazard init calibrated to the target mean {hazard_init_mean_minutes:.1f} min "
              f"(target_std {dataset.target_std:.4f})")
    else:
        print("Hazard init not calibrated (hazard_init_calibrate is off or dataset has no target_mean)")

    feature_dim_overrides = {}
    if args.node_feature_dim is not None:
        feature_dim_overrides['node_feature_dim'] = args.node_feature_dim
        print(f"  Overriding node_feature_dim: {args.node_feature_dim}")
    if args.edge_feature_dim is not None:
        feature_dim_overrides['edge_feature_dim'] = args.edge_feature_dim
        print(f"  Overriding edge_feature_dim: {args.edge_feature_dim}")

    model = create_path_haz_model(
        sample_data,
        task='delivery',
        node_embedding_dim=args.node_embedding_dim,
        edge_embedding_dim=args.edge_embedding_dim,
        gnn_hidden_dim=args.gnn_hidden_dim,
        **feature_dim_overrides,
        num_gnn_layers=args.num_gnn_layers,
        num_heads=args.num_heads,
        state_dim=args.state_dim,
        num_time_bins=args.num_time_bins,
        max_time=max_time,
        bin_edges=bin_edges,
        closed_world=args.closed_world,
        hazard_init_mean_minutes=hazard_init_mean_minutes,
        use_monotonic_state=args.use_monotonic_state,
        handle_censoring=args.handle_censoring,
        snapshot_mode=args.snapshot_mode,
        weather_attention_dim=args.weather_attention_dim,
        use_snapshot_age=args.use_snapshot_age,
        use_bin_relative_age=args.use_bin_relative_age,
        use_candidate_tod_in_query=args.use_candidate_tod_in_query,
        gnn_mode=args.gnn_mode,
        use_fixed_initialization=args.use_fixed_initialization,
        use_gradient_clipping=args.use_gradient_clipping,
        hazard_mlp_hidden_dims=args.hazard_mlp_hidden_dims,
        feature_mlp_hidden_dims=args.feature_mlp_hidden_dims,
        include_t0_in_hazard=args.include_t0_in_hazard,
        hazard_mlp_mode=args.hazard_mlp_mode,
        use_stage_position=args.use_stage_position,
        point_estimate_mode=args.point_estimate_mode,
        point_detach=args.point_detach,
        point_loss_metric=args.point_loss_metric,
        point_huber_delta=args.point_huber_delta,
        point_hidden_dims=tuple(args.point_hidden_dims) if args.point_hidden_dims else (128, 64),
        point_output_mode=args.point_output_mode,
        dropout=args.dropout,
        mlp_layers=args.mlp_layers
    )
    
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")

    if args.model == 'path_haz' and hasattr(model, 'register_gradient_hooks'):
        model.register_gradient_hooks()
        print("Gradient hooks registered (encoder gradient statistics)")

    predictor = DeliveryTimePredictor(model, device_str)
    predictor.target_mean = target_mean
    predictor.target_std = target_std
    print(f"\nTarget normalization: mean {predictor.target_mean:.2f} min, std {predictor.target_std:.2f} min")

    from pathhaz.model.loss_computer import LossComputer
    if hasattr(args, 'loss_params'):
        loss_computer = LossComputer(
            args.loss_params,
            device,
            target_mean=predictor.target_mean,
            target_std=predictor.target_std
        )
        num_active = sum([
            args.loss_params.get('use_markov_nll', False),
            args.loss_params.get('use_marginal_nll', False),
            args.loss_params.get('use_ibs', False),
            args.loss_params.get('use_point_head', False),
        ])
        print(f"LossComputer initialized with {num_active} active losses")
    else:
        loss_computer = None
        print("Warning: no loss_params, so no LossComputer (train_epoch requires one)")

    if args.model == 'path_haz' and hasattr(model, 'output_head'):
        hazard_params = []
        other_params = []
        for name, param in model.named_parameters():
            if 'hazard_mlp' in name:
                hazard_params.append(param)
            else:
                other_params.append(param)

        optimizer = optim.Adam([
            {'params': other_params, 'weight_decay': args.weight_decay},
            {'params': hazard_params, 'weight_decay': 0.0, 'lr': args.lr * 2.0}
        ], lr=args.lr)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            min_lr=args.min_lr,
        )
        print(f"Using ReduceLROnPlateau scheduler: factor={args.scheduler_factor}, patience={args.scheduler_patience}, min_lr={args.min_lr}")

    elif args.scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.scheduler_step_size,
            gamma=args.scheduler_factor,
        )
        print(f"Using StepLR scheduler: step_size={args.scheduler_step_size}, gamma={args.scheduler_factor}")

    elif args.scheduler_type == 'exponential':
        scheduler = optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=args.scheduler_factor,
        )
        print(f"Using ExponentialLR scheduler: gamma={args.scheduler_factor}")

    elif args.scheduler_type == 'none':
        scheduler = None
        print("No learning rate scheduler")

    else:
        raise ValueError(f"Unknown scheduler type: {args.scheduler_type}")
    
    multi_task_weighter = None
    if hasattr(args, 'loss_params') and args.loss_params.get('multi_task_method'):
        multi_task_method = args.loss_params['multi_task_method']
    else:
        multi_task_method = args.multi_task_method if hasattr(args, 'multi_task_method') else None

    use_multi_task = (
        hasattr(args, 'loss_params') and args.loss_params.get('multi_task_method', 'weighted_sum') != 'weighted_sum'
    )

    if use_multi_task and multi_task_method and multi_task_method != 'weighted_sum':
        if not MULTI_TASK_METHODS_AVAILABLE:
            print(f"Warning: multi-task method '{multi_task_method}' needs the Nash-MTL library, which was not found; using weighted_sum")
            multi_task_method = 'weighted_sum'
        else:
            print(f"Initializing multi-task method: {multi_task_method}")

            weighter_kwargs = {}

            try:
                if hasattr(args, 'loss_params'):
                    n_tasks = sum([
                        args.loss_params.get('use_markov_nll', False) or args.loss_params.get('use_marginal_nll', False) or args.loss_params.get('use_ibs', False),
                        args.loss_params.get('use_point_head', False)
                    ])
                else:
                    n_tasks = 2

                multi_task_weighter = WeightMethods(
                    method=multi_task_method,
                    n_tasks=n_tasks,
                    device=device,
                    **weighter_kwargs
                )
                print(f"  Initialized {multi_task_method} with n_tasks={n_tasks}, {weighter_kwargs}")
            except Exception as e:
                print(f"  Error initializing {multi_task_method}: {e}; using weighted_sum")
                multi_task_method = 'weighted_sum'
                multi_task_weighter = None

    if args.use_wandb:
        wandb.watch(model)

    start_epoch = 0
    if args.resume_from_checkpoint:
        print(f"\nResuming from checkpoint {args.resume_from_checkpoint}")
        try:
            checkpoint = torch.load(args.resume_from_checkpoint, map_location='cpu', weights_only=False)

            # strict=False: missing or unexpected keys are reported below instead of raising
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("Loaded model weights")
            if unexpected_keys:
                print(f"   Warning: Unexpected keys (ignored): {unexpected_keys[:5]}")
            if missing_keys:
                print(f"   Warning: Missing keys (initialized randomly): {missing_keys[:5]}")

            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print("Loaded optimizer state")

            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_rmse = checkpoint.get('val_rmse', float('inf'))
            best_val_crps = checkpoint.get('val_crps', float('inf'))
            best_val_ece = checkpoint.get('val_ece', float('inf'))

            print("Checkpoint state:")
            print(f"   Epoch: {checkpoint.get('epoch', 0)} (will start from {start_epoch})")
            print(f"   Best Val RMSE: {best_val_rmse:.4f} minutes")
            if best_val_crps < float('inf'):
                print(f"   Best Val CRPS: {best_val_crps:.2f} minutes")

            # Restore every RNG stream, otherwise the continuation does not
            # match an uninterrupted run of the same seed.
            if _restore_rng_state(checkpoint.get('rng_state')):
                print("Restored RNG state (resume is seed-equivalent)")

            if 'scheduler_state_dict' in checkpoint and scheduler is not None:
                try:
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    print("Loaded scheduler state")
                except:
                    print("Warning: Could not load scheduler state (will start fresh)")

        except Exception as e:
            print(f"Error loading checkpoint: {e}; training from scratch")
            start_epoch = 0
            best_val_rmse = float('inf')
            best_val_crps = float('inf')
            best_val_ece = float('inf')
    else:
        best_val_rmse = float('inf')
        best_val_crps = float('inf')
        best_val_ece = float('inf')

    patience_counter = 0
    global_step = 0

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(predictor, train_loader, optimizer, epoch, args,
                               args.accumulate_grad_batches,
                               multi_task_method=multi_task_method,
                               multi_task_weighter=multi_task_weighter,
                               loss_computer=loss_computer,
                               global_step=global_step)
        global_step += len(train_loader)

        # Check normalizer initialization after first epoch
        if epoch == start_epoch and hasattr(predictor.model, 'edge_normalizer'):
            edge_norm = predictor.model.edge_normalizer
            node_norm = predictor.model.node_normalizer

            if not edge_norm.initialized:
                print(f"Edge normalizer running_mean[:5] {edge_norm.running_mean[:5] if len(edge_norm.running_mean) >= 5 else edge_norm.running_mean}, "
                      f"running_std[:5] {edge_norm.running_std[:5] if len(edge_norm.running_std) >= 5 else edge_norm.running_std}")
                raise RuntimeError("Edge feature normalizer not initialized after the first epoch; features would be unnormalized")

            if not node_norm.initialized:
                raise RuntimeError("Node feature normalizer not initialized after the first epoch; features would be unnormalized")

            print("\nFeature normalizers initialized")
            print(f"  edge running_mean[:5]: {edge_norm.running_mean[:5]}")
            print(f"  edge running_std[:5]: {edge_norm.running_std[:5]}")
            print(f"  node running_mean: {node_norm.running_mean}")
            print(f"  node running_std: {node_norm.running_std}")

            # freeze the feature normalizers after the first epoch
            edge_norm.freeze()
            node_norm.freeze()
            print("  Normalizer statistics frozen\n")

        val_metrics = predictor.evaluate(val_loader)
        val_rmse = val_metrics['rmse']
        
        
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            if args.scheduler_type == 'plateau':
                scheduler.step(val_rmse)
            else:
                scheduler.step()
        
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != current_lr:
            print(f"  Learning rate changed from {current_lr:.6f} to {new_lr:.6f}")
            
        print(f"\nEpoch {epoch}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val RMSE: {val_rmse:.4f} minutes")
        print(f"  Val MAE: {val_metrics['mae']:.4f} minutes")

        # CRPS / ECE on the validation split every --compute_calibration_every_n_epochs epochs (0 disables)
        cal_metrics = None
        compute_cal_every_n = getattr(args, 'compute_calibration_every_n_epochs', 0)
        if compute_cal_every_n > 0 and epoch % compute_cal_every_n == 0:
            try:
                cal_metrics = compute_calibration_metrics(
                    predictor, val_loader,
                    max_samples=getattr(args, 'calibration_max_samples', 5000),
                    device=device_str
                )
                if cal_metrics:
                    print(f"  Val CRPS: {cal_metrics['crps']:.2f} minutes")
                    print(f"  Val D-cal: {cal_metrics['d_cal_normalized']:.2f} (normalized)")
                    print(f"  Val D-cal last bin: {cal_metrics['d_cal_last_bin']} ({cal_metrics['d_cal_last_bin_deficit']:+d} from expected)")
                    print(f"  Val Quantile Error: {cal_metrics['mean_quantile_error']*100:.2f}%")
                    print(f"  Val ECE: {cal_metrics['ece']:.4f}")
                    # track best calibration metrics and save checkpoints for them
                    def _save_sidecar(suffix, metric_name, metric_value):
                        stem = (args.save_path[:-3] if args.save_path.endswith('.pt')
                                else args.save_path)
                        ck = {
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'val_rmse': val_rmse,
                            'val_crps': cal_metrics['crps'],
                            'val_ece': cal_metrics['ece'],
                            'selected_on': metric_name,
                            'selected_value': metric_value,
                            'args': args,
                            'loss_params': getattr(args, 'loss_params', None),
                        }
                        if scheduler is not None:
                            ck['scheduler_state_dict'] = scheduler.state_dict()
                        torch.save(ck, f'{stem}_{suffix}.pt')

                    if cal_metrics['ece'] < best_val_ece:
                        best_val_ece = cal_metrics['ece']
                        print(f"  New best Val ECE: {best_val_ece:.4f}")
                        try:
                            _save_sidecar('bestece', 'val_ece', best_val_ece)
                            print(f"  Saved ECE-selected checkpoint (ep {epoch})")
                        except Exception as _e:
                            print(f"  Warning: could not save ECE checkpoint: {_e}")

                    if cal_metrics['crps'] < best_val_crps:
                        best_val_crps = cal_metrics['crps']
                        try:
                            _save_sidecar('bestcrps', 'val_crps', best_val_crps)
                            print(f"  Saved CRPS-selected checkpoint (ep {epoch})")
                        except Exception as _e:
                            print(f"  Warning: could not save CRPS checkpoint: {_e}")
                        print(f"  New best Val CRPS: {best_val_crps:.2f} minutes")
            except Exception as e:
                print(f"  Warning: Could not compute calibration metrics: {e}")

        if args.use_wandb:
            wandb_dict = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_rmse': val_rmse,
                'val_mae': val_metrics['mae'],
                'lr': optimizer.param_groups[0]['lr'],
            }
            if cal_metrics:
                wandb_dict['val_crps'] = cal_metrics['crps']
                wandb_dict['val_d_cal'] = cal_metrics['d_cal_normalized']
                wandb_dict['val_d_cal_last_bin'] = cal_metrics['d_cal_last_bin']
                wandb_dict['val_quantile_error'] = cal_metrics['mean_quantile_error']
                wandb_dict['val_ece'] = cal_metrics['ece']
            wandb.log(wandb_dict)
        
        # model selection: best validation RMSE
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': val_rmse,
                'val_crps': best_val_crps if best_val_crps < float('inf') else None,
                'args': args,
                'loss_params': args.loss_params if hasattr(args, 'loss_params') else None
            }
            if scheduler is not None:
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
            torch.save(checkpoint, args.save_path)

            if hasattr(args, 'loss_params'):
                if args.save_path.endswith('.pt'):
                    loss_params_path = args.save_path.replace('.pt', '_loss_params.json')
                else:
                    loss_params_path = args.save_path + '_loss_params.json'
                with open(loss_params_path, 'w') as f:
                    json.dump(args.loss_params, f, indent=2)
            
            print(f"  Saved best model with RMSE: {val_rmse:.4f}")
        else:
            patience_counter += 1

        # Resume checkpoint, written every epoch (the best-model checkpoint above is
        # written only on improvement). Saved to a temp file and renamed, so a crash
        # mid-write cannot corrupt it.
        try:
            _resume_path = (args.save_path[:-3] if args.save_path.endswith('.pt')
                            else args.save_path) + '_resume.pt'
            _resume_ckpt = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': best_val_rmse,
                'val_crps': best_val_crps if best_val_crps < float('inf') else None,
                'rng_state': _rng_state(),
                'args': args,
                'loss_params': getattr(args, 'loss_params', None),
            }
            if scheduler is not None:
                _resume_ckpt['scheduler_state_dict'] = scheduler.state_dict()
            torch.save(_resume_ckpt, _resume_path + '.tmp')
            os.replace(_resume_path + '.tmp', _resume_path)
        except Exception as _e:
            print(f"  warning: could not write resume checkpoint: {_e}")

        if getattr(args, 'save_all_epochs', False):
            if args.save_path.endswith('.pt'):
                base_path = args.save_path[:-3]
            else:
                base_path = args.save_path
            epoch_dir = f"{base_path}_epochs"
            os.makedirs(epoch_dir, exist_ok=True)

            epoch_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': val_rmse,
                'train_loss': train_loss,
                'args': args,
                'loss_params': args.loss_params if hasattr(args, 'loss_params') else None
            }
            if scheduler is not None:
                epoch_checkpoint['scheduler_state_dict'] = scheduler.state_dict()

            epoch_path = os.path.join(epoch_dir, f"epoch_{epoch:03d}.pt")
            torch.save(epoch_checkpoint, epoch_path)
            print(f"  Saved epoch {epoch} checkpoint to {epoch_path}")

        # early stopping on validation RMSE
        if patience_counter >= args.patience:
            print(f"Early stopping triggered after {epoch} epochs "
                  f"({patience_counter} without a val-RMSE improvement)",
                  flush=True)
            break

    # Load best model and test
    try:
        checkpoint = torch.load(args.save_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print("Loaded best checkpoint for testing")
    except (RuntimeError, KeyError, FileNotFoundError) as e:
        print(f"Warning: Could not load checkpoint: {str(e)[:100]}...")
        print("Using current model state for testing")
    
    test_metrics, test_preds, test_targets = evaluate_with_predictions(predictor, test_loader)    

    test_rmse = test_metrics['rmse']
    test_mae = test_metrics['mae']
    
    if len(test_preds) > 1:
        test_corr, _ = pearsonr(test_preds, test_targets)
    else:
        test_corr = 0.0
    
    # baseline: predict the mean test target
    baseline_pred = np.mean(test_targets)
    baseline_errors = (test_targets - baseline_pred) ** 2
    baseline_rmse = np.sqrt(np.mean(baseline_errors))
    
    print("\n" + "="*50)
    print("FINAL TEST RESULTS")
    print("="*50)
    print(f"Test RMSE: {test_rmse:.1f} min")
    print(f"Test MAE: {test_mae:.1f} min")
    print(f"Test Correlation: {test_corr:.3f}")
    print(f"Baseline RMSE: {baseline_rmse:.1f} min")
    improvement = (baseline_rmse - test_rmse) / baseline_rmse * 100 if baseline_rmse > 0 else 0
    print(f"Improvement: {improvement:.1f}%")
    
    print("\nSample predictions:")
    num_examples = min(30, len(test_preds))
    for i in range(num_examples):
        print(f"  Actual: {test_targets[i]:.1f} min, Predicted: {test_preds[i]:.1f} min, "
              f"Error: {abs(test_preds[i] - test_targets[i]):.1f} min")
    
    print("\nPrediction analysis:")
    print(f"  Prediction mean: {np.mean(test_preds):.1f} min")
    print(f"  Prediction std: {np.std(test_preds):.1f} min")
    print(f"  Actual mean: {np.mean(test_targets):.1f} min")
    print(f"  Actual std: {np.std(test_targets):.1f} min")

    # test-set calibration metrics, computed once after training
    test_cal_metrics = None
    try:
        print("\nComputing test set calibration metrics...")
        test_cal_metrics = compute_calibration_metrics(
            predictor, test_loader,
            max_samples=getattr(args, 'calibration_max_samples', 5000),
            device=device_str
        )
        if test_cal_metrics:
            print(f"  Test CRPS: {test_cal_metrics['crps']:.2f} minutes")
            print(f"  Test D-cal: {test_cal_metrics['d_cal_normalized']:.2f} (normalized)")
            print(f"  Test D-cal last bin: {test_cal_metrics['d_cal_last_bin']} ({test_cal_metrics['d_cal_last_bin_deficit']:+d} from expected)")
            print(f"  Test Quantile Error: {test_cal_metrics['mean_quantile_error']*100:.2f}%")
            print(f"  Test ECE: {test_cal_metrics['ece']:.4f}")
    except Exception as e:
        print(f"  Warning: Could not compute test calibration metrics: {e}")

    if args.use_wandb:
        wandb_test_dict = {
            'epoch': epoch,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'test_correlation': test_corr,
            'baseline_rmse': baseline_rmse,
            'improvement_percent': improvement
        }
        if test_cal_metrics:
            wandb_test_dict['test_crps'] = test_cal_metrics['crps']
            wandb_test_dict['test_d_cal'] = test_cal_metrics['d_cal_normalized']
            wandb_test_dict['test_d_cal_last_bin'] = test_cal_metrics['d_cal_last_bin']
            wandb_test_dict['test_quantile_error'] = test_cal_metrics['mean_quantile_error']
            wandb_test_dict['test_ece'] = test_cal_metrics['ece']
        wandb.log(wandb_test_dict)
    
    results = {
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'best_val_rmse': float(best_val_rmse),
        'best_val_crps': float(best_val_crps) if best_val_crps < float('inf') else None,
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'test_correlation': float(test_corr),
        'baseline_rmse': float(baseline_rmse),
        'improvement_percent': float(improvement),
        'prediction_stats': {
            'pred_mean': float(np.mean(test_preds)),
            'pred_std': float(np.std(test_preds)),
            'actual_mean': float(np.mean(test_targets)),
            'actual_std': float(np.std(test_targets))
        },
        'args': vars(args)
    }

    if test_cal_metrics:
        results['calibration_metrics'] = {
            'test_crps': float(test_cal_metrics['crps']),
            'test_d_cal': float(test_cal_metrics['d_cal_normalized']),
            'test_d_cal_chi2': float(test_cal_metrics['d_cal_chi2']),
            'test_d_cal_p_value': float(test_cal_metrics['d_cal_p_value']),
            'test_d_cal_last_bin': int(test_cal_metrics['d_cal_last_bin']),
            'test_d_cal_last_bin_deficit': int(test_cal_metrics['d_cal_last_bin_deficit']),
            'test_quantile_error': float(test_cal_metrics['mean_quantile_error']),
            'test_ece': float(test_cal_metrics['ece']),
            'n_samples_evaluated': int(test_cal_metrics['n_samples_evaluated'])
        }
    
    if args.save_path.endswith('.pt'):
        results_path = args.save_path.replace('.pt', '_results.json')
    else:
        results_path = args.save_path + '_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nTraining complete. Results saved to {args.save_path}")


def str_to_bool(v):
    """Convert string to boolean for argparse arguments."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PATH-HAZ on HSR / AVL.")
    
    parser.add_argument('data_dir', type=str, nargs='*',
                       help='Simulation output directories (omit with --preprocessed_dir)')
    parser.add_argument('--preprocessed_dir', type=str, default=None,
                       help='Directory of the preprocessed train/val/test splits')
    parser.add_argument('--delta_t', type=float, default=30,
                       help='Time window for order/snapshot selection (minutes)')
    parser.add_argument('--min_path_length', type=int, default=2,
                       help='Minimum path length to include')
    parser.add_argument('--max_instances_per_snapshot', type=int, default=10000,
                       help='Maximum instances per snapshot')
    parser.add_argument('--max_delivery_threshold', type=float, default=None,
                       help='Drop deliveries longer than this (minutes), e.g. 10080 for one week')

    parser.add_argument('--model', type=str, choices=['path_haz'], default='path_haz',
                       help='Model architecture')

    parser.add_argument('--node_feature_dim', type=int, default=None,
                       help='Override node feature dimension (for checkpoint compatibility)')
    parser.add_argument('--edge_feature_dim', type=int, default=None,
                       help='Override edge feature dimension (for checkpoint compatibility)')
    parser.add_argument('--node_embedding_dim', type=int, default=64,
                       help='Node embedding dimension')
    parser.add_argument('--edge_embedding_dim', type=int, default=32,
                       help='Edge embedding dimension')
    parser.add_argument('--gnn_hidden_dim', type=int, default=64,
                       help='GNN hidden dimension')
    parser.add_argument('--hidden_dim', type=int, default=128,
                       help='Hidden/transformer dimension')
    parser.add_argument('--num_gnn_layers', type=int, default=3,
                       help='Number of GNN layers')
    parser.add_argument('--num_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--mlp_hidden_dim', type=int, default=64,
                       help='MLP hidden dimension')
    parser.add_argument('--mlp_layers', type=int, default=2,
                       help='Number of MLP layers')
    parser.add_argument('--hazard_mlp_hidden_dims', type=int, nargs='+', default=[128, 64, 32],
                       help='Hidden layer sizes for hazard MLPs')
    parser.add_argument('--feature_mlp_hidden_dims', type=int, nargs='+', default=None,
                       help='Hidden layer sizes of the feature MLPs, e.g. 256 (default: none)')
    parser.add_argument('--include_t0_in_hazard', type=str_to_bool, default=True,
                       help='Include t_0 (order creation time) as day/week modular features in hazard MLP (default: True)')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')

    parser.add_argument('--state_dim', type=int, default=64,
                       help='State dimension for route composition (PathHaz only)')
    parser.add_argument('--num_time_bins', type=int, default=200,
                       help='Number of time bins of the survival head')
    parser.add_argument('--closed_world', type=str_to_bool, default=True,
                       help='Add complement to last bin so PMF rows sum to 1.0 (bounded support, default: True)')
    parser.add_argument('--hazard_init_calibrate', type=str_to_bool, default=True,
                       help='Calibrate hazard bias to dataset mean (default: True)')
    parser.add_argument('--use_monotonic_state', type=str_to_bool, default=True,
                       help='Enforce monotonic state updates (Δz ≥ 0) using Softplus')
    parser.add_argument('--hazard_mlp_mode', type=str,
                       choices=['new'],
                       default='new',
                       help='Hazard MLP input: (j, gap, t0, f)')

    parser.add_argument('--use_stage_position', type=str_to_bool, default=True,
                        help='Add the initial/intermediate/final tag to node stages; it depends on '
                             'the path length and breaks prefix equivariance (False: step embedding '
                             'of Algorithm 1 in the paper)')

    parser.add_argument('--point_estimate_mode', type=str, default='z',
                       choices=['z', 'none'],
                       help='Point head: z (MLP on the final route state) or none (PMF mean)')
    parser.add_argument('--point_detach', type=str_to_bool, default=False,
                       help='Detach the point head input from the survival stack')
    parser.add_argument('--point_loss_metric', type=str, choices=['huber', 'mse'],
                       default='mse',
                       help='Loss metric for point head: huber (robust) or mse (default: mse)')
    parser.add_argument('--point_huber_delta', type=float, default=90.0,
                       help='Huber loss delta in minutes for point head (default: 90.0)')
    parser.add_argument('--point_hidden_dims', type=int, nargs='+', default=[256, 128, 64],
                       help='Hidden layer sizes for the point head MLP')
    parser.add_argument('--point_output_mode', type=str,
                       choices=['sigmoid', 'linear', 'softplus'],
                       default='linear',
                       help='Point head output: sigmoid (bounded [0, max_time]), linear, '
                            'or softplus (positive)')

    parser.add_argument('--snapshot_mode', type=str,
                       choices=['cross_attention'],
                       default='cross_attention',
                       help='Cross-attention over the historical snapshots')

    parser.add_argument('--weather_attention_dim', type=int, default=16,
                       help='Projection dimension d_a of the attention keys/queries.')
    parser.add_argument('--use_snapshot_age', type=str_to_bool, default=False,
                       help='Append normalized snapshot age (t0 - t_s)/max_age to attention keys.')
    parser.add_argument('--use_bin_relative_age', type=str_to_bool, default=False,
                       help='Add a bin-to-snapshot relative age bias (1->16->1 MLP) to the '
                            'attention scores.')
    parser.add_argument('--use_candidate_tod_in_query', type=str_to_bool, default=False,
                       help='Append ((t0+jδ) mod 1440)/1440 to the cross_attention query, '
                            'matching the snap_tod scale in the keys.')
    parser.add_argument('--handle_censoring', type=str_to_bool, default=True,
                       help='Tail mass handling for censoring')

    parser.add_argument('--loss_terms', type=str, nargs='+', default=None,
                       help='Loss terms: markov_nll, marginal_nll, final_nll, ibs, point_head')

    parser.add_argument('--loss_weights', type=float, nargs='+', default=None,
                       help='Weights in the order of --loss_terms (default: 1.0 each)')

    # HSR / AVL data
    parser.add_argument('--dataset', type=str, default=None,
                       choices=[None, 'hsr'],
                       help='External dataset to load instead of LogisticsDeliveryDataset')
    parser.add_argument('--max_total_trips', type=int, default=None,
                       help='Cap on total trips loaded from the external dataset.')
    parser.add_argument('--hsr_data_dir', type=str, default=None,
                       help='Override HSRSplitConfig.data_dir (e.g. data/toronto_ttc '
                            'for the TTC AVL dataset in HSR raw format).')
    parser.add_argument('--max_stations', type=int, default=10,
                       help='Max stations per trip (HSRSplitConfig).')
    parser.add_argument('--min_stations', type=int, default=0,
                       help='Min stations per trip (HSRSplitConfig).')
    parser.add_argument('--min_travel_time_minutes', type=float, default=10.0)
    parser.add_argument('--max_travel_time_minutes', type=float, default=720.0)
    parser.add_argument('--enable_subroutes', type=str_to_bool, default=False)
    parser.add_argument('--build_temporal_snapshots', type=str_to_bool, default=False)
    parser.add_argument('--build_train_history', type=str_to_bool, default=False)
    parser.add_argument('--use_route_graph', type=str_to_bool, default=False)
    parser.add_argument('--subgraph_hops', type=int, default=2)
    parser.add_argument('--same_train_history_length', type=int, default=5)
    parser.add_argument('--temporal_lookback_days', type=int, default=7)
    parser.add_argument('--train_history_hour_bucket_size', type=int, default=4)
    parser.add_argument('--service_id_file', type=str, default=None,
                       help='CSV trip_id,service_id: train_number becomes the service id '
                            'before same-train history is built.')
    parser.add_argument('--train_history_scope', type=str, default='sample', choices=['sample', 'all'],
                       help="Build same-train history from the capped sample or from all filtered trips.")
    parser.add_argument('--snapshot_strict_past', type=str_to_bool, default=False,
                       help='Hourly snapshots only contain trips completed before the slot begins.')
    parser.add_argument('--calendar_features', type=str_to_bool, default=False,
                       help='Append day-of-week features to order_features.')
    parser.add_argument('--standardize_features', type=str_to_bool, default=False,
                       help='z-score node/edge/order features with training-split statistics.')
    parser.add_argument('--grad_clip_norm', type=float, default=None,
                       help='Whole-model gradient-norm clip applied before each optimizer.step(). 0 or unset disables it.')

    parser.add_argument('--gnn_mode', type=str,
                       choices=['standard'],
                       default='standard',
                       help='GNN architecture (GAT)')

    parser.add_argument('--multi_task_method', type=str, default='weighted_sum',
                       choices=['weighted_sum', 'pcgrad'],
                       help='Multi-task learning method for balancing losses')

    parser.add_argument('--use_fixed_initialization', type=str_to_bool, default=False,
                       help='Use the alternative PathHaz initialization')
    parser.add_argument('--use_gradient_clipping', type=str_to_bool, default=False,
                       help='Apply automatic gradient clipping hooks (PathHaz only)')

    parser.add_argument('--use_temporal_split', type=str_to_bool, default=False,
                       help='Use temporal splitting based on t_0 (order creation time)')
    parser.add_argument('--train_ratio', type=float, default=0.5,
                       help='Fraction of time range for training')
    parser.add_argument('--val_ratio', type=float, default=0.25,
                       help='Fraction of time range for validation')
    parser.add_argument('--guard_band_ratio', type=float, default=0.0,
                       help='Guard band ratio to avoid boundary effects')

    parser.add_argument('--use_temporal_history', type=str_to_bool, default=False,
                       help='Include temporal history (auto-enabled when history_length > 0)')
    parser.add_argument('--history_length', type=int, default=24,
                       help='Number of past snapshots encoded by the GNN (0: only t0); > 0 also sets '
                            '--use_temporal_history')

    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for training')
    parser.add_argument('--max_samples_per_split', type=int, default=None,
                       help='Subsample each split to at most this many samples (default: all)')
    parser.add_argument('--accumulate_grad_batches', type=int, default=1,
                       help='Number of batches to accumulate gradients')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience')

    parser.add_argument('--scheduler_type', type=str, default='plateau',
                       choices=['plateau', 'step', 'exponential', 'none'],
                       help='Learning rate scheduler: plateau (ReduceLROnPlateau), step (StepLR), '
                            'exponential (ExponentialLR), none')
    parser.add_argument('--scheduler_factor', type=float, default=0.5,
                       help='Factor by which to reduce learning rate (plateau, exponential)')
    parser.add_argument('--scheduler_patience', type=int, default=5,
                       help='Number of epochs with no improvement before reducing LR (plateau only)')
    parser.add_argument('--scheduler_step_size', type=int, default=30,
                       help='Period of learning rate decay (step scheduler only)')
    parser.add_argument('--min_lr', type=float, default=1e-7,
                       help='Minimum learning rate (plateau)')

    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                       help='Directory to save model checkpoints (default: checkpoints)')
    parser.add_argument('--save_path', type=str, default=None,
                       help='Best-model checkpoint path, with a timestamp appended (default: generated in --checkpoint_dir)')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    parser.add_argument('--use_wandb', type=str_to_bool, default=False,
                       help='Use Weights & Biases for logging (default: False)')
    parser.add_argument('--debug', type=str_to_bool, default=False,
                       help='Enable debug output for dataset and model')
    parser.add_argument('--wandb_project', type=str, default="logistics-gnn-designing-PathHaz",
                       help='WandB project name')
    parser.add_argument('--wandb_group', type=str, default=None,
                       help='WandB group name')
    parser.add_argument('--wandb_tags', type=str, default=None,
                       help='Comma-separated WandB tags')
    parser.add_argument('--save_order_ids', type=str_to_bool, default=False,
                       help='Write the order IDs of the subsampled splits to <save_path>_order_ids.json (default: False)')
    parser.add_argument('--save_all_epochs', type=str_to_bool, default=False,
                       help='Also save a checkpoint every epoch, in <save_path>_epochs/')

    parser.add_argument('--compute_calibration_every_n_epochs', type=int, default=0,
                       help='Compute validation CRPS / D-cal / ECE every N epochs (0 disables)')
    parser.add_argument('--calibration_max_samples', type=int, default=5000,
                       help='Max samples for the calibration metrics (default: 5000)')

    # Individual loss weights: a term is included when its weight is > 0
    parser.add_argument('--markov_nll_weight', type=float, default=None,
                       help='Weight for Markov NLL loss (if >0, loss is included)')
    parser.add_argument('--marginal_nll_weight', type=float, default=None,
                       help='Weight for Marginal NLL loss (if >0, loss is included)')
    parser.add_argument('--final_nll_weight', type=float, default=None,
                       help='Weight for Final NLL loss (if >0, loss is included)')
    parser.add_argument('--point_head_weight_loss', type=float, default=None,
                       help='Weight for the point head loss (if >0, loss is included)')
    parser.add_argument('--ibs_weight_loss', type=float, default=None,
                       help='Weight for IBS loss (if >0, loss is included)')

    # rewrite list values given as --flag="[1, 2]" (WandB style) as --flag 1 2
    import sys
    import ast
    preprocessed_args = []
    i = 0
    while i < len(sys.argv[1:]):
        arg = sys.argv[1:][i]
        if '=' in arg:
            flag, value = arg.split('=', 1)
            if value.startswith('[') and value.endswith(']'):
                try:
                    list_values = ast.literal_eval(value)
                    if isinstance(list_values, (list, tuple)):
                        preprocessed_args.append(flag)
                        preprocessed_args.extend([str(v) for v in list_values])
                    else:
                        preprocessed_args.append(arg)
                except:
                    preprocessed_args.append(arg)
            else:
                preprocessed_args.append(arg)
        else:
            preprocessed_args.append(arg)
        i += 1

    args = parser.parse_args(preprocessed_args)

    # individual --*_weight options take precedence over --loss_terms / --loss_weights

    individual_weights = {
        'markov_nll': args.markov_nll_weight,
        'marginal_nll': args.marginal_nll_weight,
        'final_nll': args.final_nll_weight,
        'point_head': args.point_head_weight_loss,
        'ibs': args.ibs_weight_loss,
    }

    any_individual_weights = any(w is not None for w in individual_weights.values())

    if any_individual_weights:
        loss_terms = []
        loss_weights = []

        for loss_name, weight in individual_weights.items():
            if weight is not None and weight > 0:
                loss_terms.append(loss_name)
                loss_weights.append(weight)

        args.loss_terms = loss_terms
        args.loss_weights = [str(w) for w in loss_weights]

        print("LOSS CONFIGURATION: Built from individual weights")
        print(f"  Loss terms: {loss_terms}")
        print(f"  Loss weights: {loss_weights}")

        if not loss_terms:
            raise ValueError(f"All loss weights are 0 ({individual_weights}); set at least one above 0")

    # (skipped when --dataset is set: external datasets are loaded by name)
    if not args.dataset and not args.data_dir and not args.preprocessed_dir:
        parser.error("Either data_dir, --preprocessed_dir, or --dataset must be provided")
    if args.preprocessed_dir and args.data_dir:
        print("Warning: data_dir is ignored when --preprocessed_dir is given")

    if args.multi_task_method == 'pcgrad' and not MULTI_TASK_METHODS_AVAILABLE:
        parser.error("--multi_task_method pcgrad needs the Nash-MTL library: run "
                     "'git clone https://github.com/AvivNavon/nash-mtl pathhaz/third_party/nash_mtl' "
                     "and 'pip install cvxpy'")

    if hasattr(args, 'loss_terms') and args.loss_terms:
        args.use_markov_loss = 'markov_nll' in args.loss_terms

        args.use_partial_targets = (
            'markov_nll' in args.loss_terms or
            'marginal_nll' in args.loss_terms
        )

        if args.use_markov_loss:
            print("Markov factorization enabled (from --loss_terms markov_nll)")
        if args.use_partial_targets:
            loss_terms_needing_partial = [t for t in ['markov_nll', 'marginal_nll'] if t in args.loss_terms]
            print(f"Partial target supervision enabled (required for {', '.join(loss_terms_needing_partial)})")
    else:
        args.use_markov_loss = False
        args.use_partial_targets = False

    if args.history_length > 0 and not args.use_temporal_history:
        print(f"Auto-enabling --use_temporal_history (required when history_length={args.history_length})")
        args.use_temporal_history = True

    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    if args.save_path is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        microseconds = datetime.now().microsecond
        pid = os.getpid()
        args.save_path = os.path.join(checkpoint_dir, f"delivery_{args.model}_{timestamp}_{microseconds:06d}_{pid}.pt")
    else:
        if os.path.dirname(args.save_path) == '':
            # No directory specified, add checkpoint_dir
            base, ext = args.save_path.rsplit('.', 1) if '.' in args.save_path else (args.save_path, '')
            filename = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}" if ext else f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            args.save_path = os.path.join(checkpoint_dir, filename)
        else:
            # Directory already specified, just add timestamp
            base, ext = args.save_path.rsplit('.', 1) if '.' in args.save_path else (args.save_path, '')
            args.save_path = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}" if ext else f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.loss_terms:
        raise ValueError("No loss terms given: set at least one loss weight above 0, e.g. --final_nll_weight 1.0")

    if not args.loss_weights:
        args.loss_weights = [1.0] * len(args.loss_terms)

    if len(args.loss_weights) != len(args.loss_terms):
        raise ValueError(
            f"Number of weights ({len(args.loss_weights)}) must match "
            f"number of loss terms ({len(args.loss_terms)}). "
            f"Got --loss_terms {args.loss_terms} and --loss_weights {args.loss_weights}"
        )

    loss_params = {
        'use_markov_nll': 'markov_nll' in args.loss_terms,
        'markov_nll_weight': 1.0,
        'markov_stages': 'all',

        'use_marginal_nll': 'marginal_nll' in args.loss_terms,
        'marginal_nll_weight': 1.0,

        # path-level NLL (L_path): total travel time only
        'use_final_nll': 'final_nll' in args.loss_terms,
        'final_nll_weight': 1.0,

        'use_ibs': 'ibs' in args.loss_terms,
        'ibs_weight': 0.1,
        'ibs_on': 'final',

        'use_point_head': 'point_head' in args.loss_terms,
        'point_head_weight': 0.1,
        'point_estimate_mode': args.point_estimate_mode,
        'point_loss_metric': args.point_loss_metric,
        'point_detach': args.point_detach,
        'point_huber_delta': args.point_huber_delta,

        'multi_task_method': args.multi_task_method if hasattr(args, 'multi_task_method') else 'weighted_sum',
    }

    for term, weight in zip(args.loss_terms, args.loss_weights):
        if term == 'markov_nll':
            loss_params['markov_nll_weight'] = weight
        elif term == 'marginal_nll':
            loss_params['marginal_nll_weight'] = weight
        elif term == 'final_nll':
            loss_params['final_nll_weight'] = weight
        elif term == 'ibs':
            loss_params['ibs_weight'] = weight
        elif term == 'point_head':
            loss_params['point_head_weight'] = weight
        else:
            print(f"Warning: Unknown loss term '{term}', ignoring")

    args.loss_params = loss_params

    print()
    print("LOSS CONFIGURATION")
    active_losses = []
    if loss_params['use_markov_nll']:
        active_losses.append(f"markov_nll (weight={loss_params['markov_nll_weight']})")
    if loss_params['use_marginal_nll']:
        active_losses.append(f"marginal_nll (weight={loss_params['marginal_nll_weight']})")
    if loss_params['use_final_nll']:
        active_losses.append(f"final_nll (weight={loss_params['final_nll_weight']})")
    if loss_params['use_ibs']:
        active_losses.append(f"ibs (weight={loss_params['ibs_weight']})")
    if loss_params['use_point_head']:
        mode = loss_params.get('point_estimate_mode', 'none')
        active_losses.append(f"point_head (mode={mode}, weight={loss_params['point_head_weight']}, metric={loss_params['point_loss_metric']})")

    if active_losses:
        print("Active losses:")
        for loss in active_losses:
            print(f"  - {loss}")
    else:
        print("Warning: no losses enabled")

    if loss_params['multi_task_method'] != 'weighted_sum':
        print(f"Multi-task method: {loss_params['multi_task_method']}")
        if len(active_losses) > 1:
            print(f"  {loss_params['multi_task_method']} sets the loss weights adaptively; --loss_weights is ignored")
        elif len(active_losses) == 1:
            raise ValueError(
                f"multi_task_method='{loss_params['multi_task_method']}' needs at least 2 active losses, "
                f"got {active_losses}; use weighted_sum"
            )
        else:
            raise ValueError(
                f"multi_task_method='{loss_params['multi_task_method']}' needs at least 2 active losses, got none"
            )
    print()

    main(args)