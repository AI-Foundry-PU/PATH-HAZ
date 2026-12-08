"""Training losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, Any, List
import numpy as np


class LossComputer:
    """
    Weighted sum of the configured losses. Each loss X is switched on by loss_params['use_X']
    and weighted by loss_params['X_weight']: markov_nll, marginal_nll, final_nll, ibs, point_head.
    Unknown keys in loss_params are ignored.
    """

    def __init__(self, loss_params: Dict[str, Any], device: str = 'cuda',
                 target_mean: float = 0.0, target_std: float = 1.0):
        """target_mean / target_std normalize the targets of the point-head loss."""
        self.params = loss_params
        self.device = device
        self.target_mean = target_mean
        self.target_std = target_std

    def _ensure_scalar_tensor(self, loss_value):
        """Scalar float32 tensor on self.device (tensors with dimensions are averaged; gradients kept)."""
        if not isinstance(loss_value, torch.Tensor):
            return torch.tensor(float(loss_value), device=self.device, dtype=torch.float32)

        if loss_value.dim() > 0:
            return loss_value.mean()

        if loss_value.device != self.device or loss_value.dtype != torch.float32:
            return loss_value.to(device=self.device, dtype=torch.float32)

        return loss_value

    def compute_losses(
        self,
        outputs: Dict[str, Any],
        targets: torch.Tensor,
        stage_times: Optional[Dict[int, torch.Tensor]] = None,
        bin_edges: Optional[torch.Tensor] = None,
        survival_head: Optional[Any] = None,
        use_markov_loss: bool = False,
        partial_targets: Optional[Any] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict with 'final_pmf' [B, T], 'stage_pmfs', 'stage_marginal_pmfs', 'q_matrices'
                     (list of [B, T, T]) and 'zpoint_pred' [B] when the point head is used
            targets: [B] delivery times in minutes
            stage_times: optional {stage_idx: [B] bin indices} for the marginal NLL
            bin_edges: [T+1] bin edges
            survival_head: the model's ConditionalAttentionHead (computes the Markov NLL)
            partial_targets: per-sample observed intermediate times

        Returns:
            dict of the individual losses and 'total' (their weighted sum).
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=self.device)

        if self.params.get('use_markov_nll', False):
            if survival_head is not None:
                payload = {
                    'final_pmf': outputs.get('final_pmf'),
                    'stage_pmfs': outputs.get('stage_pmfs', []),
                    'q_matrices': outputs.get('q_matrices', [])
                }

                nll_result = survival_head.compute_nll(
                    payload,
                    targets,
                    partial_targets=partial_targets,
                    reduction='mean',
                    use_markov_loss=use_markov_loss
                )

                if isinstance(nll_result, dict):
                    markov_loss = nll_result['total']
                else:
                    markov_loss = nll_result

                markov_loss = self._ensure_scalar_tensor(markov_loss)
                losses['markov_nll'] = markov_loss
                weight = float(self.params.get('markov_nll_weight', 1.0))
                total_loss = total_loss + weight * markov_loss
            else:
                raise ValueError(
                    "use_markov_nll requires survival_head=predictor.model.output_head in compute_losses()."
                )

        if self.params.get('use_marginal_nll', False):
            if stage_times is None and survival_head is not None and partial_targets is not None:
                stage_times = self._build_stage_times_from_partial_targets(
                    partial_targets, targets, survival_head, bin_edges
                )

            if stage_times is not None:
                marginal_loss = self._compute_marginal_nll(
                    outputs.get('stage_marginal_pmfs', []),
                    stage_times,
                    bin_edges
                )
                marginal_loss = self._ensure_scalar_tensor(marginal_loss)
                losses['marginal_nll'] = marginal_loss
                weight = float(self.params.get('marginal_nll_weight', 1.0))
                total_loss = total_loss + weight * marginal_loss
            else:
                print("Warning: marginal_nll skipped (requires partial_targets and survival_head)")
                losses['marginal_nll'] = torch.tensor(0.0, device=self.device)

        if self.params.get('use_final_nll', False):
            final_nll_loss = self._compute_final_nll(
                outputs['final_pmf'],
                targets,
                bin_edges
            )
            final_nll_loss = self._ensure_scalar_tensor(final_nll_loss)
            losses['final_nll'] = final_nll_loss
            weight = float(self.params.get('final_nll_weight', 1.0))
            total_loss = total_loss + weight * final_nll_loss

        if self.params.get('use_ibs', False):
            ibs_loss = self._compute_ibs(
                outputs,
                targets,
                bin_edges,
                mode=self.params.get('ibs_on', 'final')
            )
            ibs_loss = self._ensure_scalar_tensor(ibs_loss)
            losses['ibs'] = ibs_loss
            weight = float(self.params.get('ibs_weight', 0.1))
            total_loss = total_loss + weight * ibs_loss

        if self.params.get('use_point_head', False):
            point_mode = self.params.get('point_estimate_mode', 'none')

            if point_mode == 'z' and 'zpoint_pred' in outputs:
                point_pred = outputs['zpoint_pred']
            else:
                losses['point_head'] = torch.tensor(0.0, device=self.device)
                point_pred = None

            if point_pred is not None:
                point_loss = self._compute_point_head_loss(
                    point_pred,
                    targets
                )
                point_loss = self._ensure_scalar_tensor(point_loss)
                losses['point_head'] = point_loss
                weight = float(self.params.get('point_head_weight', 0.1))
                total_loss = total_loss + weight * point_loss

        losses['total'] = total_loss

        return losses

    def _compute_final_nll(
        self,
        final_pmf: torch.Tensor,
        targets: torch.Tensor,
        bin_edges: torch.Tensor
    ) -> torch.Tensor:
        """NLL of the final delivery time only: final_pmf [B, T], targets [B] minutes, bin_edges [T+1]."""
        target_bins = torch.searchsorted(bin_edges[:-1], targets, right=False)
        target_bins = torch.clamp(target_bins, 0, final_pmf.size(1) - 1)

        batch_indices = torch.arange(final_pmf.size(0), device=final_pmf.device)
        probs = final_pmf[batch_indices, target_bins]

        probs = torch.clamp(probs, min=1e-10)  # avoid log(0)

        return -torch.log(probs).mean()

    def _compute_ibs(
        self,
        outputs: Dict[str, Any],
        targets: torch.Tensor,
        bin_edges: torch.Tensor,
        mode: str = "final"
    ) -> torch.Tensor:
        """Integrated Brier score of the final PMF (mode 'final'; 'all_stages' is not implemented)."""
        if mode == "final":
            return self._compute_ibs_single(outputs['final_pmf'], targets, bin_edges)
        elif mode == "all_stages":
            raise NotImplementedError("IBS mode 'all_stages' is not implemented")
        else:
            raise ValueError(f"Unknown IBS mode: {mode}")

    def _compute_ibs_single(
        self,
        pmf: torch.Tensor,
        targets: torch.Tensor,
        bin_edges: torch.Tensor
    ) -> torch.Tensor:
        """
        IBS = (1/T_max) Σ_m (S(m) - Y(m))^2 w_m with S(m) = Σ_{k≥m} pmf[k], Y(m) = 1{T > edge_m}.

        pmf [B, T], targets [B], bin_edges [T+1]; the last width is repeated for the final edge.
        """
        B, M = pmf.shape

        survival = torch.zeros(B, M + 1, device=pmf.device)  # [B, M+1], S at the last edge = 0
        for m in range(M):
            survival[:, m] = pmf[:, m:].sum(dim=1)

        Y = (targets.unsqueeze(1) > bin_edges.unsqueeze(0)).float()  # [B, M+1]

        brier_per_bin = (survival - Y) ** 2

        bin_widths = bin_edges[1:] - bin_edges[:-1]
        bin_widths = torch.cat([bin_widths, bin_widths[-1:]])  # [M+1]

        T_max = bin_edges[-1]
        ibs = (brier_per_bin * bin_widths.unsqueeze(0)).sum(dim=1) / T_max

        return ibs.mean()

    def _compute_point_head_loss(
        self,
        point_pred: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """MSE or Huber loss of the normalized point prediction [B] against the normalized targets."""
        targets_norm = (targets - self.target_mean) / self.target_std

        metric = self.params.get('point_loss_metric', 'mse')
        if metric == "mse":
            return F.mse_loss(point_pred, targets_norm)
        elif metric == "huber":
            # delta is given in minutes
            delta_norm = self.params.get('point_huber_delta', 90.0) / self.target_std
            return F.huber_loss(
                point_pred,
                targets_norm,
                delta=delta_norm
            )
        else:
            raise ValueError(f"Unknown point head metric: {metric}")

    def _build_stage_times_from_partial_targets(
        self,
        partial_targets: List[Dict],
        targets: torch.Tensor,
        survival_head: Any,
        bin_edges: torch.Tensor
    ) -> Dict[int, torch.Tensor]:
        """
        {stage_idx: [B] bin indices} for the marginal NLL, built from partial_targets.

        Only stages observed in every sample of the batch are included.
        """
        stage_times_continuous = survival_head._extract_observed_stage_times(
            partial_targets=partial_targets,
            final_delivery_time=targets,
            is_batched=True
        )  # [B, max_stages], -1 = missing

        B, max_stages = stage_times_continuous.shape

        stage_times_dict = {}

        for stage_idx in range(max_stages):
            times = stage_times_continuous[:, stage_idx]

            valid_mask = times >= 0

            if valid_mask.all():
                bin_indices = survival_head._time_to_bin(times)
                stage_times_dict[stage_idx] = bin_indices

        return stage_times_dict

    def _compute_marginal_nll(
        self,
        stage_pmfs: list,
        stage_times: Dict[int, torch.Tensor],
        bin_edges: torch.Tensor
    ) -> torch.Tensor:
        """
        Mean over stages of -log p^{(i)}_{m_i} under the stage marginals, i.e. treating the stage
        times as independent (a mis-specified baseline for the Markov NLL).

        stage_pmfs: list of [B, T] marginals; stage_times: {stage_idx: [B] bin indices}.
        """
        import os
        import sys
        debug_marginal = os.environ.get('DEBUG_MARGINAL_NLL', '0') == '1'

        if debug_marginal:
            print(f"[MARGINAL_NLL] {len(stage_pmfs)} stage PMFs, {len(stage_times)} stage times")
            sys.stdout.flush()

        total_nll = 0.0
        count = 0
        stage_nlls = []

        # stage_pmfs[i] is the distribution after i+1 steps, i.e. of stage s_{i+1}; stage_times[0] is s_0 = 0
        for stage_idx, pmf in enumerate(stage_pmfs):
            target_stage_idx = stage_idx + 1

            if target_stage_idx not in stage_times:
                continue

            batch_size = pmf.size(0)
            batch_indices = torch.arange(batch_size, device=pmf.device)
            target_bins = stage_times[target_stage_idx]
            probs = pmf[batch_indices, target_bins]

            if debug_marginal:
                pmf_entropy = -(pmf * torch.log(pmf + 1e-10)).sum(dim=1).mean()
                pmf_max = pmf.max(dim=1)[0].mean()
                pmf_argmax = pmf.argmax(dim=1)
                print(f"  [MARGINAL_NLL] PMF {stage_idx} -> s_{target_stage_idx}: shape {pmf.shape}, "
                      f"entropy {pmf_entropy.item():.4f}, mean max {pmf_max.item():.4f}")
                print(f"    argmax[:5] {pmf_argmax[:5].tolist()}, target bins[:5] {target_bins[:5].tolist()}")
                print(f"    P(target) min {probs.min().item():.6f}, mean {probs.mean().item():.6f}, max {probs.max().item():.6f}")
                sys.stdout.flush()

            probs = torch.clamp(probs, min=1e-10)  # avoid log(0)

            nll = -torch.log(probs).mean()
            stage_nlls.append((target_stage_idx, nll.item()))
            total_nll += nll
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=self.device)

        avg_nll = total_nll / count

        if debug_marginal:
            print(f"  [MARGINAL_NLL] {count} stages, mean NLL {avg_nll.item():.4f}, per stage {stage_nlls}")
            sys.stdout.flush()

        return avg_nll
