#!/usr/bin/env python3
"""Evaluate HSR / AVL checkpoints."""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pathhaz.hsr import HSRSplitConfig          # noqa: E402
from pathhaz.model.external_datasets import create_external_dataloaders  # noqa: E402
from pathhaz.model.model import create_path_haz_model                # noqa: E402
from pathhaz.model import train_hsr as TH                         # noqa: E402
from pathhaz.metrics import compute_mixed_style_ece  # noqa: E402

_LOADER_CACHE = {}


def _ckpt_args(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sa = ckpt.get('args', {})
    if not isinstance(sa, dict):
        sa = vars(sa)
    # accept checkpoints saved under the earlier model name
    if sa.get('model') == 'hotte':
        sa['model'] = 'path_haz'
    return ckpt, sa


def _loader_key(sa):
    """Everything in HSRSplitConfig that changes which trips come back."""
    return (
        sa.get('hsr_data_dir') or 'data/chinese_hsr',
        sa.get('max_total_trips', 50000),
        sa.get('max_stations', 10),
        sa.get('min_stations', 0),
        sa.get('min_travel_time_minutes', 10.0),
        sa.get('max_travel_time_minutes', 720.0),
        sa.get('history_length', 6),
        sa.get('subgraph_hops', 2),
        sa.get('same_train_history_length', sa.get('v4_history_length', 5)),
        sa.get('seed', 42),           # selects the trip slice
        # AVL options (HSRSplitConfig defaults when absent from the checkpoint)
        sa.get('service_id_file'),
        sa.get('train_history_scope') or 'sample',
        bool(sa.get('snapshot_strict_past', False)),
        bool(sa.get('calendar_features', False)),
        bool(sa.get('standardize_features', False)),
    )


def get_loader(sa, split='test'):
    fs = sa.get('feature_subset')
    if fs not in (None, 'all'):
        raise RuntimeError(
            f"Unsupported feature_subset={fs!r}; only 'all' is supported.")
    key = _loader_key(sa) + (split,)
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]
    split_config = HSRSplitConfig(
        data_dir=key[0], max_total_trips=key[1], max_stations=key[2],
        min_stations=key[3], min_travel_time_minutes=key[4],
        max_travel_time_minutes=key[5],
        build_temporal_snapshots=True, build_train_history=True,
        use_route_graph=False, history_length=key[6],
        subgraph_hops=key[7], same_train_history_length=key[8],
        seed=key[9], service_id_file=key[10], train_history_scope=key[11],
        snapshot_strict_past=key[12], calendar_features=key[13],
        standardize_features=key[14])
    train_l, val_l, test_l, _, _, splits = create_external_dataloaders(
        'hsr', batch_size=16, num_workers=0,
        split_config=split_config, precompute=False)
    stats = splits['stats']
    loaders = {'train': train_l, 'val': val_l, 'test': test_l}
    for s in ('train', 'val', 'test'):
        _LOADER_CACHE[_loader_key(sa) + (s,)] = (
            loaders[s], float(stats['travel_time_mean']),
            float(stats['travel_time_std']))
    return _LOADER_CACHE[key]


def assert_project_arch(sa, ckpt_path=''):
    where = f' ({os.path.basename(ckpt_path)})' if ckpt_path else ''
    sm = sa.get('snapshot_mode')
    if sm != 'cross_attention':
        raise RuntimeError(
            f'Unsupported checkpoint{where}: snapshot_mode={sm!r}, expected cross_attention.')
    wfi = sa.get('weather_feature_indices')
    if wfi:
        raise RuntimeError(
            f'Unsupported checkpoint{where}: weather_feature_indices={wfi!r}; weather inputs are not supported.')

def build_model(ckpt, sa, sample, device):
    assert_project_arch(sa)
    time_grid = ckpt['model_state_dict']['output_head.time_grid']
    model = create_path_haz_model(
        sample, task='delivery',
        node_embedding_dim=sa.get('node_embedding_dim', 64),
        edge_embedding_dim=sa.get('edge_embedding_dim', 32),
        gnn_hidden_dim=sa.get('gnn_hidden_dim', 64),
        num_gnn_layers=sa.get('num_gnn_layers', 4),
        num_heads=sa.get('num_heads', 4),
        state_dim=sa.get('state_dim', 64),
        num_time_bins=sa.get('num_time_bins', 100),
        max_time=float(time_grid.max()),
        closed_world=sa.get('closed_world', True),
        use_monotonic_state=sa.get('use_monotonic_state', True),
        snapshot_mode=sa.get('snapshot_mode', 'cross_attention'),
        gnn_mode=sa.get('gnn_mode', 'standard'),
        hazard_mlp_hidden_dims=sa.get('hazard_mlp_hidden_dims'),
        feature_mlp_hidden_dims=sa.get('feature_mlp_hidden_dims'),
        include_t0_in_hazard=sa.get('include_t0_in_hazard', True),
        hazard_mlp_mode=sa.get('hazard_mlp_mode', 'new'),
        use_stage_position=sa.get('use_stage_position', True),
        point_hidden_dims=sa.get('point_hidden_dims') or [256, 128, 64],
        point_estimate_mode=sa.get('point_estimate_mode', 'z'),
        handle_censoring=sa.get('handle_censoring', True),
        use_snapshot_age=sa.get('use_snapshot_age', False),
        use_bin_relative_age=sa.get('use_bin_relative_age', True),
        use_candidate_tod_in_query=sa.get('use_candidate_tod_in_query', False),
        weather_attention_dim=sa.get('weather_attention_dim', 8),
    )
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    return model.to(device).eval()


def collect_pmfs(model, loader, device):
    pmfs, targets = [], []
    with torch.no_grad():
        for batch in loader:
            samples = batch if isinstance(batch, list) else [batch]
            samples = [TH._to_device_tree(s, device) if isinstance(s, dict)
                       else s.to(device) for s in samples]
            out = model(samples, return_pmf=True, return_stage_pmfs=True)
            pmf = out[0] if isinstance(out, tuple) else out
            if isinstance(pmf, list):
                pmf = torch.stack(pmf)
            if pmf.dim() == 1:
                pmf = pmf.unsqueeze(0)
            t = torch.stack([s['target'].reshape(()) for s in samples])
            pmfs.append(pmf.cpu().numpy())
            targets.append(t.cpu().numpy())
    return np.concatenate(pmfs, axis=0), np.concatenate(targets, axis=0)


def ece_uniform_bins(pmfs, targets_min, time_grid, bin_minutes):
    starts = np.arange(0.0, time_grid[-1] + bin_minutes, bin_minutes)
    edges = np.append(starts, starts[-1] + bin_minutes)
    reb = np.zeros((len(pmfs), len(starts)))
    for j, s0 in enumerate(starts):
        m = (time_grid >= s0) & (time_grid < s0 + bin_minutes)
        if m.any():
            reb[:, j] = pmfs[:, m].sum(axis=1)
    reb /= np.clip(reb.sum(axis=1, keepdims=True), 1e-12, None)
    return float(compute_mixed_style_ece(reb, targets_min, edges))


def eval_one(path, device, ece_bin_minutes, split='test', max_cal_samples=100000):
    ckpt, sa = _ckpt_args(path)
    loader, tmean, tstd = get_loader(sa, split)

    sample_batch = next(iter(loader))
    sample = sample_batch[0] if isinstance(sample_batch, list) else sample_batch
    model = build_model(ckpt, sa, sample, device)

    predictor = TH.DeliveryTimePredictor(model, device=str(device))
    predictor.target_mean = tmean
    predictor.target_std = tstd

    metrics, _, _ = TH.evaluate_with_predictions(predictor, loader)
    cal = TH.compute_calibration_metrics(
        predictor, loader, max_samples=max_cal_samples, device=str(device))

    pmfs, tt = collect_pmfs(model, loader, device)
    if float(np.nanmax(tt)) < 20:            # targets stored normalized: back to minutes
        tt = tt * tstd + tmean
    tg = model.output_head.time_grid.cpu().numpy()
    ece_bin = ece_uniform_bins(pmfs, tt, tg, ece_bin_minutes)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'checkpoint': path,
        'split': split,
        'seed': sa.get('seed'),
        'snapshot_mode': sa.get('snapshot_mode'),
        'data_dir': sa.get('hsr_data_dir'),
        'rmse': float(metrics['rmse']),
        'mae': float(metrics['mae']),
        'crps': float(cal.get('crps', float('nan'))),
        'ece': float(cal.get('ece', float('nan'))),
        f'ece_bin{int(ece_bin_minutes)}': ece_bin,
        'ece_bin': ece_bin,
        'ece_bin_minutes': ece_bin_minutes,
        'n': int(len(tt)),
        'trainable_params': int(n_params),
        'best_val_rmse': ckpt.get('best_val_rmse', sa.get('_best_val')),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ece_bin_minutes', type=float, required=True,
                    help='5 for the AVL bus benchmark, 30 for HSR')
    ap.add_argument('--splits', nargs='+', default=['val', 'test'])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    # keep the caller's order (deduplicated)
    paths, seen = [], set()
    for pat in args.checkpoints:
        for p in sorted(glob.glob(pat)):
            if p.endswith('.pt') and p not in seen:
                seen.add(p)
                paths.append(p)
    # group checkpoints by loader key (shared dataset build), keeping the caller's order
    rank, keys, orig = {}, {}, {}
    for i, p in enumerate(paths):
        k = str(_loader_key(_ckpt_args(p)[1]))
        keys[p] = k
        orig[p] = i
        rank.setdefault(k, i)
    paths.sort(key=lambda p: (rank[keys[p]], orig[p]))
    print(f'{len(paths)} checkpoints x {len(args.splits)} splits')

    results = []
    for p in paths:
        for split in args.splits:
            try:
                r = eval_one(p, device, args.ece_bin_minutes, split)
                results.append(r)
                print(f"{os.path.basename(p)[:52]:52} {split:5} "
                      f"RMSE={r['rmse']:8.3f} MAE={r['mae']:8.3f} "
                      f"CRPS={r['crps']:8.3f} ECE={r['ece']:.4f} "
                      f"ECEbin={r['ece_bin']:.4f} n={r['n']}", flush=True)
            except Exception as e:                       # noqa: BLE001
                print(f'FAILED {p} [{split}]: {type(e).__name__}: {e}',
                      flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    # merge into an existing eval.json: rows are keyed by (checkpoint, split)
    def _key(r):
        return (os.path.basename(str(r.get('checkpoint', ''))), r.get('split'))

    merged, before = {}, 0
    if os.path.exists(args.out):
        try:
            prior = json.load(open(args.out))
            if isinstance(prior, list):
                before = len(prior)
                for r in prior:
                    merged[_key(r)] = r
        except (json.JSONDecodeError, OSError) as exc:
            # keep an unparsable file aside instead of overwriting it
            bad = args.out + '.corrupt'
            os.replace(args.out, bad)
            print(f'Warning: could not parse {args.out} ({exc}); '
                  f'moved to {bad}, writing a new file')

    replaced = sum(1 for r in results if _key(r) in merged)
    for r in results:
        merged[_key(r)] = r
    out_rows = list(merged.values())

    json.dump(out_rows, open(args.out, 'w'), indent=1)
    print(f'saved {args.out}: {len(out_rows)} rows '
          f'({before} before, {len(results)} scored now, {replaced} replaced, '
          f'{len(out_rows) - before} net new)')


if __name__ == '__main__':
    main()
