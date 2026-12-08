#!/usr/bin/env python3
"""Evaluate a Logistics checkpoint."""
import argparse, os, sys, json, torch, traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


def assert_project_arch(ns: argparse.Namespace, ckpt_path: str = '') -> None:
    where = f' ({os.path.basename(ckpt_path)})' if ckpt_path else ''
    sm = getattr(ns, 'snapshot_mode', None)
    if sm != 'cross_attention':
        raise RuntimeError(
            f'Unsupported checkpoint{where}: snapshot_mode={sm!r}, expected cross_attention.')
    wfi = getattr(ns, 'weather_feature_indices', None)
    if wfi:
        raise RuntimeError(
            f'Unsupported checkpoint{where}: weather_feature_indices={wfi!r}; weather inputs are not supported.')

def load_checkpoint_args(ckpt_path: str) -> argparse.Namespace:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    saved_args = ckpt.get('args')
    if saved_args is None:
        raise RuntimeError(f"Checkpoint {ckpt_path} has no 'args' key")
    if isinstance(saved_args, argparse.Namespace):
        ns = saved_args
    elif isinstance(saved_args, dict):
        ns = argparse.Namespace(**saved_args)
    else:
        raise RuntimeError(f"Unknown args type: {type(saved_args)}")
    # accept checkpoints saved under the earlier model name
    if getattr(ns, 'model', None) == 'hotte':
        ns.model = 'path_haz'
    assert_project_arch(ns, ckpt_path)
    return ns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--preprocessed_dir', default=None,
                        help='Data directory to use instead of the one stored in the checkpoint.')
    parser.add_argument('--ece_bin_minutes', type=float, default=None,
                        help='ECE_bin bin width in minutes (720 for Logistics); '
                             'if omitted, ECE_bin is not computed.')
    # 0: CRPS / ECE on the whole test split, the same transits as RMSE / MAE / ECE_bin
    parser.add_argument('--calibration_max_samples', type=int, default=0,
                        help='0 = whole split (default); >0 caps the number of samples.')
    cli = parser.parse_args()

    args = load_checkpoint_args(cli.checkpoint)

    # Evaluation only: zero epochs, resume from this checkpoint; save_path points
    # here too so train.main's final "load best" reloads the same file.
    args.resume_from_checkpoint = cli.checkpoint
    args.save_path = cli.checkpoint
    args.epochs = 0
    args.use_wandb = False
    if cli.preprocessed_dir:
        args.preprocessed_dir = cli.preprocessed_dir
    args.calibration_max_samples = (cli.calibration_max_samples
                                    if cli.calibration_max_samples > 0
                                    else 10 ** 9)
    print(f'[eval] calibration_max_samples={args.calibration_max_samples}', flush=True)
    args.checkpoint_dir = os.path.dirname(os.path.abspath(cli.checkpoint))

    # train.main returns nothing; the metrics are captured by wrapping its
    # evaluation functions.
    from pathhaz.model import train as train_module

    captured = {}
    captured_objs = {}
    orig_eval = train_module.evaluate_with_predictions
    def capturing_eval(predictor, loader, *a, **kw):
        m, p, t = orig_eval(predictor, loader, *a, **kw)
        captured['test_rmse'] = float(m['rmse'])
        captured['test_mae'] = float(m['mae'])
        if 'mape' in m:
            captured['test_mape'] = float(m['mape'])
        return m, p, t
    train_module.evaluate_with_predictions = capturing_eval

    orig_cal = train_module.compute_calibration_metrics
    def capturing_cal(predictor, loader, *a, **kw):
        # train.main calls this for val, then test: the last predictor and
        # loader kept are the test ones, as for the captured CRPS / ECE.
        captured_objs['predictor'] = predictor
        captured_objs['loader'] = loader
        c = orig_cal(predictor, loader, *a, **kw)
        if c:
            if 'crps' in c:
                captured['test_crps'] = float(c['crps'])
            if 'ece' in c:
                captured['test_ece'] = float(c['ece'])  # CDF-based
            if c.get('ece_mixed') is not None:
                captured['test_ece_mixed'] = float(c['ece_mixed'])
        return c
    train_module.compute_calibration_metrics = capturing_cal

    try:
        train_module.main(args)
    except SystemExit:
        pass  # train.main may sys.exit at the end
    except Exception as e:
        traceback.print_exc()
        captured['error'] = str(e)

    # ECE_bin as for HSR / AVL: rebin the composed PMF onto uniform bins of
    # ece_bin_minutes and score it with compute_mixed_style_ece.
    if cli.ece_bin_minutes and 'predictor' in captured_objs:
        try:
            import numpy as _np
            from pathhaz.model import eval_checkpoint_hsr_style as _ehs

            _pred = captured_objs['predictor']
            _model = _pred.model
            _pmfs, _tt = _ehs.collect_pmfs(_model, captured_objs['loader'],
                                           torch.device(_pred.device))
            # targets may be stored normalised (same check as eval_checkpoint_hsr_style)
            if float(_np.nanmax(_tt)) < 20:
                _tt = _tt * float(getattr(_pred, 'target_std', 1.0)) \
                      + float(getattr(_pred, 'target_mean', 0.0))
            _tg = _model.output_head.time_grid.detach().cpu().numpy()
            captured['test_ece_bin'] = _ehs.ece_uniform_bins(
                _pmfs, _tt, _tg, cli.ece_bin_minutes)
            captured['ece_bin_minutes'] = cli.ece_bin_minutes
            captured['ece_bin_n'] = int(len(_tt))
        except Exception as _e:
            traceback.print_exc()
            captured['ece_bin_error'] = str(_e)

    os.makedirs(os.path.dirname(cli.output), exist_ok=True)
    with open(cli.output, 'w') as f:
        json.dump(captured, f, indent=2)
    print("\nEval results:")
    print(json.dumps(captured, indent=2))
    print(f"Saved to {cli.output}")


if __name__ == '__main__':
    main()
