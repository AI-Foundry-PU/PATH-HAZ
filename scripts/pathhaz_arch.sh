# PATH-HAZ architecture flags shared by all benchmarks.
PATHHAZ_ARCH_FLAGS=(
  --model path_haz
  --snapshot_mode cross_attention
  --closed_world True
  --hazard_init_calibrate True
  --include_t0_in_hazard True
  --hazard_mlp_mode new
  --gnn_mode standard
  --point_estimate_mode z
  --point_output_mode linear
  --point_loss_metric mse
  --point_detach False
  --hazard_mlp_hidden_dims 128 64 32
  --point_hidden_dims 256 128 64
)
