#!/usr/bin/env bash
# Logistics pipeline (pathhaz.model.train).  Called by scripts/train.sh.
set -euo pipefail
source scripts/pathhaz_arch.sh
: "${PREPROCESSED_DIR:?}" ; : "${RUN_GROUP:?}" ; : "${TAG:?}" ; : "${SEED:?}"
LR=${LR:-0.0003044780676172239}
WD=${WD:-4.960365868470741e-05}
DROPOUT=${DROPOUT:-0.126}
WAD=${WAD:-16}
BRA=${BRA:-False}
CTOD=${CTOD:-True}
SAGE=${SAGE:-False}
STAGEPOS=${STAGEPOS:-False}
CALEVERY=${CALEVERY:-2}
CALSAMPLES=${CALSAMPLES:-10000}
IBS=${IBS:-0.5}
MNW=${MNW:-1}
MGW=${MGW:-1}
FNW=${FNW:-1}
PW=${PW:-100}
MTM=${MTM:-weighted_sum}
STATE=${STATE:-64}
GH=${GH:-128}
NGL=${NGL:-3}
HAZ=${HAZ:-"128 64"}
POINTH=${POINTH:-"256 128 64"}
NTB=${NTB:-200}
BATCH=${BATCH:-12}
EPOCHS=${EPOCHS:-80}
PATIENCE=${PATIENCE:-25}
CLIP=${CLIP:-5.0}
HIST=${HIST:-24}
MAXSAMP=${MAXSAMP:-50000}
OUT="${OUT:-runs/${RUN_GROUP}}"
mkdir -p "$OUT"
NAME="${TAG}_seed${SEED}"
echo "=== PATH-HAZ ${RUN_GROUP} ${NAME} on ${PREPROCESSED_DIR} ==="
echo "lr=$LR wd=$WD drop=$DROPOUT wad=$WAD bra=$BRA ctod=$CTOD sage=$SAGE"
echo "ibs=$IBS mnw=$MNW mgw=$MGW fnw=$FNW pw=$PW mtm=$MTM state=$STATE gh=$GH ngl=$NGL ntb=$NTB stagepos=$STAGEPOS"
${PYTHON:-python} -m pathhaz.model.train \
  --preprocessed_dir "${PREPROCESSED_DIR}" \
  "${PATHHAZ_ARCH_FLAGS[@]}" \
  --hazard_mlp_hidden_dims ${HAZ} \
  --point_hidden_dims ${POINTH} \
  --use_monotonic_state True \
  --handle_censoring True \
  --use_temporal_split True --use_temporal_history True \
  --history_length ${HIST} \
  --max_delivery_threshold 10080 \
  --max_samples_per_split ${MAXSAMP} \
  --node_embedding_dim 64 --edge_embedding_dim 32 --hidden_dim 128 \
  --num_gnn_layers ${NGL} --num_heads 4 \
  --mlp_hidden_dim 64 --mlp_layers 2 \
  --num_time_bins ${NTB} \
  --state_dim ${STATE} --gnn_hidden_dim ${GH} \
  --weather_attention_dim ${WAD} \
  --use_bin_relative_age ${BRA} \
  --use_candidate_tod_in_query ${CTOD} \
  --use_snapshot_age ${SAGE} \
  --use_stage_position ${STAGEPOS} \
  --ibs_weight_loss ${IBS} \
  --markov_nll_weight ${MNW} --marginal_nll_weight ${MGW} --final_nll_weight ${FNW} \
  --point_head_weight_loss ${PW} \
  --multi_task_method ${MTM} \
  --batch_size ${BATCH} --epochs ${EPOCHS} --patience ${PATIENCE} \
  --scheduler_type plateau --scheduler_factor 0.5 --scheduler_patience 4 --min_lr 1e-7 \
  --lr ${LR} --weight_decay ${WD} --dropout ${DROPOUT} \
  --grad_clip_max_norm ${CLIP} --use_gradient_clipping False \
  --compute_calibration_every_n_epochs ${CALEVERY} --calibration_max_samples ${CALSAMPLES} \
  --use_wandb False \
  --seed ${SEED} \
  ${SLICE_SEED:+--slice_seed ${SLICE_SEED}} \
  --checkpoint_dir "${OUT}" \
  --save_path "${OUT}/${NAME}.pt"
