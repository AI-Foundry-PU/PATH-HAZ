#!/usr/bin/env bash
# HSR / AVL pipeline (pathhaz.model.train_hsr).  Called by scripts/train.sh.
set -euo pipefail
source scripts/pathhaz_arch.sh
: "${DATA_DIR:?}" ; : "${RUN_GROUP:?}" ; : "${TAG:?}" ; : "${SEED:?}" ; : "${MAX_TT:?}"
LR=${LR:-0.001}
WD=${WD:-0.00015933857709986095}
DROPOUT=${DROPOUT:-0.1}
HIST=${HIST:-6}
GNN=${GNN:-4}
BATCH=${BATCH:-16}
STATE=${STATE:-64}
GH=${GH:-64}
PW=${PW:-25.0}
IBS=${IBS:-0.5}
NTB=${NTB:-100}
MNW=${MNW:-0.0}
MGW=${MGW:-0.0}
FNW=${FNW:-0.0}
AGE=${AGE:-False}
BRA=${BRA:-False}
CTOD=${CTOD:-True}
STAGEPOS=${STAGEPOS:-False}
WAD=${WAD:-8}
SCHED=${SCHED:-plateau}
SCHED_PAT=${SCHED_PAT:-4}
MTM=${MTM:-weighted_sum}
CALEVERY=${CALEVERY:-2}
CALSAMPLES=${CALSAMPLES:-10000}
EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-25}
MAXTRIPS=${MAXTRIPS:-50000}
SVC=${SVC:-}
THSCOPE=${THSCOPE:-sample}
STRICT=${STRICT:-False}
CAL=${CAL:-False}
ZNORM=${ZNORM:-False}
OUT="${OUT:-runs/${RUN_GROUP}}"
mkdir -p "$OUT"
NAME="${TAG}_seed${SEED}"
echo "=== PATH-HAZ ${RUN_GROUP} ${NAME} on ${DATA_DIR} ==="
echo "lr=$LR wd=$WD drop=$DROPOUT hist=$HIST gnn=$GNN bs=$BATCH state=$STATE gh=$GH wad=$WAD"
echo "pw=$PW ibs=$IBS ntb=$NTB mnw=$MNW mgw=$MGW fnw=$FNW age=$AGE bra=$BRA ctod=$CTOD stagepos=$STAGEPOS mtm=$MTM maxtrips=$MAXTRIPS"
echo "svc=${SVC:-none} thscope=$THSCOPE strict=$STRICT cal=$CAL znorm=$ZNORM"
${PYTHON:-python} -m pathhaz.model.train_hsr \
  --dataset hsr \
  --hsr_data_dir "${DATA_DIR}" \
  "${PATHHAZ_ARCH_FLAGS[@]}" \
  --max_total_trips ${MAXTRIPS} \
  --subgraph_hops 2 --same_train_history_length 5 \
  --build_temporal_snapshots True --build_train_history True \
  --use_route_graph False \
  --max_stations 10 --min_stations 0 \
  --min_travel_time_minutes 10.0 --max_travel_time_minutes ${MAX_TT} \
  --enable_subroutes False \
  ${SVC:+--service_id_file ${SVC}} --train_history_scope ${THSCOPE} \
  --snapshot_strict_past ${STRICT} --calendar_features ${CAL} --standardize_features ${ZNORM} \
  --use_temporal_history True \
  --markov_nll_weight ${MNW} --marginal_nll_weight ${MGW} --final_nll_weight ${FNW} \
  --epochs ${EPOCHS} --patience ${PATIENCE} \
  --scheduler_type ${SCHED} --scheduler_patience ${SCHED_PAT} \
  --batch_size ${BATCH} \
  --use_candidate_tod_in_query ${CTOD} \
  --use_snapshot_age ${AGE} \
  --use_stage_position ${STAGEPOS} \
  --use_bin_relative_age ${BRA} \
  --weather_attention_dim ${WAD} \
  --lr ${LR} --weight_decay ${WD} --dropout ${DROPOUT} \
  --grad_clip_norm 10.0 \
  --state_dim ${STATE} --gnn_hidden_dim ${GH} --num_gnn_layers ${GNN} \
  --num_time_bins ${NTB} \
  --history_length ${HIST} \
  --ibs_weight_loss ${IBS} --point_head_weight_loss ${PW} \
  --multi_task_method ${MTM} \
  --compute_calibration_every_n_epochs ${CALEVERY} \
  --calibration_max_samples ${CALSAMPLES} \
  --use_wandb False \
  --seed ${SEED} \
  --checkpoint_dir "${OUT}" \
  --save_path "${OUT}/${NAME}.pt"
