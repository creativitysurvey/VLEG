#!/usr/bin/env bash
# Turnkey dual-A800 experiment runner for VLEG-CR v2 CMC revision & resubmission.
#
# Usage:
#   bash scripts/run_all_a800_v2.sh [STAGE]
#
# Stages:
#   unsw_models      10-seed UNSW-NB15 (28-feat) on Llama-3.3-70B & Qwen2.5-72B + cross-family verifier
#   unsw_19          10-seed legacy 19-feature UNSW-NB15 comparison on Llama-3.3-70B
#   unsw_multiclass  5-seed 6-class UNSW-NB15 attack categorization
#   unsw_prior       10-seed realistic SOC prior shift (5% and 10% attack prior)
#   unsw_scaling     5-seed support-bank scalability N in {16, 32, 64, 128, 256}
#   unsw_kcr         5-seed real-traffic K_cr sensitivity in {1, 2, 3, 5}
#   cicids           10-seed CICIDS2017 binary + 5-seed multi-class (requires CICIDS CSVs)
#   all              Run all UNSW stages sequentially (and CICIDS if CSVs exist)
#
# All stages save resumable per-seed checkpoints (`seed_<S>_v2.json`), so interrupting
# and re-running automatically skips completed Ollama seeds without losing progress.

set -euo pipefail

STAGE="${1:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL_A="${VLEG_MODEL_A:-llama3.3:70b}"
MODEL_B="${VLEG_MODEL_B:-qwen2.5:72b}"
UNSW_TRAIN="${VLEG_UNSW_TRAIN:-data/private/UNSW_NB15_training-set.csv}"
UNSW_TEST="${VLEG_UNSW_TEST:-data/private/UNSW_NB15_testing-set.csv}"
CICIDS_TRAIN="${VLEG_CICIDS_TRAIN:-data/private/CICIDS2017_train.csv}"
CICIDS_TEST="${VLEG_CICIDS_TEST:-data/private/CICIDS2017_test.csv}"

SEEDS_10="20261020,20261021,20261022,20261023,20261024,20261025,20261026,20261027,20261028,20261029"
SEEDS_5="20261020,20261021,20261022,20261023,20261024"

OUT_BASE="${VLEG_OUT_BASE:-results/vleg_cr_v2_a800}"
mkdir -p "$OUT_BASE"

preflight() {
  echo "=== [Preflight] Checking UNSW-NB15 CSVs and Ollama models ==="
  if [[ ! -f "$UNSW_TRAIN" || ! -f "$UNSW_TEST" ]]; then
    echo "UNSW-NB15 CSVs missing; acquiring checksum-verified mirror..."
    python3 -m traffic.acquire_unsw --output data/private
  fi
  if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: ollama CLI not found on PATH." >&2
    exit 1
  fi
  ollama list | grep -E "${MODEL_A%%:*}|${MODEL_B%%:*}" || {
    echo "WARNING: Make sure both $MODEL_A and $MODEL_B are pulled in Ollama." >&2
  }
}

run_unsw_models() {
  echo "=== [Stage: unsw_models] 10-seed UNSW-28 Dual-Model + Cross-Family Verifier ==="
  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset unsw_28 --task binary --backend ollama \
    --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
    --model "$MODEL_A" --verifier-model "$MODEL_B" \
    --seeds "$SEEDS_10" --per-class 16 --K-cr 3 \
    --output "$OUT_BASE/unsw28_binary_${MODEL_A//[:\/]/_}"

  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset unsw_28 --task binary --backend ollama \
    --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
    --model "$MODEL_B" --verifier-model "$MODEL_A" \
    --seeds "$SEEDS_10" --per-class 16 --K-cr 3 \
    --output "$OUT_BASE/unsw28_binary_${MODEL_B//[:\/]/_}"
}

run_unsw_19() {
  echo "=== [Stage: unsw_19] 10-seed Legacy 19-Feature UNSW-NB15 ==="
  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset unsw_19 --task binary --backend ollama \
    --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
    --model "$MODEL_A" --verifier-model "$MODEL_B" \
    --seeds "$SEEDS_10" --per-class 16 --K-cr 3 \
    --output "$OUT_BASE/unsw19_binary_${MODEL_A//[:\/]/_}"
}

run_unsw_multiclass() {
  echo "=== [Stage: unsw_multiclass] 5-seed 6-Class UNSW-28 Attack Categorization ==="
  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset unsw_28 --task multiclass --backend ollama \
    --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
    --model "$MODEL_A" --verifier-model "$MODEL_B" \
    --seeds "$SEEDS_5" --per-class 16 --max-rules-per-class 4 --K-cr 3 \
    --output "$OUT_BASE/unsw28_multiclass_${MODEL_A//[:\/]/_}"
}

run_unsw_prior() {
  echo "=== [Stage: unsw_prior] 10-seed Realistic SOC Prior Shift (5% & 10%) ==="
  for PRIOR in 0.05 0.10; do
    TAG="${PRIOR/0./}pct"
    python3 -u scripts/run_vleg_cr_v2_server.py \
      --dataset unsw_28 --task binary --backend ollama \
      --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
      --model "$MODEL_A" --verifier-model "$MODEL_B" \
      --seeds "$SEEDS_10" --per-class 16 --K-cr 3 \
      --target-prior "$PRIOR" --subsample-prior \
      --output "$OUT_BASE/unsw28_prior_${TAG}"
  done
}

run_unsw_scaling() {
  echo "=== [Stage: unsw_scaling] 5-seed Scalability N in {16, 32, 64, 128, 256} ==="
  for PER_CLS in 8 16 32 64 128; do
    N=$((PER_CLS * 2))
    python3 -u scripts/run_vleg_cr_v2_server.py \
      --dataset unsw_28 --task binary --backend ollama \
      --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
      --model "$MODEL_A" --verifier-model "$MODEL_B" \
      --seeds "$SEEDS_5" --per-class "$PER_CLS" --K-cr 3 \
      --output "$OUT_BASE/unsw28_scaling_N${N}"
  done
}

run_unsw_kcr() {
  echo "=== [Stage: unsw_kcr] 5-seed Real-Traffic K_cr Sensitivity in {1, 2, 3, 5} ==="
  for KCR in 1 2 3 5; do
    python3 -u scripts/run_vleg_cr_v2_server.py \
      --dataset unsw_28 --task binary --backend ollama \
      --train-csv "$UNSW_TRAIN" --test-csv "$UNSW_TEST" \
      --model "$MODEL_A" --verifier-model "$MODEL_B" \
      --seeds "$SEEDS_5" --per-class 16 --K-cr "$KCR" \
      --output "$OUT_BASE/unsw28_kcr_${KCR}"
  done
}

run_cicids() {
  if [[ ! -f "$CICIDS_TRAIN" || ! -f "$CICIDS_TEST" ]]; then
    echo "Skipping CICIDS2017: $CICIDS_TRAIN or $CICIDS_TEST not found."
    echo "Provide time-separated CICIDS2017 train/test CSVs and re-run: bash scripts/run_all_a800_v2.sh cicids"
    return 0
  fi
  echo "=== [Stage: cicids] 10-seed Binary + 5-seed Multi-Class CICIDS2017 ==="
  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset cicids2017 --task binary --backend ollama \
    --train-csv "$CICIDS_TRAIN" --test-csv "$CICIDS_TEST" \
    --model "$MODEL_A" --verifier-model "$MODEL_B" \
    --seeds "$SEEDS_10" --per-class 16 --K-cr 3 --test-offset 0 \
    --output "$OUT_BASE/cicids2017_binary_${MODEL_A//[:\/]/_}"

  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset cicids2017 --task binary --backend ollama \
    --train-csv "$CICIDS_TRAIN" --test-csv "$CICIDS_TEST" \
    --model "$MODEL_B" --verifier-model "$MODEL_A" \
    --seeds "$SEEDS_10" --per-class 16 --K-cr 3 --test-offset 0 \
    --output "$OUT_BASE/cicids2017_binary_${MODEL_B//[:\/]/_}"

  python3 -u scripts/run_vleg_cr_v2_server.py \
    --dataset cicids2017 --task multiclass --backend ollama \
    --train-csv "$CICIDS_TRAIN" --test-csv "$CICIDS_TEST" \
    --model "$MODEL_A" --verifier-model "$MODEL_B" \
    --seeds "$SEEDS_5" --per-class 16 --max-rules-per-class 4 --K-cr 3 --test-offset 0 \
    --output "$OUT_BASE/cicids2017_multiclass_${MODEL_A//[:\/]/_}"
}

preflight

case "$STAGE" in
  unsw_models)     run_unsw_models ;;
  unsw_19)         run_unsw_19 ;;
  unsw_multiclass) run_unsw_multiclass ;;
  unsw_prior)      run_unsw_prior ;;
  unsw_scaling)    run_unsw_scaling ;;
  unsw_kcr)        run_unsw_kcr ;;
  cicids)          run_cicids ;;
  all)
    run_unsw_models
    run_unsw_19
    run_unsw_multiclass
    run_unsw_prior
    run_unsw_scaling
    run_unsw_kcr
    run_cicids
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    exit 1
    ;;
esac

echo "=== Completed stage '$STAGE'. Results under $OUT_BASE ==="
