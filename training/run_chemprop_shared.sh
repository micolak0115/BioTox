#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
CHEMPROP_OUT="${CHEMPROP_OUT:-${HERE}/../work/chemprop}"
GPU_INDEX="${GPU_INDEX:-1}"
SPLIT_MODE="${SPLIT_MODE:-single}"
case "${SPLIT_MODE}" in
  single) INPUT_DIR="${HERE}/../data/chem/single"; VALID="${HERE}/../data/shared/single/split_valid.csv"; TEST="${HERE}/../data/shared/single/split_test.csv" ;;
  oof)
    FOLD="${FOLD:?Set FOLD to 0, 1, 2, 3 or 4 for OOF inputs}"
    case "${FOLD}" in [0-4]) ;; *) echo "FOLD must be 0 through 4" >&2; exit 2 ;; esac
    INPUT_DIR="${HERE}/../data/chem/oof/fold_${FOLD}"
    VALID="${HERE}/../data/shared/oof/fold_$(( (FOLD + 1) % 5 )).csv"
    TEST="${HERE}/../data/shared/oof/fold_${FOLD}.csv"
    CHEMPROP_OUT="${CHEMPROP_OUT}/oof/fold_${FOLD}"
    ;;
  *) echo "SPLIT_MODE must be single or oof" >&2; exit 2 ;;
esac
TASKS=(NR-AR NR-AR-LBD NR-AhR NR-Aromatase NR-ER NR-ER-LBD NR-PPAR-gamma SR-ARE SR-ATAD5 SR-HSE SR-MMP SR-p53)
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-50}"
mkdir -p "${CHEMPROP_OUT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED="${SEED}"
"${PYTHON}" -u -c 'import sys,random,numpy as np,torch; seed=int(sys.argv[0]); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False; from chemprop.train import chemprop_train; sys.argv=sys.argv[1:]; chemprop_train()' "${SEED}" \
  --data_path "${INPUT_DIR}/split_train.csv" \
  --separate_val_path "${VALID}" \
  --separate_test_path "${TEST}" \
  --smiles_columns smiles_canon --target_columns "${TASKS[@]}" \
  --dataset_type classification --loss_function binary_cross_entropy --metric prc-auc \
  --epochs "${EPOCHS}" --batch_size "${BATCH_SIZE}" \
  --hidden_size 300 --depth 5 --dropout 0.5 --ffn_hidden_size 300 --ffn_num_layers 2 \
  --ensemble_size 1 --seed "${SEED}" --pytorch_seed "${SEED}" --save_preds \
  --save_dir "${CHEMPROP_OUT}/model" --gpu "${GPU_INDEX:-1}" \
  2>&1 | tee "${CHEMPROP_OUT}/train.log"
