#!/usr/bin/env bash
# Test saved checkpoints, training and testing any missing seeds first.
set -euo pipefail

usage() {
    echo "Usage: bash run_results.sh [BRCA|LGG|ROSMAP|LUAD|all] [0|25|50|75|100|all] [42|142|242|342|442|all]"
    echo "Example: bash run_results.sh BRCA 0 42"
    echo "Uses archived or previously trained weights. Missing seeds train from the setting's summary.json."
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 3 )); then usage >&2; exit 2; fi

datasets=(BRCA LGG ROSMAP LUAD)
settings=(0 25 50 75 100)
seeds=(42 142 242 342 442)
case "${1:-all}" in
    all) ;;
    BRCA|LGG|ROSMAP|LUAD) datasets=("$1") ;;
    *) usage >&2; exit 2 ;;
esac
setting=${2:-all}
setting=${setting#All-}
setting=${setting%\%}
case "$setting" in
    all) ;;
    0|25|50|75|100) settings=("$setting") ;;
    *) usage >&2; exit 2 ;;
esac
case "${3:-all}" in
    all) ;;
    42|142|242|342|442) seeds=("$3") ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
scratch=$(mktemp -d)
trap 'rm -f -- "$scratch"/seed_*.json; rmdir -- "$scratch"' EXIT

run_seed() (
    local dataset=$1 setting=$2 seed=$3 output=$4
    local archive="result/$dataset/$setting" cache="runs/$setting/$dataset/seed_$seed"
    local checkpoint="$archive/seed_$seed/model_best.pt"
    if [[ ! -f "$checkpoint" ]]; then
        mkdir -p -- "$cache"
        # Serialize training of the same seed across concurrent script invocations.
        exec 9>"$cache/.train.lock"
        flock -x 9
        checkpoint="$cache/model_best.pt"
        if [[ ! -f "$checkpoint" ]]; then
            if [[ ! -f "$archive/summary.json" ]]; then
                echo "Cannot train $dataset $setting seed $seed: missing $archive/summary.json" >&2
                return 1
            fi
            local stage trained
            stage=$(mktemp -d "$cache/.training.XXXXXX")
            trap 'rm -rf -- "$stage"' EXIT
            echo "Training and testing $dataset $setting seed $seed"
            python train.py --config "$archive/summary.json" --seeds "$seed" --save_path "$stage"
            trained="$stage/$dataset/seed_$seed"
            # Publish the checkpoint last, after training and fixed-mask testing succeed.
            mv -- "$trained"/{normalization.npz,test_mixed_availability.npy,selection.json,test_results.json} "$cache/"
            mv -- "$trained/model_best.pt" "$checkpoint"
            echo "Saved trained checkpoint: $checkpoint"
            cp -- "$cache/test_results.json" "$output"
            return
        fi
        flock -u 9
    fi
    echo "Testing saved checkpoint: $checkpoint"
    python infer.py "$checkpoint" --mixed --output "$output"
)

for dataset in "${datasets[@]}"; do
    for percent in "${settings[@]}"; do
        group="result/$dataset/All-${percent}%"
        outputs=()
        for seed in "${seeds[@]}"; do
            output="$scratch/seed_$seed.json"
            run_seed "$dataset" "All-${percent}%" "$seed" "$output"
            outputs+=("$output")
        done

        # Report fresh predictions on the same percentage scale as the paper.
        python - "$group" "${outputs[@]}" <<'PY'
import json
import statistics
import sys
from pathlib import Path

group = sys.argv[1]
rows = [json.loads(Path(p).read_text(encoding="utf-8"))["Mixed"] for p in sys.argv[2:]]
print(f"\n{group} | Mixed (%) | {len(rows)} seed(s)")
for key, label in [("acc", "ACC"), ("f1_weighted", "Weighted F1"),
                   ("f1_macro", "Macro F1"), ("auc", "AUC")]:
    values = [100 * row[key] for row in rows]
    result = f"{statistics.mean(values):.2f}"
    if len(values) > 1:
        result += f" ± {statistics.stdev(values):.2f}"
    print(f"  {label:<12} {result}")
print()
PY
    done
done
