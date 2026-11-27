#!/usr/bin/env bash
# Full pipeline, from the raw Kaggle files to the analysis, in execution order.
#
# Usage (from the project root, with the virtual environment active):
#   bash scripts/reproduce.sh                       # every step except the test evaluation
#   bash scripts/reproduce.sh --skip grid,seeds     # skip some steps
#   bash scripts/reproduce.sh --only analysis,env   # run only some steps
#   bash scripts/reproduce.sh --list                # print the steps and exit
#   bash scripts/reproduce.sh --unlock-test         # also run the single test evaluation
#
# Steps: data audit subset panel features baselines grid seeds compare
#        ablation test analysis env
#
# The runs that produce reported numbers (baselines, grid, seeds, ablation,
# test) refuse to start with uncommitted source changes, so that every result
# in results/runs/runs.csv points at a commit. Training steps run one model per
# process because PyTorch and LightGBM cannot share one. Compute time and
# hardware of the reported runs: docs/compute_budget.md, docs/environment.md.

set -euo pipefail

STEPS="data audit subset panel features baselines grid seeds compare ablation test analysis env"
# Files of data/raw/ the pipeline reads. test.csv and sample_submission.csv
# are never read: the test period is cut from train.csv.
RAW_FILES="train.csv stores.csv oil.csv holidays_events.csv transactions.csv"

skip=""
only=""
unlock_test=false

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip) skip="${2:?--skip needs a comma-separated list}"; shift 2 ;;
        --only) only="${2:?--only needs a comma-separated list}"; shift 2 ;;
        --unlock-test) unlock_test=true; shift ;;
        --list) echo "$STEPS"; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# A typo in a step name would silently skip nothing, so names are checked.
for name in ${skip//,/ } ${only//,/ }; do
    if [[ " $STEPS " != *" $name "* ]]; then
        echo "Unknown step '$name'. Steps: $STEPS" >&2
        exit 2
    fi
done

wants() {
    local step="$1"
    if [[ -n "$only" && ",$only," != *",$step,"* ]]; then return 1; fi
    if [[ ",$skip," == *",$step,"* ]]; then return 1; fi
    return 0
}

run_step() {
    local step="$1"
    shift
    if ! wants "$step"; then
        echo "--- skip  $step"
        return 0
    fi
    echo "=== step  $step"
    local start=$SECONDS
    "$@"
    echo "    done  $step in $((SECONDS - start)) s"
}

cd "$(dirname "$0")/.."

# The five raw files must be present (download: README.md, section Data).
check_raw_data() {
    local missing=0
    for file in $RAW_FILES; do
        if [[ ! -f "data/raw/$file" ]]; then
            echo "Missing data/raw/$file" >&2
            missing=1
        fi
    done
    return $missing
}

# Validation comparison of the frozen models and baselines.
compare_models() {
    python scripts/compare_models.py
}

# Ablation A / B / C with the frozen settings, then its summary tables.
run_ablation() {
    python scripts/run_ablation.py --resume
    python scripts/analyze_ablation.py
}

# Single test evaluation. This is the only step that reads the test
# period, and it is meant to run exactly once: evaluate_test.py runs only on
# the commit tagged pre-test-freeze and refuses a second evaluation when test
# results already exist. It is therefore off unless --unlock-test is given.
run_test_evaluation() {
    if [[ "$unlock_test" != true ]]; then
        echo "    WARNING: the test evaluation is locked. It reads the test period and"
        echo "    may run only once, on the commit tagged pre-test-freeze"
        echo "    (git checkout pre-test-freeze). Pass --unlock-test to run it."
        echo "    Skipped; the stored results in results/test/ are used."
        return 0
    fi
    echo "    WARNING: --unlock-test given: refitting on train + validation and"
    echo "    scoring the test period (once)."
    python scripts/evaluate_test.py --unlock-test
    python scripts/summarize_test.py
}

run_step data       check_raw_data
run_step audit      python scripts/run_audit.py         # data audit (TRAIN for behaviour checks)
run_step subset     python scripts/select_subset.py     # 10 stores x 5 families, chosen on TRAIN
run_step panel      python scripts/build_panel.py       # clean daily panel + docs/data_card.md
run_step features   python scripts/build_features.py    # features; scalers fitted on TRAIN
run_step baselines  python scripts/run_baseline.py --official  # seasonal-naive baselines (validation)
run_step grid       python scripts/run_grid.py --resume # fair tuning grid (validation)
run_step seeds      python scripts/run_seeds.py --resume  # 3 seeds, model selection, configs/final
run_step compare    compare_models
run_step ablation   run_ablation
run_step test       run_test_evaluation
run_step analysis   python scripts/run_analysis.py      # analysis tables and figures
run_step env        python scripts/report_env.py        # docs/environment.md, docs/compute_budget.md
