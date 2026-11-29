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
# hardware of the reported runs: docs/forecasting/compute_budget.md, docs/forecasting/environment.md.
# Every step is a command of the project's command-line interface
# (python -m src.interfaces.cli --list).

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

cli() {
    python -m src.interfaces.cli "$@"
}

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


# Single test evaluation. This is the only step that reads the test
# period, and it is meant to run exactly once: evaluate-test runs only on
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
    cli evaluate-test --unlock-test
    cli summarize-test
}

run_step data       check_raw_data
run_step audit      cli audit                 # data audit (TRAIN for behaviour checks)
run_step subset     cli select-subset         # 10 stores x 5 families, chosen on TRAIN
run_step panel      cli build-panel           # clean daily panel + docs/forecasting/data_card.md
run_step features   cli build-features        # features; scalers fitted on TRAIN
run_step baselines  cli baseline --official   # seasonal-naive baselines (validation)
run_step grid       cli grid --resume         # fair tuning grid (validation)
run_step seeds      cli seeds --resume        # 3 seeds, model selection, configs/final
run_step compare    cli compare               # validation comparison of the frozen models
run_step ablation   cli ablation --resume     # ablation runs with the frozen settings, then summary
run_step test       run_test_evaluation
run_step analysis   cli analysis              # analysis tables and figures
run_step env        cli report-env            # docs/forecasting/environment.md, docs/forecasting/compute_budget.md
