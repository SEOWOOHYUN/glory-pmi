#!/usr/bin/env bash
# Run the Adressa-1week arms end to end on a RunPod pod (or any Linux CUDA box).
#
# Colab kept losing the runtime mid-run, so this does the same work without a browser
# session to lose. Everything is idempotent: re-running continues from the last
# checkpoint rather than starting over.
#
#   cd /workspace && git clone -b feat/pmi-edge-weighted-aggregation \
#       https://github.com/SEOWOOHYUN/glory-pmi.git && cd glory-pmi
#   nohup bash scripts/run_runpod.sh > /workspace/glory.log 2>&1 &
#   tail -f /workspace/glory.log
#
# nohup matters: without it the run dies when the SSH session drops. `tmux` works too.
#
# Knobs (environment variables, all optional):
#   STORE=/workspace/glory-pmi-store   data and results live here; keep it on the volume
#   EPOCHS=2  VAL_SKIP_EPOCHS=1  VAL_STEPS=5000  VAL_IMPRESSIONS=50000  SEED=3407
#   DATA_SEED=3407                     preparation seed; hold it fixed while
#                                      varying SEED, or the arms stop sharing
#                                      an evaluation set
#   ARMS="count:none count:ppmi ppmi:none"   method:edge_weight pairs, in order;
#                                      ARMS="" prepares the data and trains nothing
#   SKIP_INSTALL=1                     reuse an environment you already installed
#   STOP_WHEN_DONE=1                   stop the pod when the run ends, for an
#                                      unattended overnight run (keeps the volume)
#   MAX_HOURS=12                       with STOP_WHEN_DONE, stop even if it hangs
#
# Every arm must share the same knobs, or the arms stop being comparable.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STORE="${STORE:-/workspace/glory-pmi-store}"
# SEED is the TRAINING seed: model init, shuffling, dropout. DATA_SEED is the
# PREPARATION seed: negative sampling and the validation subsample. They are
# separate because FULL and DATA are named without a seed, so a warm pod would
# silently reuse whatever data it already had while a fresh pod would build a
# different validation split -- the same run would measure two different things
# depending on pod state. Keep DATA_SEED at 3407 for every seed in the variance
# study so all seeds share one evaluation set and one files_sha256.
SEED="${SEED:-3407}"
DATA_SEED="${DATA_SEED:-3407}"
EPOCHS="${EPOCHS:-2}"
VAL_SKIP_EPOCHS="${VAL_SKIP_EPOCHS:-1}"
VAL_STEPS="${VAL_STEPS:-5000}"
VAL_IMPRESSIONS="${VAL_IMPRESSIONS:-50000}"
# `${ARMS-...}`, not `${ARMS:-...}`: an explicitly empty ARMS must mean "no arms,
# just prepare the data", and `:-` would quietly restore the default instead.
ARMS="${ARMS-count:none count:ppmi ppmi:none}"
LAMBDA="${LAMBDA:-5}"
# GLORY, or NRMS for the contextual baseline. NRMS reuses the same data loading,
# so it sees the same training samples and the same validation impressions, but
# reads no graph edges: ARMS still names method:weight pairs and they make no
# difference to it, so run it as ARMS="count:none".
MODEL="${MODEL:-GLORY}"
STOP_WHEN_DONE="${STOP_WHEN_DONE:-0}"
MAX_HOURS="${MAX_HOURS:-12}"

ARCHIVE_URL="https://reclab.idi.ntnu.no/dataset/one_week.tar.gz"
ARCHIVE_BYTES=1414905649
ARCHIVE="$STORE/downloads/one_week.tar.gz"
FULL="$STORE/data/AdressaSmall"
DATA="$STORE/data/AdressaSmall-val$((VAL_IMPRESSIONS / 1000))k"
RUNS="$STORE/runs"

export PROJECT_ROOT="$REPO"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

say() { printf '\n=== %s — %s\n' "$(date -u '+%H:%M:%SZ')" "$*"; }

[ "$MODEL" = GLORY ] || say "model: $MODEL (contextual baseline, no graph)"

# GNU stat on Linux, BSD stat on macOS, so that a dry run on a laptop behaves.
file_size() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1" 2>/dev/null || echo 0; }

mkdir -p "$STORE/downloads" "$STORE/data" "$RUNS"

# ------------------------------------------------- stopping the pod when done
# For an unattended overnight run: release the GPU as soon as the work ends, so
# a finished job does not keep billing until someone wakes up. Stopping keeps the
# volume (and its storage charge); it does not delete anything.
#
# Whether runpodctl works inside a pod without an API key is not documented, and
# the subcommand order differs between versions, so try every route and say so
# loudly if none worked rather than leaving a silent, billing GPU.
WATCHDOG=''

stop_pod() {
  local id="${RUNPOD_POD_ID:-}"
  if [ -z "$id" ]; then
    echo '!!! RUNPOD_POD_ID is not set, so this script cannot stop the pod.'
    echo '!!! Stop it yourself in the RunPod console — the GPU is still billing.'
    return 1
  fi
  runpodctl stop pod "$id" && return 0
  runpodctl pod stop "$id" && return 0
  if [ -n "${RUNPOD_API_KEY:-}" ]; then
    curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" \
         "https://rest.runpod.io/v1/pods/$id/stop" && return 0
  fi
  echo '!!! COULD NOT STOP THE POD. Stop it in the RunPod console.'
  echo '!!! The GPU is still billing.'
  return 1
}

on_exit() {
  local code=$?
  [ -n "$WATCHDOG" ] && kill "$WATCHDOG" 2>/dev/null || true
  say "run ended with exit status $code — stopping the pod"
  stop_pod || true
}

if [ "$STOP_WHEN_DONE" = '1' ]; then
  if [ -z "${RUNPOD_POD_ID:-}" ]; then
    echo 'STOP_WHEN_DONE=1 but RUNPOD_POD_ID is not set — refusing to start,'
    echo 'because the pod would run until the balance ran out. Unset'
    echo 'STOP_WHEN_DONE and stop the pod yourself, or run this inside a RunPod pod.'
    exit 1
  fi
  command -v runpodctl >/dev/null 2>&1 \
    || echo 'note: runpodctl is not installed; will fall back to the REST API'
  say "will stop pod $RUNPOD_POD_ID when this ends (budget ${MAX_HOURS}h)"
  trap on_exit EXIT
  # A crash is covered by the trap; a hang is not, so cap the wall clock too.
  ( sleep "$((MAX_HOURS * 3600))"
    say "watchdog: the ${MAX_HOURS}h budget is spent, stopping the pod"
    stop_pod || true ) &
  WATCHDOG=$!
  disown "$WATCHDOG" 2>/dev/null || true  # keep the kill out of the log
fi

# ---------------------------------------------------------------- dependencies
if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  say 'installing dependencies (torch is expected to be in the image already)'
  python -c 'import torch' 2>/dev/null || {
    echo 'torch is missing. Use a RunPod PyTorch CUDA template, or install a wheel first:'
    echo '  pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126'
    exit 1
  }
  # scikit-learn, pandas and tqdm ship with Colab, so a Colab run never revealed
  # that they were missing here. A bare CUDA image has none of them.
  pip install -q torch-geometric==2.6.1 nltk==3.9.1 omegaconf==2.3.0 \
      hydra-core==1.3.2 wandb==0.19.11 pyrootutils==1.0.4 \
      scikit-learn==1.6.1 pandas==2.2.3 tqdm==4.67.1
  pip freeze > "$STORE/environment-lock.txt"
fi

# Fail in seconds on a missing package rather than after the data preparation.
say 'checking imports'
python - <<'PY'
import importlib.util, sys
missing = [m for m in ('hydra', 'nltk', 'numpy', 'omegaconf', 'pandas', 'pyrootutils',
                       'sklearn', 'torch', 'torch_geometric', 'tqdm', 'wandb')
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit('missing packages: %s - rerun without SKIP_INSTALL=1' % ', '.join(missing))
print('all imports present')
PY

python - <<'PY'
import torch
print('torch', torch.__version__, '| cuda', torch.version.cuda, '| available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu  ', torch.cuda.get_device_name(0))
PY

# ---------------------------------------------------------------------- data
if [ ! -f "$ARCHIVE" ] || [ "$(file_size "$ARCHIVE")" != "$ARCHIVE_BYTES" ]; then
  say 'downloading Adressa one-week (1.4 GB, resumable)'
  curl -fL -C - --retry 5 --retry-delay 5 "$ARCHIVE_URL" -o "$ARCHIVE"
fi
actual="$(file_size "$ARCHIVE")"
[ "$actual" = "$ARCHIVE_BYTES" ] || { echo "archive incomplete: $actual/$ARCHIVE_BYTES — rerun to resume"; exit 1; }
say "archive OK ($actual bytes)"

if [ ! -d "$FULL" ]; then
  say 'preparing Adressa (CET days 1-4 history, 5 train, 6 val, 7 test)'
  python "$REPO/scripts/prepare_data.py" adressa-1week \
      --archive "$ARCHIVE" --output "$FULL" --seed "$DATA_SEED" --negatives 20
fi

# Validation is sampled, training and test are hard-linked unmodified. A full
# validation pass took 31.3 min and wrote a 247 MB jsonl each time; 50k cuts that
# to about 6.2 min and 49 MB, well inside the precision this comparison needs.
if [ ! -d "$DATA" ]; then
  say "reducing the validation split to ~$VAL_IMPRESSIONS impressions"
  python "$REPO/scripts/reduce_validation.py" \
      --input "$FULL" --output "$DATA" \
      --val-impressions "$VAL_IMPRESSIONS" --seed "$DATA_SEED"
fi

say "seeds: training $SEED, preparation $DATA_SEED"
say 'graph audit (CPU) — does the neighbour set actually change?'
python "$REPO/scripts/audit_graph.py" \
    --behaviors "$FULL/train/behaviors.tsv" --output "$RUNS/adressa-graph.json" --k 8 \
  | python -c '
import json, sys
report = json.load(sys.stdin)
print("{:<16}{:>12}{:>12}{:>14}".format("method", "Head", "singleton", "replacement"))
for row in report["results"]:
    label = row["method"] if row["lambda"] is None else "%s l=%g" % (row["method"], row["lambda"])
    print("{:<16}{:>12.4f}{:>12.4f}{:>14.4f}".format(
        label, row["head_neighbor_ratio"], row["singleton_ratio"], row["replacement_rate"]))
'

# -------------------------------------------------------------------- training
run_dir_for() {
  local method="$1" weight="$2"
  local name="adressa-1week-${method}-lambda${LAMBDA}-seed${SEED}-val$((VAL_IMPRESSIONS / 1000))k-e${EPOCHS}"
  # Both architectures run as method=count, so the directory has to say which.
  if [ "$MODEL" != GLORY ]; then
    name="adressa-1week-${MODEL}-${method}-lambda${LAMBDA}-seed${SEED}-val$((VAL_IMPRESSIONS / 1000))k-e${EPOCHS}"
  fi
  if [ "$weight" = none ]; then
    printf '%s/%s' "$RUNS" "$name"
  else
    printf '%s/%s-w%s' "$RUNS" "$name" "$weight"
  fi
}

finished() {
  python - "$1" <<'PY'
import sys, pathlib, torch
last = pathlib.Path(sys.argv[1]) / 'last.pt'
if not last.is_file():
    raise SystemExit(1)
state = torch.load(last, map_location='cpu', weights_only=False)
raise SystemExit(0 if state['progress']['finished'] else 1)
PY
}

for arm in $ARMS; do
  method="${arm%%:*}"
  weight="${arm##*:}"
  out="$(run_dir_for "$method" "$weight")"

  if finished "$out"; then
    say "skip (already finished): $(basename "$out")"
    continue
  fi

  cmd=(python "$REPO/scripts/run_experiment.py"
       --dataset adressa-1week --model "$MODEL"
       --method "$method" --edge-weight "$weight"
       --lambda "$LAMBDA" --seed "$SEED"
       --data-dir "$DATA" --output "$out"
       --save-every 1000 --val-steps "$VAL_STEPS"
       --epochs "$EPOCHS" --val-skip-epochs "$VAL_SKIP_EPOCHS")

  if [ -f "$out/last.pt" ]; then
    cmd+=(--resume)
    say "resuming: $(basename "$out")"
  else
    # The runner refuses to overwrite a run directory. A directory without last.pt
    # is a start that died before its first checkpoint, so there is nothing to keep.
    # `if` rather than `[ ... ] && { ... }`: under `set -e` a false test as a bare
    # statement ends the script.
    if [ -d "$out" ]; then
      say "discarding a start with no checkpoint: $(basename "$out")"
      rm -rf "$out"
    fi
    [ -f "$DATA/experiment-cache.json" ] || cmd+=(--prepare)
    say "starting: $(basename "$out")"
  fi

  "${cmd[@]}"
  say "done: $(basename "$out")"
done

# ------------------------------------------------------------------ comparison
base="$(run_dir_for count none)/val-best.jsonl"
say 'best validation per arm'
for arm in $ARMS; do
  out="$(run_dir_for "${arm%%:*}" "${arm##*:}")"
  if [ -f "$out/val-best.json" ]; then
    printf '%-14s %s\n' "$arm" "$(cat "$out/val-best.json" | tr -d '\n')"
  else
    printf '%-14s (missing)\n' "$arm"
  fi
done

for arm in $ARMS; do
  # A bare `[ ... ] && continue` would end the script under `set -e` on the arms
  # where the test is false.
  if [ "$arm" = "count:none" ]; then continue; fi
  treat="$(run_dir_for "${arm%%:*}" "${arm##*:}")/val-best.jsonl"
  [ -f "$base" ] && [ -f "$treat" ] || { echo "skip paired comparison for $arm (missing predictions)"; continue; }
  paired="$RUNS/adressa-paired-${arm/:/-w}-e${EPOCHS}-seed${SEED}.json"
  say "paired bootstrap: $arm vs count:none"
  python "$REPO/scripts/compare_runs.py" --baseline "$base" --treatment "$treat" --output "$paired"
done

say 'all arms complete'
