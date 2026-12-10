#!/bin/bash
# The optimiser as an axis: each fully online rule under AdamW as usual (momentum) and RMSprop-style (beta1 = 0 and a
# long second-moment average, what one-step online learners are usually run with), three learning rates each.
# Runs one after another; extra arguments go to every run, e.g.  scripts/optimizer_sweep.sh device=cuda end=1e7
set -euo pipefail
cd "$(dirname "$0")/.."
for config in onestep_rnn256 uoro_rnn256 eprop_diag_rnn1024 snap2_sparse_rnn1024; do
  for opt in momentum:[0.9,0.999] rmsprop:[0.0,0.99995]; do
    for lr in 1e-4 3e-4 1e-3; do
      python train.py --config "config/$config.yaml" algo.optimizer.betas="${opt#*:}" algo.optimizer.lr="$lr" \
        name="opt-$config-${opt%%:*}-lr$lr" "$@"
    done
  done
done
