#!/bin/bash
# The ladder down to fully online: window_backprop_gpt_small with updates every 256, 64 and 1 bytes, three learning rates each.
# Runs one after another; extra flags go to every run, e.g.  scripts/ladder.sh --device cuda --end 1e7
set -euo pipefail
cd "$(dirname "$0")/.."
for n in 256 64 1; do
  for lr in 1e-4 3e-4 1e-3; do
    python train.py --config config/window_backprop_gpt_small.yaml --algo.next_n "$n" --algo.optimizer.lr "$lr" --name "ladder-n$n-lr$lr" "$@"
  done
done
