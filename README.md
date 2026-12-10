# online-rnn-bench

Online learning algorithms for recurrent nets and transformers, compared on byte streams (enwik8, enwik9) by
prequential code length: every byte is predicted before the learner sees it, and the score is the sum of those code
lengths (the area), in bits per byte. A stream is read once, in order; no tokenizer; memory and compute are counted for
every run.

## Use

```bash
uv sync
cp path/to/enwik8 data/enwik8                                       # the default stream; any file works: data=path/to/file
uv run pytest                                                       # all tests, CPU, about a minute
uv run python train.py --config config/window_backprop_gpt_small.yaml algo.optimizer.lr=3e-4 device=cuda
uv run python train.py --config config/rtrl_rnn32.yaml algo.net.hidden=64 end=1e6
uv run python train.py --help                                       # every universal setting and its default
uv run python train.py --resume runs/<run id> end=2e7               # continue a stopped run exactly
uv run python train.py --config config/rtrl_rnn32.yaml wandb=my-project   # also mirror the log to wandb, live
uv run python train.py --config runs/<run id>/run.yaml              # a new run with exactly that run's settings
scripts/ladder.sh device=cuda                                       # a sweep: a bash loop over train.py
uv run python bench.py --at_bytes 1e6                               # rank runs at a common number of bytes
uv run python bench.py --plot flops                                 # scatter of every logged point, with the frontier
uv run python bench.py runs other/runs --plot budget                # the benchmark figure, remade from every run folder
uv run python quality.py net.hidden=64                              # each rule's gradient against RTRL's, on a small net
```

A run refuses to start without a commit or with uncommitted changes, so that its commit reproduces it, and a resume
refuses to continue on any other code than the run started with. `--allow_dirty` overrides both and saves the diff
(new, untracked files included), which applied to the commit gives back the code that ran.

## Files

| file | what it does |
|---|---|
| data.py | the stream: any file, read as raw bytes and loaded once onto the device; `get(pos, n)` returns n inputs and their n targets; its sha256 goes into run.yaml, and a resume refuses a file that no longer matches it |
| algorithms/ | learning rules, one file each, each a subclass of `base.Algorithm` (the protocol train.py calls) with its cost formulas: `window_backprop` (backprop on windows), `bptt` (truncated backprop through time), `rtrl` (exact forward-mode gradient), `uoro` (its rank-one unbiased estimate; `rank: k` averages k of them), `eprop` (its diagonal: each weight's credit through the one unit it feeds, biased, memory P; the input table's trace is advanced once per update, in closed form; exact on `diag_rnn`), `snap2` (SnAp-2 on `sparse_rnn`: RTRL's sensitivity kept where a weight reaches a unit within two steps, about (1 + fan_in) P numbers; biased, less than e-prop; exact at fan_in = hidden); `graphed` wraps an algorithm that allows it (`graphs`, e-prop) and replays its update as two CUDA graphs after four eager ones, the same numbers without the kernel launches |
| models/ | nets, independent of how they learn, each a subclass of one kind in `base.py`: `WindowNet` (`gpt`) or `RecurrentNet` (`rnn`, tanh or GRU cell; `sparse_rnn`, a fixed random fan-in; `diag_rnn`, each unit reads only itself and the input; each takes `passes`, applications of the cell per byte, 1 by default). An algorithm asks for a kind; any net of that kind works with it, except the rules that need a net's closed forms (e-prop, SnAp-2: one pass, and they say which nets) |
| optimizers/ | optimisers, each a subclass of `base.Optimizer` (shared schedule, clipping, carried state) giving its update rule and its FLOPs per step: `adamw` (`kernel`: `compiled`, the default, one torch.compile'd pass per weight with the clip folded in; `fused`, torch's kernel; `foreach`, the update written out, the one the FLOP tests count), `sgd` |
| metrics/ | what a run measures and writes down, one file each: `meter` (code length in bits; running totals of area and FLOPs), `timer` (where the wall time goes, by phase, on the host and the GPU), `logger` (log.jsonl, a line per interval; with `wandb=<project>`, each line is also sent to wandb for a live view, while log.jsonl stays the record) |
| train.py | the one loop: asks the algorithm how many bytes it wants, scores its predictions, lets it learn |
| settings.py | the settings of a run: defaults, then a YAML file, then `key=value` arguments, merged and type-checked by OmegaConf |
| rundir.py | a run folder: creating or resuming it and recording the code that ran (commit and diff); and `Run`, the run as it goes, which the loop runs inside: when to log and checkpoint, the stop on a signal or on divergence, the final line |
| bench.py | reads every run folder; ranks at a common point or plots; `--plot budget` is the benchmark figure: per data size, each run's FLOPs per byte against its bits per byte, and per learning rule the best configuration at each budget (seeds averaged). Nothing is stored, so new or longer runs appear the next time it is made |
| quality.py | gradient quality: an RTRL learner trains on the stream and every other rule, given its weights before each update, computes its own gradient; reports the mean cosine to RTRL's gradient, the cosine of the summed gradients (bias without the noise) and the norm ratio |
| config/ | YAML templates: an algorithm with its net, settings and optimiser, reused by many runs; `onestep_rnn256` is the one-step baseline (BPTT with T = 1, AdamW with beta1 = 0) |
| scripts/ | sweeps: `optimizer_sweep.sh`, each online rule under AdamW with momentum and without (beta1 = 0); `qd.py`, a queue daemon that keeps a node's GPUs full from a shared to-do file and relaunches diverged runs at a third of the rate; `scaling_todo.py`, the UORO-vs-transformer size grid as to-do lines; `scaling_report.py`, bits per byte at fixed data sizes per run |
| tests/ | the tests that the code is right (see each file's docstring) |

## Settings

A YAML file can hold everything. Its top level holds the universal settings, the same for every algorithm (data range,
seed, device, precision, logging; `train.py --help`). Under `algo:` is everything about the algorithm, as a nested dict:

```yaml
algo:
  name: bptt                         # picks the algorithm; the rest are its constructor's arguments
  net: {name: rnn, hidden: 256, cell: tanh}     # name picks the net in models/; it must be a kind bptt trains
  next_n: 64
  T: 64
  optimizer: {name: adamw, lr: 1e-3, schedule: warmup_constant, warmup: 100}   # name picks one in optimizers/
```

The dict goes to the algorithm's constructor as keyword arguments, `BPTT(device, **settings)`, and its nested parts on
to `models.make` and to `optim.Optimizer` the same way. The constructors are typed and say what each setting means; a setting
that matters has no default, so every config must write it out. A new algorithm or net brings its own settings without touching
train.py. The algorithm is built before anything is written, so an unknown, missing or bad setting stops the run before it
starts. run.yaml records the settings as given; the commit beside them fixes every default left out, so
the same settings on the same commit are the same run. Arguments override the file, each a
`key=value`: universal settings by name (`seed=1`), anything in the algorithm by its dotted path
(`algo.net.hidden=64`); the value is read as YAML, and a dict is merged into what the file has. The templates in
config/ are configs reused by many runs; sweeps are bash loops in scripts/.

## The loop

```python
while pos + algo.next_n() + 1 <= end:
    n = algo.next_n()                        # bytes before the next update; 1 = fully online
    x, y = stream.get(pos, n)
    logits = algo.predict(x)                 # position t may use only x[:t+1] and what the algorithm carried
    area += bits(logits, y)                  # scored by train.py, before the algorithm learns from y
    algo.learn(y)
    pos += n
```

Anything an algorithm keeps from the past counts as its memory; replay is allowed and reported, not banned. Each
algorithm declares its FLOPs per update and its memory as plain functions of its settings (`cost()`); the tests
check both against what actually happens. Memory is counted in numbers: a carried byte and a carried float count one each.
FLOPs are the nets' multiply-adds with weights (2 each; matrix multiplies, or the connections of a sparse net), plus
every elementwise operation of the optimiser's step, which is a few per parameter and so not small next to the net when
an update is one byte. The nets' own elementwise work (activations, norms, biases) is left out.

`bench.py` compares runs only on the same stream (the same data, by sha256, from the same first byte) and at a common
number of bytes or FLOPs. Its rows show the settings in which runs differ, the commit included.

## A run folder: runs/\<run id\>/

| file | holds |
|---|---|
| run.yaml | every command that ran it (the start, then each resume), each with its commit and any uncommitted changes; every setting as given (`config`); parameters, FLOPs per update and memory; the data and its sha256; python, torch, CUDA, GPU, host |
| git.diff, git-1.diff, ... | the uncommitted changes of the start (and of resume 1, ...), when run with `--allow_dirty` |
| log.jsonl | one line per interval, written as it goes: bytes, area, bits per byte, FLOPs, updates, wall time, and where that interval went (`time`: seconds per phase on the host and, from CUDA events at the phase boundaries, on the GPU, each adding up to the interval; and `gpu_busy`, the share of time a kernel ran. Near 1 the run is GPU-bound and `gpu` says where the GPU works, while `host` only says where the host waited for it; the events slow a small, host-bound model by about 4%); the last line is `final`, with a status: done, preempted, diverged (`diverged_windows` logged windows in a row above `diverged_bpb`, or one NaN window) or failed (no final line: running, or stale once nothing in the folder has changed for two checkpoint intervals) |
| ckpt.pt | everything needed to resume exactly; written every `ckpt_every` bytes and every `ckpt_minutes` |
