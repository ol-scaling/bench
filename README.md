# online-rnn-bench

Online learning algorithms for recurrent nets and transformers, compared on one byte stream (enwik8) by prequential code
length: every byte is predicted before the learner sees it, and the score is the sum of those code lengths (the area),
in bits per byte. One stream, read once, in order; no tokenizer; memory and compute are counted for every run.

## Use

```bash
uv sync
uv run python prepare.py enwik8 path/to/enwik8        # -> data/enwik8/enwik8.bin + meta.json
uv run pytest                                          # all tests, CPU, about a minute
uv run python train.py config/gpt_small.py --opt.lr=3e-4
uv run python launch.py config/exp_ladder.py           # one command per run of an experiment (--local runs them)
uv run python bench.py --at-bytes 1e6                  # rank runs at a common number of bytes
uv run python bench.py --plot flops                    # scatter of every logged point, with the frontier
```

A run refuses to start without a commit or with uncommitted changes, so that its commit reproduces it
(`--run.allow_dirty=True` overrides this and saves the diff).

## Files

| file | what it does |
|---|---|
| prepare.py | a dataset as one flat file of bytes, plus its length and sha256 |
| data.py | the stream: `get(pos, n)` returns n inputs and their n targets |
| model.py | architectures only (byte GPT; one-layer RNN with a tanh or GRU cell) and their cost formulas |
| optim.py | optimisers and step-count schedules, shared by all algorithms |
| algos/ | one file per learning algorithm: `backprop` (transformer), `bptt` and `rtrl` (RNN) |
| metrics.py | code length in bits; running totals of area, FLOPs, memory |
| train.py | the one loop: asks the algorithm how many bytes it wants, scores its predictions, lets it learn; logs, checkpoints |
| launch.py | an experiment file -> one train.py command per run |
| bench.py | reads every run folder; ranks at a common point or plots |
| config/ | model presets and experiment files |
| tests/ | the tests that the code is right (see each file's docstring) |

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
algorithm declares its FLOPs per update and its memory as plain functions of the config (`cost(cfg)`); the tests check
both against what actually happens.

## A run folder: runs/\<run id\>/

| file | holds |
|---|---|
| cmd.txt | the exact command (and each resume) |
| git.txt | the commit, and any uncommitted changes (diff in git.diff) |
| config.json | every setting after merging |
| env.json | python, torch, CUDA, GPU, host |
| data.json | dataset, sha256, byte range |
| log.jsonl | one line per interval, written as it goes: bytes, area, bits per byte, FLOPs, memory, wall time |
| summary.json | the latest line and a status: running, preempted, done, failed |
| ckpt.pt | everything needed to resume exactly: `python train.py --run.resume=runs/<run id>` |

## Settings

Defaults are at the top of train.py. A config file replaces whole sections (`model = dict(...)`); flags set single keys
(`--opt.lr=1e-3`), applied in order. Sections: model, opt, algo, data, run.
