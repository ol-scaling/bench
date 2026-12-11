# Stream-learning harness: spec

A harness for research on online learning rules. Each idea is one self-contained submission. A submission is scored
by reading a byte stream once, predicting each byte before learning from it. The harness does the scoring; a submission
reports its own cost, in FLOPs.

Status: plan. Nothing here is built yet. The previous code is on `main`.

## Layout

```
harness/                    the loop, scoring, timing, run folders, reports; versioned
datasets/                   what a run is scored on, one file each
  enwik9.yaml               the stream (name, source, how it is put together) and its rungs, each with the hash of
                            the bytes up to it
submissions/
  <name>/                   any name not already taken
    algorithm.py            the idea: implements the API, complete in itself
    idea.md                 hypothesis, parent submission, outcome
    configs/<name>.yaml     hyperparameters only
    runs/<run id>/
      run.yaml              submission hash, config, dataset, seed, harness version, environment
      log.jsonl             the result
```

A run is **submission × config × dataset × seed**. Data files and checkpoints are not in git.

## Submission rules

1. **API.** The harness builds the algorithm as `Algorithm(device, **config)`. Then, for every byte of the stream, it
   calls `predict()`, which returns a score for each of the 256 values the next byte may take, and `learn(byte)`,
   which gives the byte that came. Also `cost()`, the submission's own estimate of its FLOPs per byte and of the
   numbers it holds in memory; and `state_dict()` / `load_state_dict()` for resume. It calls nothing else.
2. **A byte at a time.** A byte is given only after its prediction is in, so no prediction can use the byte it is
   scored on. When a submission changes its weights (every byte, every 64) is its own business.
3. **Bytes out, whatever is inside.** A submission may work in tokens, as long as it turns its prediction into one
   over the next byte; that work counts in its FLOPs. A vocabulary is fixed without the data or learned during the
   run, never built from the dataset beforehand.
4. **The harness places the run.** It names one device. Bytes arrive on it and predictions come back on it.
5. **One process, one stream.** A run is a single process reading a single stream in order. There is no data-parallel
   training (DDP): there is no batch to split. A submission may use more devices inside its one process, once the
   harness can name several; it may not start processes of its own.
6. **Self-contained.** A submission imports the platform (Python, PyTorch) and nothing from the repo: not the harness,
   not another submission. There is no shared library of nets or optimisers.
7. **Fork, don't edit.** `algorithm.py` is frozen at its first run. Different code is a new submission, copied from its
   parent and naming it in `idea.md`. The diff from the parent is the idea.
8. **Code or config.** Different numbers (size, learning rate, a choice between options the file already has) are a
   config. Different code is a fork.
9. **Append-only.** Configs and runs are added, never changed once a run uses them.
10. **Nothing depends on the end.** No setting may use the total length of a run, so a run's first N bytes are the same
   however long it goes on.

## Runs

- **Identity.** Hash of the submission's code, the config, the dataset (the hash of the bytes the run reads), the
  seed, the harness version. No clean-commit rule.
- **Deterministic.** The same identity in the same environment gives the same log, exactly.
- **Extending.** A longer run is the same run continued, not a new run or a new submission. Its scores at earlier
  points do not change.
- **Checkpoints are a cache.** Kept outside git, by run id. With one, a run resumes; without one, it is replayed from
  byte 0 and must match its log over the shared part.
- **Another environment.** A replay that does not match exactly is a new run; agreement is judged within seed noise.
- **Log.** `log.jsonl` is committed. Its points are fixed by the harness, the same byte counts for every run: 20 per
  factor of ten, each rung's end among them. Each line holds the cumulative bits and FLOPs at exactly that many bytes,
  so the score over any stretch is a subtraction, and two runs compare point for point.
- **Storage.** The run folders are the only record. Any table or index is generated from them and is not committed.

## Datasets

A dataset file is the exam; a submission cannot change it. The hosts decide which datasets there are.

- **A stream and its rungs.** One file of raw bytes, read from byte 0. Rungs are lengths of it: 1 MB, 10 MB, 100 MB,
  1 GB. The file records, for each rung, the hash of the bytes up to it, so a run is checked against the bytes it
  reads and not against a whole file.
- **enwik9** is the first. enwik8 is its first 100 MB, so it is the 100 MB rung and not a dataset of its own.
- **Collections** (TinyStories, BabyLM) are made into one stream by a recipe the file records: source and version,
  which files, in what order, with what between them. The order is part of the exam: one source after another is a
  shift in the data, interleaved is not, and the two are different datasets.
- **Planned, in this order.** enwik9: markup and language, comparable with compression results. TinyStories: uniform,
  simple text, the stationary case. BabyLM, one source after another: natural language with shifts.
- **Adding a dataset** is the hosts adding one file. Any existing submission can then be run on it, by anyone; each
  such run adds one run folder to that submission. Submissions nobody runs on it have no entry.
- **Untuned and tuned.** A submission's existing config run on a new dataset is reported apart from configs tuned on
  it.
- **Across datasets.** Bits per byte are never averaged across datasets. One ranking per dataset; summaries are
  relative to a reference submission.
- **Every run starts from scratch.** Transfer between datasets is a dataset whose stream is one after another.
- **Other people's numbers.** Published results on these texts that come from several passes, tokens or held-out sets
  are not comparable with a score here.

## Score

- **Score.** Bits per byte over the first N bytes of the stream, N being a rung.
- **Compute.** FLOPs per byte, as a submission reports them: an average, since it may not spend the same on every
  byte. Recorded with every run. There is no budget and no cap.
- **The benchmark is a frontier.** At each rung, every run is a point: FLOPs per byte against bits per byte. The
  frontier is the runs no other run beats on both. Where a table wants single numbers, the frontier is read at round
  levels of compute.
- **Configs.** A submission may have any number, at any size; each is its own point.
- **Seeds.** Any number, from one. Every log is kept: one seed is enough to show a trend along another dimension.
  Where a config has several seeds, its point is their mean, and the number of seeds is shown.
- **Progress.** A run that moves the frontier, by more than the spread between seeds where that is known.
- **Promotion to the next rung.** The runs on or near the frontier, and those that gained most from the rung before.
- **Recorded, not rewarded.** Gain over the parent. Executed-code size: tokens of the submission that ran, over a fixed
  stretch, comments excluded; the tiebreak.

## Publishing

The benchmark page is a static site in another repo. It holds no data: it reads this repo's.

- On every push here, an action reads all run folders and writes one results file per dataset (each run's identity,
  settings and curve), and publishes them as this repo's own static pages. They are generated, not committed to the
  working branch.
- The page fetches those files when it is opened, so new runs appear without the site being rebuilt.
- This needs this repo to be public. A browser cannot list folders or read many files from a repo, which is why the
  page reads generated files and not the run folders themselves.

## Checks

A submission is checked before any scored run, on a short stretch of the real dataset with the real config (the gate).

- **Causality** needs no check: it holds by how the loop is built. The harness copies each prediction when it is made
  and only then gives the byte.
- **Determinism.** The harness seeds the run and asks PyTorch for deterministic operations; a submission does not seed
  itself.
  - In the gate: the stretch is run twice from scratch, and the two logs must be the same, exactly.
  - Later: a replay of a run, in the same environment, must match its log over the part they share.
- **Exact resume.** Stopping and continuing gives the log of a run that never stopped.

A failed check stops the run with a status that says which.

## Build order

1. The dataset file for enwik9: its rungs and their hashes.
2. The loop, scoring and the log at fixed points.
3. Loading a submission, run identity, run folders.
4. First submissions, ported from `main` and made self-contained.
5. The checks: determinism in the gate, and a replay against a run's log.
6. Reports: the frontier per dataset and rung, promotion, lineage; the results files and the action that publishes
   them.
7. Checkpoint cache, resume and replay.
8. Executed-code size; then the standalone script of a run (the code that ran, in one file, verified by matching the
   run's log).

## Open decisions

- **Whether the harness counts FLOPs** on a stretch of each run and requires the reported figure to agree. It
  would allow only PyTorch in a submission, count with compiled code switched off, and need a fast path (a fused or
  compiled kernel) to give the same predictions as the plain one.
- **Which runs' logs are committed** when a sweep makes many.
