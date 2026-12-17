# Stream-learning harness: spec

A harness for research on online learning rules. Each idea is one self-contained submission. A submission is scored
by reading a byte stream once, predicting each byte before learning from it. The harness does the scoring; a submission
reports its own cost, in FLOPs.

Status: steps 1 to 3 and 7 of the build order are built, and the first submission (`transformer-pretrain`). The
previous code is at `PatrickHua/online-rnn-bench`.

## Layout

```
harness/                    the loop, scoring, run folders, checkpoints, reports; versioned (`harness.VERSION`)
datasets/                   what a run is scored on, one file each
  enwik9.yaml               the stream (name, source, how it is put together), its rungs, each with the hash of
                            the bytes up to it, and reference scores from outside the runs
submissions/
  <name>/                   any name not already taken
    algorithm.py            the idea: implements the API, complete in itself
    idea.md                 hypothesis, parent submission, outcome
    configs/<name>.yaml     hyperparameters only
    runs/<dataset>-<config>-s<seed>-<first 8 of the identity>/
      run.yaml              the recipe: identity, submission hash, config, dataset, seed, harness version, cost;
                            written once, at the run's first start
      log.jsonl             what happened: the score lines, where they were made, the checkpoints; only added to
data/<dataset>              the streams; not in git
ckpts/<identity>-<bytes>.pt checkpoints; not in git
```

A run is **submission × config × dataset × seed**, started with

    python -m harness.run submissions/<name> <config> <dataset> --end 1e6 [--seed 0] [--device cuda] [--replay]

## Submission rules

1. **API.** The harness builds the algorithm as `Algorithm(device, **config)`. Then, for every byte of the stream, it
   calls `predict()`, which returns a score for each of the 256 values the next byte may take, and `learn(byte)`,
   which gives the byte that came. Also `cost()`, the submission's own estimate of its FLOPs per byte. A submission
   may also have `state_dict()` / `load_state_dict()`; with them its runs are checkpointed, without them a run is
   carried on by running it again from byte 0. The harness calls nothing else.
2. **A byte at a time.** A byte is given only after its prediction is in, so no prediction can use the byte it is
   scored on. When a submission changes its weights (every byte, every 64) is its own business.
3. **Bytes out, whatever is inside.** A submission may work in tokens, as long as it turns its prediction into one
   over the next byte; that work counts in its FLOPs. A vocabulary is fixed without any data (bytes,
   characters) or learned during the run from the bytes already seen. Nothing built from data outside the run is
   allowed: not a vocabulary made from the dataset beforehand, and not one made from other text (GPT-2's, tiktoken's).

   **Or tokens out.** A submission may instead predict tokens of its own and be given tokens: the same two calls,
   with the bytes as the first 256 tokens (a submission in bytes is one that makes no others). It declares
   `vocabulary`, a whole number, the most tokens it will ever have; `predict()` then returns a score for each of
   them, and `learn(token)` is given the token that came. Tokens 0 to 255 are the single bytes, always, and at first
   there are no others. `learn` may return changes to the rest, a list of `(token, bytes)`: from the next token on
   that token stands for those bytes (2 to 64 of them, which no other token stands for), whatever it stood for
   before; `(token, None)`: for nothing. So the vocabulary is learned during the run, from tokens that have passed.
   The harness keeps the list and finds the token that comes, the longest one the bytes ahead start with: the
   looking ahead is the harness's, never the submission's, and a token is given only after its prediction is in. A
   score counts among the tokens there are; the bits are -log2 of the probability given to each token that came,
   and their total is the length of a code for the bytes, as with bytes, so the two kinds of run are compared in
   bits per byte. A token does not run over a log point or the end of a block of 1024 bytes. A submission that
   declares no vocabulary works in bytes, and nothing changes for it.
4. **The harness places the run.** It names one device. Bytes arrive on it and predictions come back on it.
5. **One process, one stream.** A run is a single process reading a single stream in order. There is no data-parallel
   training (DDP): there is no batch to split. A submission may use more devices inside its one process, once the
   harness can name several; it may not start processes of its own.
6. **Self-contained.** A submission imports PyTorch and a few standard modules that only compute (`math`, `random`,
   `typing`, `dataclasses`, `collections`, ...), and nothing else: not the harness, not another submission, no other
   package, and nothing that reads files, reaches the network or starts processes; nor may it call `open`, `eval`
   and the like, or `torch.load`, `torch.hub` and the like. So it cannot read the stream it is scored on, or bring
   in anything made beforehand, except what is written in the file itself. This is held twice: what is written is
   checked before it runs, and while a submission's code runs the harness refuses the actions themselves (opening
   the data, the checkpoints or anything in the repo; the network; starting a process), however they are written.
   So `torch.compile` does not work in a submission. There is no shared library of nets or optimisers. A submission
   is known by the hash of `algorithm.py`.
7. **Fork, don't edit.** `algorithm.py` is frozen at its first run. Different code is a new submission, copied from its
   parent and naming it in `idea.md`. The diff from the parent is the idea.
8. **Code or config.** Different numbers (size, learning rate, a choice between options the file already has) are a
   config. Different code is a fork.
9. **Append-only.** Configs and runs are added, never changed once a run uses them.
10. **Nothing depends on the end.** No setting may use the total length of a run, so a run's first N bytes are the same
   however long it goes on.

## Runs

- **A run is a recipe applied to a stream from its first byte.** The recipe is the submission's code, the config's
  values, the dataset, the seed and the harness version; `run.yaml` holds it and is written once. The run's identity
  is the hash of the recipe. Where the run stops, where it is made and in how many sittings are not part of it.
- **The same recipe is the same run.** Run again or further, by anyone, anywhere, it is carried on in the same
  folder; its scores at earlier points do not change. No clean-commit rule.
- **Anything else is another run.** *Planned:* a run may start from a checkpoint of another (`parent`: that run and
  the byte), with another config, seed, dataset, or another submission's code if that can load the state. The parent
  is then part of its recipe. Only runs without a parent are ranked; the others are shown as branches.
- **The bytes are checked** on every start: the stream's hash up to the first rung that covers the run must be the
  one in the dataset file.
- **Deterministic.** The same recipe in the same environment gives the same log, exactly. In another environment
  (another machine, CPU or GPU, another number of threads) the numbers differ in their last digits and drift apart
  as the run learns, by about as much as with another seed.
- **Log.** `log.jsonl` is committed and only ever added to. Five kinds of line:
  - *score*: `{"bytes", "bits", "flops"}`, the cumulative bits and FLOPs at exactly that many bytes. The points are
    fixed by the harness, the same for every run: 20 per factor of ten, each rung's end among them. So the score
    over any stretch is a subtraction, and two runs compare point for point.
  - *env*: where the lines after it were made (Python, PyTorch, device, threads). At the start, and wherever it
    changes.
  - *counted*: the FLOPs the harness counted over one block (see Score).
  - *ckpt*: a checkpoint was written: the bytes it stands at and the hash of its file.
  - *diverged*: the run ended here: the bytes it scored before one whose code length was not a finite number.
- **Checkpoints are a cache**, outside git, always at a multiple of 1024 bytes: at the end of a sitting, at each rung
  (kept), and every 30 minutes on the way (replaced by the next). Each holds the submission's state, the bits so far
  and the random number generators, so a run carried on gives the log of one that never stopped. With one, a run is
  carried on from the latest whose file is there; without, or with `--replay`, it is run again from byte 0 and each
  score line must match the log. A file whose hash is not the one in the log is refused, and it is read as data only
  (`weights_only`), since it may come from elsewhere.
- **Checkpoints elsewhere.** With `--push <repo>` the checkpoints at the end of a sitting and at rungs are sent to a
  Hugging Face model repo, in the background; a send that fails is reported and the run goes on. Once one has
  arrived, a second ckpt line gives its `url`. Anyone sends to a repo of their own: there is no shared store, and
  none is needed, since the hash in the log is what a file from anywhere is checked against. With `--pull` a
  checkpoint missing from the folder is fetched from the address in the log. The token is the Hugging Face library's
  own (`HF_TOKEN`, or a saved login) and is in no file of this repo.
- **Another environment.** A replay elsewhere is the same run; it need not match exactly, and agreement is judged
  within seed noise. The env lines say which part of a log came from where.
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
- **Generated datasets** (streams made up by a generator, whose true probabilities are known) are set aside on the
  branch `generated-datasets`.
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
- **Reference scores.** A dataset file may list numbers from outside the run folders, under `references:`, each with
  what it is and where it is from. They are shown beside the points of a rung, for scale; none is a point and none is
  ranked. There are four kinds. *Measured*: a standard compressor run here on the rung's bytes alone
  (`python -m harness.reference <dataset>`); it reads once and has nothing from outside, so it is within the rules.
  *Compressor*: a published compressed size (the Large Text Compression Benchmark's, for enwik9). It is scored as a
  run is, bits over the first N bytes from nothing. A program that brings knowledge from before does not count and is
  not listed: a dictionary, weights trained beforehand, anything made for the file. One that reads the file itself
  before coding it may be listed, and its entry says so. *Offline*: a number that is not comparable, listed and not
  drawn. *Human*: what a person needs, in bits per byte and in FLOPs per byte, both known only within a range; the
  entry holds the arithmetic, and is at the rung its figures are for. A compressor's work is mostly not floating
  point, so it has no FLOPs per byte in a run's sense. Where its entry has a figure it is an estimate, a low and a
  high one, in machine operations worked out from its time (or, for one that is a neural net, from its size and
  its passes), with the arithmetic in the dataset file. It is there to say how many powers of ten away the thing
  is, and no more. On the plot a compressor is a line across; with the compute axis run out to the references it
  is a bar at its place, from the low figure to the high one.

## Score

- **Score.** Bits per byte over the first N bytes of the stream, N being a rung.
- **Compute.** FLOPs per byte, as a submission reports them: an average, since it may not spend the same on every
  byte. Recorded with every run. There is no budget and no cap.
- **The report can be checked**, now and then, not in every run. With `--count_flops` the harness counts the FLOPs
  of a sample of a run's blocks: 16 blocks of 1024 bytes in every factor of ten of the stream, the first ten all of
  them, the rest at places chosen at random that the submission cannot know. It counts every operation PyTorch
  carries out in `predict()` and `learn()`, the backward pass included: 2 per multiplication and addition of a
  matrix product or of attention, 1 per element for other arithmetic, nothing for views. Each counted block is a
  `counted` line in the log, so the count can be held against the report by anyone; a run whose count is more than
  1.5 times its report is stopped. The report is an average over a run, so a run is held to it from its first
  megabyte on and not before: it may cost more at its start than later. A submission's author checks a short run;
  where the cost repeats every so many bytes, a stretch covering a few rounds settles it. Counting changes no
  number of a run, and makes a counted block several times slower.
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

A submission is checked before any scored run, on a short stretch of the real dataset with the real config (the gate):
`python -m harness.check submissions/<name> <config> <dataset>`. It runs the first 100 kB four times, on copies of
the submission, so it leaves no run behind, and says for each check whether it passed: the run gets to the end;
determinism; exact resume; the FLOPs counted against those reported.

- **Causality** needs no check: it holds by how the loop is built. The harness copies each prediction when it is made
  and only then gives the byte.
- **Determinism.** The harness seeds the run (`torch`, `random`), asks PyTorch for deterministic operations and gives
  it one CPU thread (with more, results differ in their last digits from one thread count to another); a submission
  does not seed itself.
  - In the gate: the stretch is run twice from scratch, and the two logs must be the same, exactly.
  - Later: a replay of a run, in the same environment, must match its log over the part they share.
- **Exact resume.** Stopping and continuing gives the log of a run that never stopped. In the gate: the stretch is
  run in two sittings, stopped half way, and its log must be that of the run that never stopped. A submission
  without `state_dict` has nothing to check here.
- **FLOPs.** In the gate: the stretch is run with FLOPs counted (see Score). The log must be unchanged, and the
  count no more than 1.5 times the report. The count is always made on the CPU: a submission may record its steps on
  a GPU and play them back (a CUDA graph), and the counter does not see inside a recording. When the gate is on a
  GPU the counted run is therefore another machine's arithmetic, so its log is not held against the first run's, and
  it is over a shorter stretch.
- **Divergence.** A byte given a code length that is infinite or not a number ends the run: the total could never
  be finite again. The log points before that byte are written, then a `diverged` line; no checkpoint is kept of
  the block it happened in. The run is not started again, since the same recipe would do the same: another config
  or seed is another run. In a report it is listed as diverged and has points only at the rungs it reached.

A failed check stops the run with a status that says which.

## Build order

1. The dataset file for enwik9: its rungs and their hashes. *Done; BabyLM 2026 Strict as well.*
2. The loop, scoring and the log at fixed points. *Done.*
3. Loading a submission, run identity, run folders. *Done.*
4. First submissions. *`transformer-pretrain`, the baseline, is written; those from `main` are still to port.*
5. The checks: determinism in the gate, and a replay against a run's log. *The gate is done
   (`python -m harness.check`).*
6. Reports: the frontier per dataset and rung, promotion, lineage; the results files and the action that publishes
   them. *The frontier and the results files are done (`python -m harness.report`).*
7. Checkpoint cache, resume and replay. *Done.*
8. Executed-code size; then the standalone script of a run (the code that ran, in one file, verified by matching the
   run's log).

## Open decisions

- **Which runs' logs are committed** when a sweep makes many.
- **A run to a length that is not a log point** has no line at its end.
- **Runs made before checkpoints at rungs were kept** (the first four) have only their last.
