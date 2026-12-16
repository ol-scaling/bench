# The ledger

One row per experiment, newest last. The loop reads this before it decides anything and writes to it before it
promotes or stops anything. The rules are in `LADDER.md`; the detail of an idea is in its `idea.md`.

Scores are bits a byte on enwik9 unless said, the experiment's first and the control's second, at the same byte
count. FLOPs are millions a byte. Verdicts: `win` (go up a rung), `level`, `lose` (drop), `running`, `queued`.

## Gated cell (`rnn-eprop-gate`, `rnn-eprop-gate-fast`)

| Date | Experiment | Control | Rung | Result | Verdict | Next |
|---|---|---|---|---|---|---|
| 15 Dec | `g1k-f32`, 2.6 M | `sparse1k`, 2.4 M | 1 | 2.500 / 2.576 | win | rung 2 |
| 15 Dec | `g1k-f32-b2` (gate bias 2) | `g1k-f32` | 1 | 2.551 / 2.500 | lose | dropped |
| 15 Dec | `g1k-f32` | `sparse1k` | 2 | at 50 MB 2.292 / 2.432 | running | to 100 MB; control's lr to be swept |
| 15 Dec | `g1k-f32`, babylm, 10 MB | `sparse1k` | 3 (early) | 1.713 / 1.751 | win at 10 MB | 100 MB after rung 2 |
| 15 Dec | `g4k-f64` (lr 5e-5), 12.2 M | `sparse4k-lr1e-4`, 11.6 M | 1 | 2.547 / 2.392 | lose | stopped at 40 MB |
| 15 Dec | `g4k-f64-lr1e-4` | same | 1 | 2.426 / 2.392 (2 seeds) | lose | redone below: win |
| 15 Dec | `g4k-f64-lr2e-4` | same | 1 | 2.400 / 2.392 (2 seeds) | lose | stopped at 32 MB |
| 15 Dec | `g4k-f128` (lr 5e-5), 15.9 M | same | 1 | 2.451 / 2.392 | lose | redone below: win |
| 15 Dec | `g4k-f32-lr1e-4`, 10.4 M | same | 1 | 2.497 / 2.392 | lose | stopped at 32 MB |
| 15 Dec | `g4k-f16-lr1e-4`, 9.4 M | same | 1 | 2.558 / 2.392 | lose | stopped at 25 MB |
| 15 Dec | `g8k-f64` (lr 5e-5), 24.4 M | no 8k control at 10 MB yet | 1 | 2.494 | lose (worse than 4k control) | stopped |
| 15 Dec | `g8k-f64-lr1e-4`, 24.4 M (HAIC) | same | 1 | 2.414 | lose (worse than 4k control) | stopped |
| 15 Dec | `g16k-f64`, 48.8 M (node14) | `sparse16k` | 1 | at 7 MB 2.720 | running | judge at 10 MB |

Rung 1 redone, 15 Dec, after the ladder changed to judge the projected gap against the 100 MB control (`sparse4k`,
lr 5e-5; `sparse8k` for 8192 units). The rows above keep the old verdicts, by score at 10 MB against `sparse4k-lr1e-4`.

| Experiment | Gap at 3.16 MB | Gap at 10 MB | Projected at 100 MB | Verdict | Seen later |
|---|---|---|---|---|---|
| `g4k-f64-lr1e-4` | -0.003 | -0.013 | -0.033 | win, on rung 2 | -0.005 at 32 MB |
| `g4k-f128` | +0.061 | +0.012 | -0.088 | win, on rung 2 | -0.023 at 32 MB |
| `g4k-f64` | +0.165 | +0.108 | -0.005 | level, stopped | +0.058 at 32 MB |
| `g4k-f64-lr2e-4` | -0.093 | -0.039 | +0.069 | lose, stopped | +0.023 at 32 MB |
| `g4k-f32-lr1e-4` | +0.077 | +0.059 | +0.021 | lose, stopped | +0.042 at 32 MB |
| `g4k-f16-lr1e-4` | +0.142 | +0.119 | +0.074 | lose, stopped | |
| `g8k-f64-lr1e-4`, against `sparse8k` | +0.011 | +0.032 | +0.074 | lose, stopped | |

So the two runs left going are no longer an exception: they pass rung 1 by the new rule, and the five stopped ones
fail it by both rules. The projection overshot for both that passed (seen at 32 MB: about a quarter of the way).

What the 1024-unit win rests on: one control config whose learning rate was never swept. Running since 15 Dec, all
at rung 1: `sparse1k` at lr 1e-4 and 6e-4, the gated net at the same two, and seeds 0 to 2 of the control at
lr 3e-4. The win stands only if the best gated config beats the best control config by more than the threshold.

## Token net (`rnn-eprop-vocab-fast`), 4096 units unless said

| Date | Experiment | Control | Rung | Result | Verdict | Next |
|---|---|---|---|---|---|---|
| 14 Dec | tokens, `v4k-4k-lr2e-4`, 7.3 M | bytes, `sparse4k-lr1e-4`, 11.6 M | 1 | 2.316 / 2.392 | win | rung 2 |
| 14 Dec | tokens, `v4k-4k-lr1e-4` | bytes, `sparse4k` | 2 | 2.099 / 2.174 | win | rungs 3, 4 |
| 14 Dec | the same, babylm | the same | 3 | 1.398 / 1.439 | win | |
| 15 Dec | `v4k-4k-lr1e-4`, 1 GB | none at 1 GB yet (byte net at 708 MB) | 4 | 1.710 | done | compare when the byte net ends |
| 15 Dec | 128 kept rows, 8.0 M | 32 rows, 7.3 M | 2 | 2.080 / 2.099 | win | |
| 15 Dec | 512 kept rows, 10.8 M | 32 rows, 7.3 M | 2 | 2.059 / 2.099 | win, at 1.5 times the FLOPs | rungs 3, 4 running |
| 15 Dec | 512 kept rows, babylm | 32 rows | 3 | 1.371 / 1.398 | win | whole of babylm running |
| 15 Dec | 2048 kept rows, 22.1 M | 512 rows, 10.8 M | 2 | 2.043 / 2.059 | 0.016 better at twice the FLOPs | not promoted |
| 15 Dec | 8192 units, 512 rows, 22.0 M | 4096 units, 512 rows | 2 | at 79 MB 2.084 / 2.081 | level, twice the FLOPs | stopped |
| 15 Dec | 16384 units, 512 rows, 41.3 M | the same | 2 | at 45 MB 2.136 / 2.145, gap shrinking | lose | stopped |
| 14 Dec | 16384 units, 32 rows, 27.2 M | 4096 units, 32 rows | 2 | 2.110 / 2.099 | lose | |
| 14 Dec | 16384-token vocabulary | 4096 tokens | 3 | babylm 1.415 / 1.397 | lose | |

Standing: the token net does not gain from width, with 32 kept rows or with 512. Kept rows help up to 512; from 512
to 2048 they buy 0.016 for twice the FLOPs, and there is no control at 22 M FLOPs to say whether that is worth it.

## Byte net (`rnn-eprop`, `rnn-eprop-fast`): long runs still going

| Date | Experiment | Rung | Result | Next |
|---|---|---|---|---|
| 15 Dec | `sparse4k`, enwik9 to 1 GB | 4 | at 708 MB 1.798 | ends about 16 Dec |
| 15 Dec | `sparse4k`, the whole of babylm | 4 | at 447 MB 1.796 | ends about 16 Dec |

## Closed

Transformers (`transformer-pretrain`, `-window`, `-chunks`): prior art, measured, no more runs (user, 15 Dec). Best
finished at 100 MB: `transformer-pretrain` `l10w640`, 1.678 enwik9, 1.101 babylm.
