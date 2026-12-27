# Ideas







## In general
1. we want methods that are principled. no replay method is more principled then with replay
2. we would like to have more data efficiency by using more compute per token. Methods that we haven't tried are scaling up the recurrent net layers. Looped networks (as an implicit cot)... If you were to try this, make sure you are up to date with current literatures.
3. no need to explore the overexplored directions such as transformer or replay
4. In principle, we can consider 1. better learning rule 2. sample efficient optimizer 3. scalable neural arch 4. scaling up.
5. You don't need both datasets for both experiments. I would prioritize the enwik9 then babylm. Run babyLM only when we confirmed the gain on enwik and run it as confirmation.
6. If you want to execuate an idea, make sure you have enough research around that -- prior works, papers, code. Make sure you are not executing from memory if it is an established method.
7. Commit and push both the submission and the github page once an idea is verified.
8. Check once in a while to see if there's room for infra improvement.
9. If a change is shown promising, try to upgrade all future experiments as well.


## Scale things up
Right now the per step gpu memory is low. We need to figure out a way to scale things up which includes -- depth (stacking more layers) -- width (adding more dimensions) -- loops (more iterations per token)

Another direction is to see if initial sparse connections affect things. What type of random graph affect scores. For this we need to think about how the human brain connects. Does it connect locally? globally? a bit of both?

Keep in mind that the human / animal brains have billions to trillions of neurons while our largest recurrent model uses 4096 units.

If you met undesired results, before giving up, check the details such as lr, or add thing to stablize such as skip connections or layer norm. The devil is in the details.

How the neurons connect in the brain? Perhaps some inspiration can be found over there given that we are using a biologically plausible algorithm.




## Other related works (that I don't have time to read but you should)

Streaming Recurrent Memory (https://arxiv.org/html/2610.34833v1)
Immediate Derivatives Suffice for Online Recurrent
Adaptation (https://arxiv.org/pdf/2603.28750)
Continual Learning from the Perspective of Compression


## Staleness
RTRL-type of method can has issue such as stale weights or hidden state. We want to take a gradient step to find the optimal theta that would minimize the current sequences always. but each time we take a step it changes the theta -- the sensitivity matrix is slightly in consistent now and the hidden state is stale as well. Is this a big issue and how to solve that?












What has been tried and what has not, kept so that the search stays wide. An idea becomes a submission
(`submissions/<name>/`, see SPEC.md); its `idea.md` holds the detail and the outcome, and this file only one line
and a state. Add to it freely; when an idea is tried, move it up and say in a few words how it went.

States: **works** (on the frontier somewhere), **mixed**, **behind** (tried, worse than what it was tried against),
**open** (not tried).

## Tried

| Idea | Submission | State | In a few words |
|---|---|---|---|
| Transformer, backprop on a window | `transformer-pretrain`, `-window` | works | best score a byte; dearest |
| Transformer on tokens or chunks | `transformer-tokens`, `-chunks` | behind | 0.6 bits behind the plain one |
| Recurrent net, backprop through a short past | `rnn-bptt` | mixed | small nets only |
| A small dense LSTM stack, exact backprop through windows of 10 bytes | `rnn-bptt-lstm` | works | 100 MB: 1.748 at 5.75 M FLOPs (e-prop 2.023), 1.839 at 1.8 M, 1.911 at 1.1 M |
| Its weights as a slow part and a fast decaying part, the fast rate learned | `rnn-bptt-lstm-fast` | works | 100 MB: 1.674 at 6.8 M FLOPs (best in the repo), 1.728 at 1.8 M (3 seeds); parent 1.748 and 1.839 |
| The same net made not to depend on the size of its weights (normalised parts, bounded cell, dense layers) | `rnn-bptt-lstm-norm` | works | 100 MB, bytes: 1.669 at 2.0 M FLOPs, 1.543 at 6.7 M, 1.496 at 12.7 M (parent 1.728, 1.667, broken); width pays 0.07 to 0.12 an e-fold of FLOPs |
| Beside that net, the byte that followed the last 4 to 32 bytes the last time (one byte a context, fixed memory), added to the scores with a trust learned by the net's gradient; built after measuring that the net keeps no text (0.07 to 0.11 bits of headroom at 100 MB) | `rnn-bptt-lstm-match` | works | 100 MB bytes: 1.570 / 1.522 / 1.481 at 90 / 128 / 180 cells against 1.669 / 1.596 / 1.543; babylm 1.062 against 1.111; 420 FLOPs a byte more; rests on memory the axis does not charge |
| A fixed random sparse mask on its weights, wider at the same FLOPs | (dev, THEORY 25 of the author's notes) | does not work | on the dense net's FLOPs line at 10 MB: readout and tables grow with the cells |
| A second LSTM stack on a slower clock beside it | (dev, in `rnn-bptt-lstm-norm`'s idea.md) | does not work | 1.950 to 1.961 against 1.958 at 5 MB, four periods |
| Recurrent net, e-prop, wide and sparse | `rnn-eprop` | works | cheapest a byte; to 32768 units |
| SnAp-2 on the same net | `rnn-snap` | mixed | a little better than e-prop at one size, far slower |
| E-prop's step recorded as CUDA graphs | `rnn-eprop-fast` | mixed | 1.3 times as fast at 4096 units, nothing at 16384 |
| Several learning rates, Bayesian weights | `rnn-eprop-mix` | mixed | beats its best member, not a wider net |
| E-prop on tokens it makes itself, online | `rnn-eprop-vocab`, `-fast` | works | 4k: half the time, 0.04-0.08 better |
| Scores that know the longest-match cut: tokens that cannot come next are ruled out | `rnn-eprop-vocab-cut` | works | 0.045 under the parent at 10 MB, 0.023 at 100 MB, 0.018 on babylm, same FLOPs; helps the LSTM and the transformer too |
| The three learners on the same tokens | `rnn-bptt-lstm-vocab`, `transformer-window-vocab`, `rnn-eprop-vocab-cut` | works | at 2 M FLOPs, 100 MB: LSTM 1.706, transformer 2.038, e-prop 2.090; babylm 1.149, 1.324, 1.372; the LSTM at 12 M: 1.597, babylm 1.095 |
| The LSTM on tokens recorded as CUDA graphs, to make it wide | `rnn-bptt-lstm-vocab-graph` | open | the parent's scores; 100 MB in about 6 hours at 256 cells on a GPU (parent: 53 on a CPU thread); 10 MB: 512 cells 1.724, 1024 cells 1.701 (256: 1.760); running |
| The slow and fast weights on the recorded token LSTM, a table row's fast part decayed by the changes since its last step | `rnn-bptt-lstm-vocab-graph-fast` | works | 100 MB at 256 cells: 1.516 (rate fixed) and 1.526 (learned) at 13 M FLOPs, parent 1.597: best in the repo; wider needs clipping |
| The gradient held to 5 times its usual length, against the wide LSTM's late breakdown (an exploded gradient, by the checkpoints) | `rnn-bptt-lstm-vocab-graph-clip` | open | started 19 Dec; parent: 1024 cells break near 30 MB, 512 near 90 MB at 1e-3 |
| Windows that overlap: a change every `stride` tokens, credit `horizon` back, each loss counted once | `rnn-bptt-lstm-vocab-graph-overlap` | works | 256 cells at 100 MB: window 20 without overlap 1.554, window 10 1.595, at fewer FLOPs; window 40 ahead of 20 from 50 MB; the overlap itself adds only early |
| The multiplicative LSTM (Krause et al. 2016) on the token LSTM: the token's row scales what a layer hears of itself, through one more n by n matrix | `rnn-bptt-lstm-vocab-graph-mult`, `-mult-wm` | level | unstable as built (its matrix stepped at the full rate); with the matrix still or slowed, sound and within 0.005 of the control at 10 MB |
| A skip round each layer of the token LSTM (the residual connections of Wu et al. 2016), for stacks deeper than 6 | `rnn-bptt-lstm-vocab-graph-skip` | level | 256 cells: a sooner start (0.01 at 6 layers, 0.06 at 12 at 3 MB) that is going by 10 MB; 6 layers of 512 running |
| Loops on the token LSTM: the upper layers tied, one layer gone round several times a token | `rnn-bptt-lstm-vocab-graph-loop` | fails rung 1 | 256 cells: ahead of the untied stack to 5 MB (6 layers) or 10 MB (12), then behind and falling; untied 6 layers end 100 MB at 1.438. The same at 768 and 1024 cells (22 Dec): ahead to 3 and 7 MB, then behind; closed |
| The traces with the fast weights | `rnn-bptt-lstm-vocab-graph-trace-fast` | level | 3 layers of 256: 0.005 ahead at 45 MB for 50% more FLOPs, behind a fourth layer: stopped. 6 layers: 1.4291 at 100 MB, 0.009 ahead of its control and 0.003 behind 6 layers of 384 at like FLOPs. The trace alone gained 0.015 at 100 MB on 256 plain cells with a window of 20 (1.5394 against 1.5544) |
| A sparse token LSTM: each cell reads a fixed random few of its layer's inputs, so the net can be wider for the same work | `rnn-bptt-lstm-vocab-graph-sparse` | fails rung 1 | 1024 cells at fan-in 256 is 0.007 behind 4 dense layers of 512 at 10 MB, 2048 at fan-in 128 0.058 behind 3 of 1024; the scores' dense weights bound the saving (60 M of 84 M FLOPs at 2048 cells, fan-in 128); rewiring and other graphs not tried |
| Decoupled weight decay (AdamW) on the token LSTM, against the late breakdown: the weights of a broken run had walked at random to 6 times their size at 10 MB | `rnn-bptt-lstm-vocab-graph-wd` | open | plain 1024 cells at 1e-3 sound past 31.6 MB, where the run without decay broke; costs 0.01 early; on the half rate next |
| A rate that falls as the run goes, lr / sqrt(1 + changes / settle), for a faster start of wide nets | `rnn-bptt-lstm-vocab-graph-sched` | ahead | 3 layers of 1024 at 100 MB: 1.3809 (`s6e4`) and 1.3895 against the half rate's 1.4041, level with 6 layers at half the FLOPs; 6 layers of 768 end at 1.3663 against 1.3814, the best of the line (23 Dec); 6 of 1024 from 2e-3 at 1.3735 against 1.3806; babylm at 3 x 1024 1.0064 against 1.0093 |
| Layer normalization on what goes into the LSTM's gates (Ba et al. 2016), against the breakdown: the weights' size no longer reaches the gates, and their growth works as a falling rate | `rnn-bptt-lstm-vocab-graph-norm` | ahead | with the rate falling from 2e-3, 3 x 1024 ends 100 MB at 1.3681, the best of the line (the same without normalization 1.3895, 6 x 1024 at the half rate 1.3806); 3 x 1024 at 1e-3 ends 100 MB at 1.3883 against the half rate's 1.4041 (the falling rate: 1.3809); plain at 1e-3 sound to 100 MB (1.4633) where the run without broke by 32 MB; at 6 layers behind the half rate so far; slow first MB |
| The normalization's gains started below 1 (Cooijmans et al. 2016: 0.1), against its slow first MB, which grows with depth | `rnn-bptt-lstm-vocab-graph-norm-gain` | early only | gains from 0.1 buy the first 20 MB and nothing after; with the falling rate still ahead of their controls at 45 to 63 MB, but behind `-norm` with the rate falling from 2e-3 |
| Each cell's memory clipped to [-8, 8] (Sak et al. 2014's cell clip), against the late breakdown of wide nets | `rnn-bptt-lstm-vocab-graph-cell` | behind | refuted: plain 1024 cells at 1e-3 broke at 20 MB with the bound (28 MB without); the memories' growth was a symptom |
| W's gradient whitened by its inputs' second moments (FOOF, Benzing 2022), under Adam | `rnn-bptt-lstm-vocab-graph-foof` | fails rung 1 | 256 cells, 17% more FLOPs: damping 0.1 behind by 0.020 at 7.9 MB and damping 1 by 0.008 at 10 MB, damping 10 level; ahead over the first megabyte only. Shampoo, SOAP and full K-FAC cost about 25 times the parent's work at one token a step |
| Real-time recurrent learning cut down to one trace a weight along its cell's memory (the 1997 LSTM rule), alone or on top of the window's gradient | `rnn-bptt-lstm-vocab-graph-trace` | open | 256 cells at 10 MB: alone 0.011 behind backpropagation and closing; on top of it 0.014 ahead; 1.67 times the FLOPs as written |
| Counts beside the net: how often each token followed the last 1 to 4 tokens, in fixed memory, added to the scores as log(1 + c / a) with weights learned by the net's own gradient; with the fast weights and a window of 20 on the token LSTM | `rnn-bptt-lstm-vocab-counts` | works; rests on memory the FLOPs axis does not charge | 100 MB, 64 cells (2.4 M): plain 1.706, counts 1.581, fast + window 20 1.582, all 1.478; 90 cells (3.5 M) all 1.460; 256 cells (12.1 M) all 1.425; 512 cells at 5e-4 (31 M) all 1.391; 1024 cells counts alone 1.451 (plain 1.500); babylm 64 cells 1.149 -> 1.055; the counts' share shrinks as the net grows |
| The same counts, tokens and fast weights on the normalised LSTM: are the pieces additive, and does the token learner then widen at 1e-3 | `rnn-bptt-lstm-norm-vocab-counts` | works; additive at every width, no breakdown at 1e-3; the counts' share shrinks with width | 100 MB without / with counts: 64 cells (2.4 M) 1.579 / 1.474; 180 (8.2 M) 1.480 / 1.421; 512 (34 M) 1.416 / 1.384; 1024 (102 M) 1.399 / 1.371; babylm 64 cells 1.049 |
| The counts' trust read from the net: an order's trust is its number for the context's size plus G h, the gating net of a mixture of experts, G from 0, exact gradient | `rnn-bptt-lstm-norm-vocab-counts-gate` | works; no memory added, 0.03% more FLOPs | 100 MB, parent -> gate: 64 cells 1.474 -> 1.447; 90 1.455 -> 1.429; 180 1.421 -> 1.398; 256 1.407 -> 1.387; babylm 64 cells 1.049 -> 1.041; 512 1.384 -> 1.371; 1024 (102 M) 1.371 -> 1.352; three seeds at 10 MB within 0.001 |
| The counts on this line's best recipe (normalization, the rate falling from 2e-3), recorded; counts are in the main comparison (23 Dec) | `rnn-bptt-lstm-vocab-graph-norm-counts`, `-fast` | ahead | 3 x 768 at 100 MB (23 Dec): 1.3577 against 1.3791 without counts, same 58.8 M FLOPs, 400 MB of tables uncharged; the lead by width at 100 MB (24 Dec): +0.029 at 512 cells (1.3694), +0.021 at 768, +0.019 at 1024 (1.3491, 92.9 M). The best net without counts, 3 x 2048 at 301.5 M, has 1.3463. Orders 1 to 4: 2 are too few, 6 add 0.003. A sixteenth of the table places fails, a quarter costs 0.010 at 50 MB. Counts beside 1536 and 2048 cells and 6 layers run on |
| A gate on each unit, under e-prop | `rnn-eprop-gate`, `-fast` | works | 1k: 0.08 better at 10 MB, 0.14 at 50; 4k: level |
| Gated layers stacked, the error passed down | `rnn-eprop-stack` | works | 2 layers at 100 MB: 0.046 under one layer |
| A learning rate that falls as it reads | `rnn-eprop-stack-decay` | works | 4 layers at 100 MB: 2.023, constant 2.120 |
| Schedule-Free AdamW: no schedule, the scored point is y | `rnn-eprop-stack-sf` | behind | 0.14 to 0.33 behind at 10 MB |
| The stack's upper layers tied: a looped net | `rnn-eprop-stack-loop` | behind | 0.10 behind the stack at 10 MB |
| A skip round each layer and a norm after it | `rnn-eprop-stack-skip` | works | 4 layers at 100 MB: 2.005, plain 2.023 |
| Units on a ring, part of each unit's reads its neighbours | `rnn-eprop-stack-wire` | behind | level to half local, worse beyond |
| A dial on how much past a weight's trace keeps | `rnn-eprop-stack-trace` | behind | no trace: 0.060 behind at 10 MB |
| No traces at all, the saving spent on wider reads | `rnn-eprop-stack-onestep` | behind | level at 10 MB, falling behind |
| The stack on tokens it makes itself | `rnn-eprop-stack-vocab` | works | 100 MB: 1.890, bytes at its cost 1.983 |
| The stack under truncated BPTT, as a control | `rnn-eprop-stack-bptt` | works | 0.137 ahead of the traces at 10 MB |
| The stack on tokens under truncated BPTT | `rnn-eprop-stack-vocab-bptt` | works | 100 MB: 1.866 at 5.9 M FLOPs, the traces on tokens 1.890 at 7.8 M |
| Skip and norm under truncated BPTT | `rnn-eprop-stack-bptt-skip` | behind | 4 layers: level with plain; 8 layers: 0.007 behind 4 plain ones at 32 MB |
| A memory with frozen random writes and a learned read, under truncated BPTT | `rnn-eprop-stack-bptt-memory` | level | read into the scores only: 0.003 ahead at 10 MB |
| The same memory, read back into the top layer | `rnn-eprop-stack-bptt-memory-feed` | level | 0.008 ahead at 10 MB, no more than calibration gives for nothing |
| One learned scale on the scores, stepped on every byte (forward calibration) | `rnn-eprop-stack-bptt-cal` | open | 0.008 ahead at 10 MB at no cost |
| Forward calibration on the net on tokens | `rnn-eprop-stack-vocab-bptt-cal` | level | 0.003 ahead at 10 MB |
| The optimizer's second moment from the model's own Fisher; no root | `rnn-eprop-stack-fisher` | behind | 0.063 behind at 10 MB; diverges with the root |

## Open: other ways to learn a recurrent net online

- UORO (unbiased, noisy) and exact RTRL at a small size: the two ends of the line e-prop and SnAp-2 sit on. Both
  were in the earlier code.
- A gated cell (GRU, LSTM) under e-prop: e-prop is weakest at remembering far back, which is what gates are for.
- Several steps of the net for each token, as a looped transformer goes round its layers: the recurrent net turns
  over a few times on a token before it predicts, instead of once. More computation a token from the same weights,
  which tokens of several bytes may want. Read on 16 Dec 2026 (papers, and code where given):
  - The input is put in again at every turn; without it a looped net does not train (DEQ, arXiv 1909.01377;
    Yang et al., 2311.12424; TRM, 2510.04871; Schwethelm et al., 2604.21106). Adding it is enough.
  - The gradient goes through every turn of the current step: cutting it to the last turn cost TRM 31 points.
  - 2 to 4 turns; Ouro (2510.25741) was unstable at 8.
  - At equal compute a looped language model loses to an untied stack by 0.03 to 0.12 nats, and wins at equal
    weights (2604.21106, 2602.16490); it wins at equal compute only on reasoning tasks. Graves's adaptive
    computation time (1603.08983) gave no gain on Hutter-prize bytes. So the fair test has three arms: K tied
    turns, K untied layers (equal compute), one layer (equal weights).
  - Nothing found on several turns a step under RTRL or e-prop. Our stack with its layers' weights tied is the
    looped net; each level then still needs its own traces.
- Two recurrent nets, a slow one over a fast one (several timescales).
- A tokenizer that keeps changing: tokens redefined or dropped as the stream changes (the API allows it;
  `rnn-eprop-vocab` stops once its vocabulary is full).
- The learning rate tuned as the run goes (the mixture shows choosing it online works; the token runs show it moves
  the score more than anything else tried).

## Open: other models

- State-space and linear recurrences with a diagonal recurrent part (Mamba-like): there e-prop's trace is exact.
- Fast weights or a Hebbian memory beside a recurrent net: a short memory that needs no gradient through time.
- Context mixing and PPM (cmix, PAQ) as submissions: online learners by design, the strongest known at 1 to 10 MB.
  Today they are only reference scores.
- Nearest earlier contexts looked up in the stream itself (a cache or retrieval model), alone or mixed with a net.
- Shallower and wider transformers at the same cost.

## Open: other ways to learn, whatever the model

- An optimizer that sets its own step, once `rnn-eprop-stack-decay` says what a good schedule is worth. Read from
  the papers and their code on 16 Dec 2026:
  - Schedule-Free AdamW (arXiv 2405.15682): Adam's memory, no horizon. Its gradients are taken at one point (y)
    and its model is another (the average x); online, the scored model is y, so score y. The average is over the
    whole past (weight about 1/t), which may lag on a stream that drifts: try its `r` of 1 or more. Needs warmup;
    its paper moved beta1 to 0.95 to 0.98 where 0.9 blew up. Tried as `rnn-eprop-stack-sf`: behind.
  - Mechanic (arXiv 2306.00144): a learned scale on any base optimizer; the scale can fall as well as rise, and the
    scored model is the trained one. One more copy of the weights.
  - Not Prodigy or D-Adaptation (arXiv 2306.06101, 2301.07733): their step estimate can only grow, and ours must
    fall.
  - For a stream: IDBD (Sutton 1992) and its kin set a step for each weight by a meta-gradient; the streaming-RL
    work (arXiv 2410.14606, current version) bounds each coordinate's step by a leaky maximum of past updates, a
    possible replacement for clipping by the norm.
- Rules with no backward pass (target propagation, forward-forward, predictive coding).
- Several learners or seeds in one process, to fill a GPU a small net leaves idle.
- A shorter window early: more compute where the stream is new. On babylm the 3 x 512 net with a window of 10
  tokens (a change every 10) is ahead of the same net with 20 by 0.20, 0.10 and 0.05 at 0.1, 0.316 and 1 MB, for
  36 M against 32 M FLOPs a byte (24 Dec, `-ponder` controls). Done since (25 Dec): on babylm at 10 MB a window
  of 10 or 5 ends 0.016 ahead, and a window of 20 with a change every 10 tokens 0.023 ahead (1.1787, the best).
  On enwik9 all five (windows 10 and 5, 10 with the rate matched a byte, 20 with a change every 10 or 5) lead
  early and are level by about 10 MB: with a change every 5 the lead is 0.062, 0.038, 0.008 at 1, 3.16, 10 MB,
  and past 5 MB it loses bits to the control. So what is banked is about 0.12 M bits, 0.001 a byte at 100 MB:
  a schedule (short or overlapping early, plain later) can keep that and no more. To do: whether babylm holds
  its gain to 100 MB (queued), and why the frequent changes lose later.

## Open questions

- Why the chunked transformer is far behind the plain one.
- How much of a run's time is the harness's setting for exact repeats (deterministic mode, the cuBLAS workspace):
  measured at 4096 units, about 1.7 times; whether a submission can avoid the slow operations.
- Whether 32768 units need a learning rate of their own (at 100 MB they barely beat 16384).

