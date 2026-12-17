# rnn-eprop-stack-wire

**Parent:** `rnn-eprop-stack-skip` (itself `rnn-eprop-stack-decay` with two switches). The same net, rule and
falling rate; with `local` and `local_below` at 0 it is the parent to the bit, and with the parent's switches
off too it is `rnn-eprop-stack-decay` to the bit.

**Idea.** Every net here so far is wired at random: a unit reads 32 or 64 units of its own layer and as many of
the layer below, drawn uniformly, fixed from the start. A cortex is not wired so. About four fifths of its
connections are local and one fifth long (Markov et al. 2013; Horvát et al. 2016, doi 10.1371/journal.pbio.1002512:
the chance of a connection falls off exponentially with distance), which gives a small-world graph: near
neighbours and a few shortcuts (Watts and Strogatz 1998). So: the units of each layer stand on a ring, the layers
one above the other, and a share `local` of the units a unit reads in its own layer are its nearest neighbours,
a share `local_below` of those it reads below are the units under it; the rest are drawn at random as before.
The number a unit reads does not change, nor the cost.

**What is known** (read 16 Dec 2026, from the papers):

- Nobody has tested the wiring under e-prop or SnAp: there the mask is uniform at random and fixed (Menick et
  al., arXiv 2006.07232), or rewired as it learns (Bellec et al. 2020, DEEP R).
- Trained recurrent nets, backprop through time: a local mask on a sheet is as good as or slightly better than
  a random one of the same in-degree; mixing local and random edges at a fixed count made no significant
  difference early and gave pure local a slight edge later (Khona et al., arXiv 2207.03523). Banded LSTMs on
  Penn Treebank match dense ones with 50 times fewer recurrent weights, with no random mask to compare (arXiv
  1905.12340).
- Trained feed-forward nets wired as random graphs: Watts-Strogatz graphs are best, with three quarters of the
  edges rewired; the pure lattice is always the worst of its family (Xie et al., arXiv 1904.01569). Over 3942
  graphs at equal FLOPs the best have a clustering of 0.43 to 0.50 and a path length of about 2, and a macaque
  cortex graph falls inside that range; the gain over a complete graph is about 1% of accuracy (You et al.,
  arXiv 2007.06559).
- Reservoirs (untrained recurrent nets): mostly nothing. Small-world wiring gave no better reservoirs (Dale et
  al. 2021, doi 10.1007/s11047-020-09823-1); a random asymmetric one beat every structured one (arXiv
  2410.00584).

**Hypothesis.** A small effect, 0.01 to 0.02 bits a byte either way, with the lattice (share 1) the worst: every
unit reads the byte and is read by the scores directly, so a long path through the layer costs less here than in
a reservoir, but a layer of near neighbours only mixes what is under it. If a part-local wiring wins, it says
the random draw wastes reads; if nothing moves, the wiring is not where the score is.

**Control.** `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m`: 4 layers of 1024, each unit reading 64 of its own
layer and 64 below, at random; lr 3e-4 falling with decay 1e6; 9.3 M FLOPs a byte. Enwik9: 2.347 at 3.16 MB,
2.168 at 10 MB, 1.964 at 100 MB. The four configs are the same net with a share of 0.25, 0.5, 0.8 and 1 in both places, at the same FLOPs. Seeds move a score by about
0.002 here, so a difference under 0.01 needs a second seed.

**Checked.** With both shares 0 the scores over 2000 bytes are those of `rnn-eprop-stack-decay` (switches off)
and of `rnn-eprop-stack-skip` (switches on) to the bit. The wiring: every unit reads the asked number of
different units, the near ones within half that number of places, its own place among those below and not among
those of its own layer; the rest lie a quarter of the ring away on average, as a uniform draw does. One byte's
gradient in every weight agrees with autograd to 2e-16 for three local wirings. `harness.check` passes on CPU
and GPU.

**Outcome** (17 Dec 2026, enwik9, seed 0, 9.3 M FLOPs a byte, bits a byte). No gain from local wiring, and a loss
once most reads are local. Every run was stopped at its verdict.

| Share of reads that are neighbours | 3.16 MB | 10 MB | 20 MB | 32 MB | Verdict |
|---|---|---|---|---|---|
| 0 (random, the control) | 2.347 | 2.168 | 2.094 | 2.056 | |
| a quarter | 2.340 | 2.164 | 2.090 | | level, stopped at 28 MB |
| half | 2.342 | 2.170 | 2.097 | 2.060 | level, stopped at 35 MB |
| four fifths | 2.369 | 2.194 | | | lose by 0.026, stopped at 10 MB |
| all (the lattice) | 2.415 | 2.231 | | | lose by 0.063, stopped at 10 MB |

The hypothesis held in its direction (the lattice is the worst) and missed in its size: a cortex's four fifths
local is already behind here. Up to half the reads can be neighbours at no cost, which would matter only if
local reads were cheaper to compute; in this code they are not. One seed each: the two level rows differ from
the control by under the threshold. Not tried: local wiring with more units than 1024 a layer, where a random
read is a smaller sample of the layer.
