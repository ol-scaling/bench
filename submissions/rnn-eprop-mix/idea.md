# rnn-eprop-mix

**Parent:** rnn-eprop.

**Idea.** Several of the parent's nets in one run, each learning alone at its own learning rate, and one prediction
mixed from theirs. A member's weight in the mix is how well it has predicted so far (Bayes' rule, a multiplication
a byte, nothing to tune), with a small share of every weight spread back over all members after each byte (fixed
share), so that the mix can leave a member that led early for one that leads later. The members are held stacked
and moved by the same steps of arithmetic, so on a GPU that one net leaves mostly idle, four take about the time of
one.

A stream is read once, so a learning rate cannot be tried and then chosen. This carries the candidates along and
leans on whichever is doing best now. It pays the FLOPs of all of them.

**Hypothesis.** Mixed by Bayes' rule the stream costs at most log2(members) bits more than its best member alone, so
`sparse1k-x4` should be no worse than the best of its four learning rates, and better if the best one changes on the
way: a high rate early, a lower one later. Whether that is worth four times the FLOPs is the question: the parent's
`sparse4k` costs about eight times `sparse1k` and gains 0.2 bits per byte at 100 MB.

**Controls.** Each member alone: `sparse1k-lr1e-4`, `sparse1k-lr1e-3`, `sparse1k-lr3e-3` (a mix of one, which is the
parent to the last digit: checked on 4 kB), and the parent's own `sparse1k` for 3e-4. The plain average of the four:
`sparse1k-x4-avg` (share 1, every member weighted the same at every byte).

**Outcome.** One seed, on a CPU (13 Dec 2026). Bits a byte, enwik9 / babylm:

| | 1 MB | 2.5 MB | 5 MB | 10 MB |
|---|---|---|---|---|
| `sparse1k-x4` (the mixture) | 2.711 / 1.881 | 2.647 / 1.812 | 2.584 / 1.773 | 2.514 / 1.705 |
| `sparse1k-x4-avg` (plain average) | 2.759 / 1.945 | 2.705 / 1.878 | 2.642 / 1.833 | 2.573 / 1.760 |
| `rnn-eprop` sparse1k (3e-4, the best member) | 2.786 / 1.929 | 2.704 / 1.851 | 2.641 / 1.811 | 2.576 / 1.751 |
| `sparse1k-lr1e-4` | 3.033 / 2.073 | 2.882 / 1.939 | 2.772 / 1.874 | 2.659 / 1.781 |
| `sparse1k-lr1e-3` | 2.927 / 2.097 | 2.955 / 2.083 | 2.954 / 2.063 | 2.959 / 2.041 |
| `sparse1k-lr3e-3` | 4.936 / 3.735 | 5.403 / 3.969 | 5.584 / 4.051 | 5.697 / 4.016 |

The mixture is ahead of its best member at every point: by 0.06 bits on enwik9 and 0.05 on babylm at 10 MB. The
plain average only ties the best member, since two of the four are poor (1e-3 stops improving, 3e-3 diverges); the
weights are what leave them out. But it costs four nets: `rnn-eprop` at 4096 units, about the same FLOPs a byte,
is at 2.439 / 1.649 at 10 MB, 0.14 and 0.10 bits better than its 1024. So the mixture spares the choice of a
learning rate; as a use of compute it loses to a wider net.
