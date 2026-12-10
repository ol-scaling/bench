"""Gradient quality: how close each rule's gradient is to RTRL's, on a net small enough for RTRL.

    python quality.py                                                     # the defaults below
    python quality.py net='{name: rnn, hidden: 32, cell: tanh}' end=2e4 lr=3e-4
    python quality.py net.hidden=64                                       # the default net, larger
    python quality.py rules.bptt64='{name: bptt, T: 64}' rules.uoro=null   # add a rule, drop one

One RTRL learner reads the stream and trains on it, an update per byte. Every rule follows it: before each update it
is given the learner's weights, it predicts the same byte from its own carried state and computes its gradient for
the recurrent weights, and takes no step of its own (lr 0). So all gradients are for the same weights, the same byte
and the same past, along a real training run. Per rule, over the stream:

    cos       mean over updates of the cosine between its gradient and RTRL's: 1 = the same direction every byte
    cos_sum   the cosine between the two gradients summed over the stream: noise averages out of it and bias does not,
              so an unbiased, noisy rule (UORO) is low on cos and high here, a biased one is low on both
    norm      mean ratio of its gradient's norm to RTRL's

BPTT with a long T is not exactly 1 while the weights move: it re-runs its last T steps with the current weights,
RTRL carries the Jacobians of the weights each step ran with. A rule that is not written for the net (e-prop on a GRU, SnAp-2 on a dense net) is left out and named.
"""
import sys
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import algorithms, data

DEFAULTS = dict(
    data='data/enwik8', start=0, end=10_000, seed=0, device='cpu', dtype='float64',
    net=dict(name='sparse_rnn', hidden=32, fan_in=4),
    lr=1e-3,                                                               # the RTRL learner's, AdamW
    rules=dict(onestep=dict(name='bptt', T=1), bptt8=dict(name='bptt', T=8), bptt32=dict(name='bptt', T=32),
               uoro=dict(name='uoro'), uoro8=dict(name='uoro', rank=8), eprop=dict(name='eprop'),
               snap2=dict(name='snap2')))


def recurrent_grad(algo):
    return torch.cat([p.grad.flatten() for p in algo.model.rec.values()])


def measure(stream, *, net, lr, rules, seed=0, device='cpu'):
    """(rows, skipped): a row per rule, dict(rule, cos, cos_sum, norm); skipped: the rules not written for this net."""
    def build(optimizer, name, **kw):
        torch.manual_seed(seed)                                            # the same initial weights (and pattern)
        return algorithms.make(device, name=name, net=net, next_n=1, optimizer=optimizer, **kw)
    learner = build(dict(name='adamw', lr=lr), 'rtrl')
    followers, skipped = {}, []
    for rule, kw in rules.items():
        try:
            followers[rule] = build(dict(name='sgd', lr=0.0), **kw)
        except NotImplementedError:
            skipped.append(rule)
    stats = {rule: dict(cos=0.0, norm=0.0, sum=0.0) for rule in followers}
    total, updates = 0.0, 0
    for pos in range(stream.start, stream.end - 1):
        x, y = stream.get(pos, 1)
        for f in followers.values():
            f.model.load_state_dict(learner.model.state_dict())
            f.predict(x)
            f.learn(y)
        learner.predict(x)
        learner.learn(y)
        want = recurrent_grad(learner)
        total, updates = total + want, updates + 1
        for rule, f in followers.items():
            got, s = recurrent_grad(f), stats[rule]
            s['cos'] += F.cosine_similarity(got, want, dim=0).item()
            s['norm'] += (got.norm() / want.norm()).item()
            s['sum'] = s['sum'] + got
    rows = [dict(rule=rule, cos=s['cos'] / updates, cos_sum=F.cosine_similarity(s['sum'], total, dim=0).item(),
                 norm=s['norm'] / updates) for rule, s in stats.items()]
    return rows, skipped


def main(argv):
    given = OmegaConf.from_dotlist(argv)
    c = OmegaConf.merge(OmegaConf.create(DEFAULTS), given)
    if 'name' in given.get('net', {}):
        c.net = given.net                                                  # another net: replaced, not merged into the default
    rules = {k: v for k, v in OmegaConf.to_container(c.rules).items() if v is not None}
    torch.set_default_dtype(getattr(torch, c.dtype))
    stream = data.Stream(c.data, start=int(c.start), end=int(c.end), device=c.device)
    rows, skipped = measure(stream, net=OmegaConf.to_container(c.net), lr=c.lr, rules=rules, seed=c.seed, device=c.device)
    print(f'{stream.name} bytes {stream.start}..{stream.end}, net {dict(c.net)}, RTRL learner lr {c.lr}')
    print(f'{"rule":10s}{"cos":>8s}{"cos_sum":>9s}{"norm":>8s}')
    for r in sorted(rows, key=lambda r: -r['cos']):
        print(f'{r["rule"]:10s}{r["cos"]:8.3f}{r["cos_sum"]:9.3f}{r["norm"]:8.3f}')
    if skipped:
        print('not written for this net:', ', '.join(skipped))
    return rows, skipped


if __name__ == '__main__':
    main(sys.argv[1:])
