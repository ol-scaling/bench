"""Test 12: quality.py measures what it says: each rule's gradient against RTRL's, for the same weights and past.

Where a rule is known to be exact its numbers are 1: RTRL itself following the learner (so the weights are handed
over correctly), BPTT through the whole stream while the weights stand still, e-prop on the diagonal net and SnAp-2 on
a fully connected one while they move. Where it is known to be approximate they are below 1, in the known order.
"""
import os
import pytest
import torch
import quality
from data import Stream

RULES = dict(rtrl=dict(name='rtrl'), full=dict(name='bptt', T=1000), onestep=dict(name='bptt', T=1),
             eprop=dict(name='eprop'), snap2=dict(name='snap2'), uoro=dict(name='uoro'), uoro8=dict(name='uoro', rank=8))


def measure(datadir, net, lr, end=150, rules=RULES):
    rows, skipped = quality.measure(Stream(os.path.join(datadir, 'tiny'), end=end), net=net, lr=lr, rules=rules)
    return {r['rule']: r for r in rows}, skipped


def is_exact(row):
    return all(abs(row[k] - 1) < 1e-9 for k in ('cos', 'cos_sum', 'norm'))


@pytest.mark.parametrize('net', [dict(name='rnn', hidden=6, cell='gru'), dict(name='sparse_rnn', hidden=8, fan_in=2),
                                 dict(name='rnn', hidden=5, cell='tanh', passes=2)], ids=lambda n: n.get('cell') or n['name'])
def test_exact_rules_score_one_while_the_weights_stand_still(datadir, net):
    r, _ = measure(datadir, net, lr=0.0)
    assert is_exact(r['rtrl']) and is_exact(r['full'])
    assert r['onestep']['cos'] < 0.999 and r['uoro']['cos'] < 0.9


def test_followers_get_the_learners_weights_while_it_learns(datadir):
    """RTRL following an RTRL learner at lr > 0 has its gradient exactly: same weights, same carried sensitivity."""
    r, _ = measure(datadir, dict(name='rnn', hidden=6, cell='tanh'), lr=1e-2, rules=dict(rtrl=dict(name='rtrl')))
    assert is_exact(r['rtrl'])


def test_eprop_scores_one_on_the_diagonal_net_and_snap_on_a_full_one(datadir):
    r, skipped = measure(datadir, dict(name='diag_rnn', hidden=8), lr=1e-2)
    assert is_exact(r['eprop']) and skipped == ['snap2'] and r['onestep']['cos'] < 0.99
    r, skipped = measure(datadir, dict(name='sparse_rnn', hidden=6, fan_in=6), lr=1e-2)
    assert is_exact(r['snap2']) and not skipped and r['eprop']['cos'] < 0.99


def test_approximate_rules_rank_as_known(datadir):
    """On a sparse net, while learning: SnAp-2 is closer to RTRL than e-prop, which is no worse than one step; UORO's
    single gradients are noisy (low cos) and averaging 8 of them helps; rules a net is not written for are named."""
    r, _ = measure(datadir, dict(name='sparse_rnn', hidden=16, fan_in=3), lr=1e-3, end=400)
    assert 1 - 1e-6 > r['snap2']['cos'] > r['eprop']['cos'] >= r['onestep']['cos'] - 1e-9 > 0.3
    assert r['uoro8']['cos'] > r['uoro']['cos'] and r['uoro']['cos'] < 0.5
    r, skipped = measure(datadir, dict(name='rnn', hidden=4, cell='gru'), lr=1e-3, end=50)
    assert skipped == ['eprop', 'snap2'] and set(r) == set(RULES) - set(skipped)


def test_command_line_replaces_the_net_and_edits_the_rules(datadir, capsys):
    rows, skipped = quality.main([f"data={os.path.join(datadir, 'tiny')}", 'end=60', 'net={name: diag_rnn, hidden: 4}',
                                  'rules.uoro=null', 'rules.uoro8=null', 'rules.bptt3={name: bptt, T: 3}'])
    assert {r['rule'] for r in rows} == {'onestep', 'bptt8', 'bptt32', 'bptt3', 'eprop'} and skipped == ['snap2']
    out = capsys.readouterr().out
    assert 'diag_rnn' in out and 'not written for this net: snap2' in out
    assert torch.get_default_dtype() == torch.float64
