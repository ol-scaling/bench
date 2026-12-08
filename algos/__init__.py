"""Learning algorithms. Each module defines

    class Algo:  __init__(model, cfg), next_n(), predict(x), learn(y), state(), state_dict(), load_state_dict(d)
    def cost(cfg): dict(flops_per_update, pred_memory, learn_memory)   # a plain function of the config

predict(x): x (n,) bytes -> logits (n, 256); position t may use only x[:t+1] and what the algorithm carried from before.
learn(y): y (n,) the targets of those n bytes; any number of optimiser steps.
state(): the tensors the algorithm carries from one update to the next (for checking its declared memory).
"""
from . import backprop, bptt, rtrl

ALGOS = {'backprop': backprop, 'bptt': bptt, 'rtrl': rtrl}


def make(model, cfg):
    return ALGOS[cfg['algo']['name']].Algo(model, cfg)


def cost(cfg):
    return ALGOS[cfg['algo']['name']].cost(cfg)
