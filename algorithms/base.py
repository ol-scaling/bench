"""The protocol every learning algorithm follows. train.py calls only these methods, in this order per update:

    n = algo.next_n(); logits = algo.predict(x); (train.py scores logits against y); algo.learn(y)

A subclass that leaves any of them out cannot be built.
"""
from abc import ABC, abstractmethod


class Algorithm(ABC):
    @abstractmethod
    def __init__(self, device: str, **settings):
        """settings: the `algo:` section of the YAML (all but its name), as typed keyword arguments. Nested sections are
        passed on: net to models.make (its name picks the net), optimizer to optimizers.make. Unknown or missing
        settings fail here, before a run folder is written."""

    @abstractmethod
    def next_n(self) -> int:
        """Bytes in the next update."""

    @abstractmethod
    def predict(self, x):
        """x (n,) bytes -> logits (n, 256). Position t may use only x[:t+1] and what the algorithm carried from before."""

    @abstractmethod
    def learn(self, y):
        """y (n,): the targets of the n bytes just predicted. Any number of optimiser steps."""

    @abstractmethod
    def cost(self) -> dict:
        """dict(params, flops_per_update, pred_memory, learn_memory), as formulas the tests check against what happens.
        Memory counts numbers (a carried byte or a float each count one): pred_memory, what prediction carries from one
        update to the next; learn_memory, what only learning keeps (optimiser state, sensitivities)."""

    @abstractmethod
    def state(self) -> list:
        """The tensors carried from one update to the next besides the weights and the optimiser's state. With the
        optimiser's state they hold exactly pred_memory + learn_memory numbers (the tests check this)."""

    @abstractmethod
    def state_dict(self) -> dict:
        """Everything needed to resume exactly, its nets' weights included."""

    @abstractmethod
    def load_state_dict(self, d: dict):
        """Restore what state_dict returned."""
