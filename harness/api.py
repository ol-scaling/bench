"""What a submission's algorithm must be, and what the harness writes about it. The harness calls an algorithm only
through these methods, in this order each update:

    n = algo.next_n(); logits = algo.predict(x); (the harness scores logits against y); algo.learn(y)

The harness builds it as Algorithm(device, **config): device, the one the harness chose, where x and y arrive and
where logits must come back; config, the hyperparameters of one of the submission's config files.

A submission does not import this file: it only has to have these methods.
"""
from typing import Protocol, TypedDict
from torch import Tensor


class Cost(TypedDict):
    flops_per_update: float                                                # the submission's own estimate


class Algorithm(Protocol):
    def next_n(self) -> int:
        """Bytes in the next update."""

    def predict(self, x: Tensor) -> Tensor:
        """x (n,) bytes -> logits (n, 256). Position t may use only x[:t+1] and what was learned before."""

    def learn(self, y: Tensor) -> None:
        """y (n,): the bytes that followed those just predicted."""

    def cost(self) -> Cost:
        """What an update costs."""


class Line(TypedDict):
    """One line of a run's log: the totals after `bytes` bytes of the stream (harness/loop.py says what each counts)."""
    bytes: int
    bits: float
    flops: float
