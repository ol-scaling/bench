"""What a submission's algorithm must be, and what the harness writes about it. The harness calls an algorithm only
through these methods, twice for every byte of the stream, in this order:

    logits = algo.predict(); (the harness scores logits against the byte that comes); algo.learn(byte)

A byte is handed over only after its prediction is in, so no prediction can use the byte it is scored on. How an
algorithm gets its prediction is its own business: when it changes its weights, whether it thinks in tokens. All the
harness asks is a score for each of the 256 values the next byte may take.

The harness builds it as Algorithm(device, **config): device, the one the harness chose, where bytes arrive and where
logits must come back; config, the hyperparameters of one of the submission's config files.

Two more methods are a submission's choice: state_dict() and load_state_dict(state). With them the harness keeps a
checkpoint, and a longer run goes on from it; without them the run is done again from the first byte.

A submission does not import this file: it only has to have these methods.
"""
from typing import Any, Protocol, TypedDict
from torch import Tensor


class Cost(TypedDict):
    flops_per_byte: float                                                  # the submission's own estimate, an average


class Algorithm(Protocol):
    def __init__(self, device: str, **config: Any) -> None:
        """On device, with the hyperparameters of a config. An unknown or missing one is refused here."""

    def predict(self) -> Tensor:
        """Logits (256,) for the next byte, from the bytes learned so far (none yet, before the first)."""

    def learn(self, byte: Tensor) -> None:
        """The byte that came, a 0-d whole-number tensor on the device. Any amount of learning, or none yet."""

    def cost(self) -> Cost:
        """What a byte costs."""


class Resumable(Algorithm, Protocol):
    """An algorithm the harness can checkpoint: a run of it is carried on from where it stopped, not run again."""
    def state_dict(self) -> dict[str, Any]:
        """Everything that learning has changed, as tensors, numbers, strings, lists and dicts of them."""

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Take up what state_dict returned: from here the algorithm goes on exactly as the one that returned it."""


class Line(TypedDict):
    """One line of a run's log: the totals after `bytes` bytes of the stream (harness/loop.py says what each counts)."""
    bytes: int
    bits: float
    flops: float
