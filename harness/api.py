"""What a submission's algorithm must be, and what the harness writes about it. The harness calls an algorithm only
through these methods, twice for every token of the stream, in this order:

    logits = algo.predict(); (the harness scores logits against the token that comes); algo.learn(token)

A token is handed over only after its prediction is in, so no prediction can use what it is scored on. How an
algorithm gets its prediction is its own business, and so is when it changes its weights. All the harness asks is a
score for each token that may come next.

The tokens are the 256 bytes, unless the algorithm makes more. One that does declares `vocabulary`, a whole number,
the most tokens it will ever have. Tokens 0 to 255 stay the single bytes; each of the rest stands for some bytes of
the algorithm's choosing, or for nothing, as at first. It chooses by what learn returns, and may choose again as the
run goes. The harness keeps the list and finds the token that comes, the longest one the bytes ahead start with
(harness/vocabulary.py): looking ahead is the harness's work, never the submission's.

The harness builds it as Algorithm(device, **config): device, the one the harness chose, where tokens arrive and
where logits must come back; config, the hyperparameters of one of the submission's config files.

Two more methods are a submission's choice: state_dict() and load_state_dict(state). With them the harness keeps a
checkpoint, and a longer run goes on from it; without them the run is done again from the first byte.

A submission does not import this file: it only has to have these methods.
"""
from typing import Any, Optional, Protocol, TypedDict
from torch import Tensor
from harness.vocabulary import Change


class Cost(TypedDict):
    flops_per_byte: float                                                  # the submission's own estimate, an average


class Algorithm(Protocol):
    def __init__(self, device: str, **config: Any) -> None:
        """On device, with the hyperparameters of a config. An unknown or missing one is refused here."""

    def predict(self) -> Tensor:
        """Logits for the next token, from the tokens learned so far (none yet, before the first): (256,), or
        (vocabulary,) where one is declared. Those of tokens that stand for nothing are left out of account."""

    def learn(self, token: Tensor) -> Optional[list[Change]]:
        """The token that came, a 0-d whole-number tensor on the device. Any amount of learning, or none yet.
        With a vocabulary it may return changes to the tokens from 256 up, each (token, bytes): from the next token
        on, that token stands for those bytes (2 to 64 of them, which no other token stands for), whatever it stood
        for before; or (token, None): it stands for nothing. None, or nothing returned: no change."""

    def cost(self) -> Cost:
        """What a byte costs (a byte, not a token)."""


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
