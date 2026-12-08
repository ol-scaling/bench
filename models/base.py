"""The two kinds of net, as protocols: an algorithm asks for a kind, and any net of that kind works with it.
A subclass that leaves a method out cannot be built.
"""
from abc import ABC, abstractmethod
import torch.nn as nn


class WindowNet(nn.Module, ABC):
    """Sees a window of at most `context` bytes at once. Trained by algos/window_backprop.py."""
    context: int

    @abstractmethod
    def forward(self, idx):
        """idx (R, L) bytes, L <= context -> logits (R, L, 256); position t sees idx[:, :t+1] only."""

    @abstractmethod
    def forward_flops(self, R: int, L: int) -> int:
        """FLOPs of one forward pass over R rows of L bytes (matrix multiplies, 2 per multiply-add)."""


class RecurrentNet(nn.Module, ABC):
    """Carries a hidden state h (n,). Trained by algos/bptt.py and algos/rtrl.py. Its recurrent weights are in
    `rec` (an nn.ParameterDict) and the step is also a function of them (step_with), so RTRL can differentiate it."""
    n: int
    rec: nn.ParameterDict

    @abstractmethod
    def h0(self):
        """The initial hidden state, (n,)."""

    @abstractmethod
    def step_with(self, p: dict, h, x):
        """One step with recurrent weights p (by name, as in rec). h (n,), x () byte -> the next h (n,)."""

    def step(self, h, x):
        return self.step_with(dict(self.rec), h, x)

    @abstractmethod
    def readout(self, h):
        """h (..., n) -> logits (..., 256): the prediction of the next byte."""

    @abstractmethod
    def step_flops(self) -> int:
        """FLOPs of one step, forward."""

    @abstractmethod
    def readout_flops(self) -> int:
        """FLOPs of one readout, forward."""
