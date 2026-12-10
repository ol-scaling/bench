"""The two kinds of net, as protocols: an algorithm asks for a kind, and any net of that kind works with it.
A subclass that leaves a method out cannot be built.
"""
from abc import ABC, abstractmethod
import torch.nn as nn


class WindowNet(nn.Module, ABC):
    """Sees a window of at most `context` bytes at once. Trained by algorithms/window_backprop.py."""
    context: int

    @abstractmethod
    def forward(self, idx):
        """idx (R, L) bytes, L <= context -> logits (R, L, 256); position t sees idx[:, :t+1] only."""

    @abstractmethod
    def forward_flops(self, R: int, L: int) -> int:
        """FLOPs of one forward pass over R rows of L bytes (matrix multiplies, 2 per multiply-add)."""


class RecurrentNet(nn.Module, ABC):
    """Carries a hidden state h (n,). Trained by algorithms/bptt.py, and by rtrl.py and its approximations (uoro, eprop).
    Its recurrent weights are in `rec` (an nn.ParameterDict) and the step is also a function of them (step_with), so
    RTRL can differentiate it. A step is `passes` applications of the cell to the same byte (1: the usual net)."""
    n: int
    rec: nn.ParameterDict
    passes: int = 1

    @abstractmethod
    def h0(self):
        """The initial hidden state, (n,)."""

    @abstractmethod
    def cell_with(self, p: dict, h, x):
        """The cell applied once, with recurrent weights p (by name, as in rec). h (n,), x () byte -> h (n,)."""

    def step_with(self, p: dict, h, x):
        """One step (one byte) with recurrent weights p: the cell applied `passes` times, the byte fed in each time."""
        for _ in range(self.passes):
            h = self.cell_with(p, h, x)
        return h

    def step(self, h, x):
        return self.step_with(dict(self.rec), h, x)

    @abstractmethod
    def readout(self, h):
        """h (..., n) -> logits (..., 256): the prediction of the next byte."""

    @abstractmethod
    def cell_flops(self) -> int:
        """FLOPs of one application of the cell, forward."""

    def step_flops(self) -> int:
        """FLOPs of one step, forward."""
        return self.passes * self.cell_flops()

    @abstractmethod
    def readout_flops(self) -> int:
        """FLOPs of one readout, forward."""

    # For rules that keep only each weight's path through the unit it feeds (algorithms/eprop.py). A net whose weights
    # feed more than one unit, or whose self-coupling is not cheap, leaves these unimplemented and cannot be trained so.
    input_table: str | None = None
    """The name in rec of the (256, n) table the input byte reads a row of, if the cell has one: its direct term is
    one row per step, so a rule can keep its trace lazily."""

    def owners(self) -> dict:
        """Per recurrent weight (by name, as in rec): a long tensor of its shape, the unit each entry feeds directly."""
        raise NotImplementedError(f'{type(self).__name__} does not say which unit each weight feeds (e-prop needs it)')

    def diag_jacobian(self, prev, h, x):
        """The self-coupling dh_t[i]/dh_{t-1}[i], (n,), given h_{t-1} = prev, h_t = h and the input x; also for a
        window at once: prev, h (T, n) and x (T,) -> (T, n)."""
        raise NotImplementedError(f'{type(self).__name__} has no cheap self-coupling (e-prop needs it)')

    def direct_terms(self, prev, h, x) -> dict:
        """The direct sensitivities dh_t[owner(p)]/dtheta_p of one step, given h_{t-1} = prev, h_t = h and the input
        x: by name, each in its weight's shape, except the input table's, which is its row x alone, (n,) (the other
        rows are zero). Equal to the reverse-mode product of a vector of ones through the step with respect to each
        weight (the tests check this), without the graph."""
        raise NotImplementedError(f'{type(self).__name__} has no closed-form direct sensitivities (e-prop needs them)')
