"""A recurrent net, trained by truncated backpropagation through time.

The net is one layer. It holds a state h, a vector of `hidden` numbers. For each byte that comes, the state is moved
on by a cell (tanh or GRU) that reads the byte and the state before; the next byte is predicted from the state alone.

The weights change once every `every` bytes, by one step of AdamW on the loss of predicting those bytes. The gradient
of each of them reaches back through the states to the byte the last change was made at, and no further: the state
held there is taken as given. So `every` is both how often the weights change and how far back credit is carried. With
every = 1 it is the one-step rule: a change at every byte, from that byte's loss through the last step alone.

Between changes the weights stand still, so the states and predictions worked out as the bytes came are the ones the
loss is taken on: nothing is worked out twice.
"""
import math
from typing import Any, Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn

VALUES: int = 256                                                          # what a byte may be
GATES: dict[str, list[str]] = {'tanh': [''], 'gru': ['z', 'r', 'c']}       # the parts of a cell, each with its weights


class Net(nn.Module):
    """Per gate g of the cell: E{g} (256, hidden), the row a byte adds; W{g} (hidden, hidden), from the state before;
    b{g} (hidden). To predict: Wo (hidden, 256) and bo (256)."""
    def __init__(self, hidden: int, cell: str) -> None:
        super().__init__()
        self.hidden, self.cell = hidden, cell
        self.rec = nn.ParameterDict()
        for g in GATES[cell]:
            self.rec['E' + g] = nn.Parameter(torch.randn(VALUES, hidden) * 0.5)
            self.rec['W' + g] = nn.Parameter(torch.randn(hidden, hidden) / math.sqrt(hidden))
            self.rec['b' + g] = nn.Parameter(torch.zeros(hidden))
        self.Wo = nn.Parameter(torch.randn(hidden, VALUES) * 0.1 / math.sqrt(hidden))
        self.bo = nn.Parameter(torch.zeros(VALUES))

    def part(self, g: str, h: Tensor, byte: Tensor) -> Tensor:
        """What gate g gets before it is squashed: (hidden,)."""
        return self.rec['E' + g][byte] + self.rec['W' + g] @ h + self.rec['b' + g]

    def step(self, h: Tensor, byte: Tensor) -> Tensor:
        """The state after `byte`, from the state before it."""
        if self.cell == 'tanh':
            return torch.tanh(self.part('', h, byte))
        z, r = torch.sigmoid(self.part('z', h, byte)), torch.sigmoid(self.part('r', h, byte))
        return (1 - z) * h + z * torch.tanh(self.part('c', r * h, byte))

    def scores(self, h: Tensor) -> Tensor:
        """Of the 256 values the next byte may take, from the state: (256,)."""
        return h @ self.Wo + self.bo


class Algorithm:
    """hidden: the size of the state. cell: tanh or gru. every: bytes per change of the weights, and how far back the
    gradient reaches. lr, beta1, beta2, weight_decay: AdamW's; the decay is on the matrices only. warmup: the changes
    over which lr rises from 0 (0: none). clip: the gradient's largest norm."""
    def __init__(self, device: str, *, hidden: int = 256, cell: str = 'tanh', every: int = 64, lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.95, weight_decay: float = 0.0, warmup: int = 0,
                 clip: float = 1.0) -> None:
        if cell not in GATES:
            raise ValueError(f'cell must be one of {sorted(GATES)}, not {cell!r}')
        if every < 1:
            raise ValueError(f'every must be 1 or more, not {every}')
        self.every, self.lr, self.warmup, self.clip = every, lr, warmup, clip
        self.net = Net(hidden, cell).to(device)
        matrices = [p for p in self.net.parameters() if p.dim() >= 2]
        others = [p for p in self.net.parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW([dict(params=matrices, weight_decay=weight_decay),
                                            dict(params=others, weight_decay=0.0)], lr=lr, betas=(beta1, beta2))
        self.updates: int = 0
        # Where the weights last changed: the state there, and the byte that had come last but is not yet in it.
        self.anchor: Tensor = torch.zeros(hidden, device=device)
        self.pending: Optional[Tensor] = None                              # None: before the first byte
        self.since: list[Tensor] = []                                      # the bytes since, each a 0-d tensor
        # The same, as the bytes come, with the gradient's graph back to the anchor.
        self.h: Tensor = self.anchor
        self.last: Optional[Tensor] = None
        self.made: list[Tensor] = []                                       # the scores given for each byte since

    def predict(self) -> Tensor:
        if self.last is not None:
            self.h = self.net.step(self.h, self.last)                      # the byte before, taken into the state
        self.made.append(self.net.scores(self.h))
        return self.made[-1].detach()

    def learn(self, byte: Tensor) -> None:
        self.since.append(byte)
        self.last = byte
        if len(self.since) == self.every:
            self.update()

    def update(self) -> None:
        """One step on the bytes since the last: each was predicted from the state before it, and the gradient goes
        back through those states to the anchor."""
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (min(1.0, (self.updates + 1) / self.warmup) if self.warmup else 1.0)
        loss = F.cross_entropy(torch.stack(self.made), torch.stack(self.since))
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
        self.optimizer.step()
        self.updates += 1
        self.h = self.anchor = self.h.detach()
        self.pending, self.since, self.made = self.last, [], []

    def cost(self) -> dict[str, float]:
        """Per byte of the stream. A byte through the net: per gate a product of the state with a hidden x hidden
        matrix, then the 256 scores from the state, at 2 a multiplication and addition. The gradient costs about
        twice that again, and for each gate a whole 256 x hidden table besides: PyTorch makes the gradient of the
        one row a byte read as a table, and adds it to the others'. A step of AdamW, clipping included, is about
        8 operations a weight, once in `every` bytes: next to nothing at 64, more than the net itself at 1."""
        n, gates = self.net.hidden, len(GATES[self.net.cell])
        forward = gates * 2 * n * n + 2 * n * VALUES
        tables = gates * 2 * VALUES * n
        weights = sum(p.numel() for p in self.net.parameters())
        return dict(flops_per_byte=3 * forward + tables + 8 * weights / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(net=self.net.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                    anchor=self.anchor, pending=self.pending, since=self.since)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Take up the weights and the anchor, then go through the bytes since again: the weights have not changed
        since the anchor, so that gives the same states, scores and graph as before."""
        device = self.anchor.device
        self.net.load_state_dict(state['net'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates = state['updates']
        self.h = self.anchor = state['anchor'].to(device)
        self.last = self.pending = None if state['pending'] is None else state['pending'].to(device)
        self.since, self.made = [], []
        for byte in state['since']:
            self.predict()
            self.since.append(byte.to(device))
            self.last = self.since[-1]
