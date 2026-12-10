"""An algorithm's update replayed as CUDA graphs: the same kernels, without the launches.

A small recurrent net's update is a few dozen small kernels per byte, and launching them from Python costs more than
running them (e-prop on a 4096-unit sparse net: about 20 launches a byte, under 0.5 ms of GPU work). A CUDA graph
records the kernels of one update once and replays them with a single launch. This wrapper runs the first WARMUP
updates eagerly (which also compiles the optimiser's kernel and allocates its state), then captures predict and
learn, once each, into two graphs that share a memory pool, and from then on copies each update's bytes into the
captured input tensors and replays. The numbers are those of the eager update: same kernels, same order (the one
exception is the order of atomic adds, as in any CUDA run).

What an algorithm must satisfy to be wrapped (it says so with `capturable = True`):
  - fixed shapes: next_n never changes;
  - every tensor carried between updates is updated in place, never rebound, so its address is what the graph
    recorded (algorithms/rtrl.py copies h in place; e-prop's trace and the optimiser's state are in place already);
  - nothing in predict or learn waits on the device (.item(), .cpu(), synchronize) or draws random numbers;
  - the optimiser's per-step scalars come from its device step count (AdamW kernel `compiled`) and its schedule is
    constant: a Python number used in a step is frozen at capture.
Checkpoints: load before the first update (resume does); state_dict works at any time.
"""
import torch
from .base import Algorithm

WARMUP = 4                                 # eager updates before capture


class Graphed(Algorithm):
    def __init__(self, inner):
        """inner: a built algorithm, on a CUDA device, with capturable = True."""
        if not getattr(inner, 'capturable', False):
            raise ValueError(f'{type(inner).__name__} does not declare its update capturable; graphs=true needs that')
        opt = inner.optimizer
        if opt.schedule != 'constant' or getattr(opt, 'kernel', 'compiled') != 'compiled':
            raise ValueError('graphs=true needs a constant schedule and the compiled AdamW kernel (the defaults): '
                             'the step count must live on the device')
        if not any(p.is_cuda for p in opt.params):
            raise ValueError('graphs=true needs device=cuda')
        self.inner = inner
        self.updates = 0
        self.stream = torch.cuda.Stream()                                  # warmup and capture, off the main stream
        self.g_predict = self.g_learn = None
        self.x = self.y = self.logits = None

    def next_n(self):
        return self.inner.next_n()

    def _aside(self, f, *args):
        """Run f on the side stream, ordered after and before the main stream's work."""
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            out = f(*args)
        main.wait_stream(self.stream)
        return out

    def predict(self, x):
        if self.g_predict is not None:
            self.x.copy_(x)
            self.g_predict.replay()
            return self.logits
        if self.updates < WARMUP:
            return self._aside(self.inner.predict, x)
        self.x = x.clone()                                                 # the captured input: refilled every update
        self.g_predict = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_predict, stream=self.stream):
            self.logits = self.inner.predict(self.x)                       # recorded, not run
        self.g_predict.replay()
        return self.logits

    def learn(self, y):
        if self.g_learn is not None:
            self.y.copy_(y)
            self.g_learn.replay()
            self.inner.optimizer.t += 1                                    # the host's count; the device's is in the graph
            return
        if self.updates < WARMUP:
            self._aside(self.inner.learn, y)
            self.updates += 1
            return
        self.y = y.clone()
        self.g_learn = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_learn, pool=self.g_predict.pool(), stream=self.stream):
            self.inner.learn(self.y)
        self.g_learn.replay()                                              # the capture counted this step on the host
        self.updates += 1

    def cost(self):
        return self.inner.cost()

    def state(self):
        return self.inner.state()

    def state_dict(self):
        torch.cuda.synchronize()
        return self.inner.state_dict()

    def load_state_dict(self, d):
        if self.g_predict is not None:
            raise RuntimeError('load before the first update: the graphs hold the addresses of the state they were captured with')
        self.inner.load_state_dict(d)
