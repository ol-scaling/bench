"""Scoring, cost accounting and timing. Only the loop scores; an algorithm never scores itself.

area: the sum, over every byte predicted so far, of -log2 P(byte), each taken before the byte was learned from
(prequential code length, in bits). Dividing by the bytes gives bits per byte.
"""
import math, time
from collections import defaultdict, deque
from contextlib import contextmanager
import torch
import torch.nn.functional as F


def bits(logits, y):
    """Total code length of the targets y (n,) under logits (n, 256), in bits: a float64 tensor on their device, so
    scoring never waits for the device; Meter reads it out only when a line is logged."""
    return F.cross_entropy(logits.double(), y, reduction='sum') / math.log(2)


class Meter:
    """Running totals of one run: bytes scored, area (bits), FLOPs, updates; and the window since the last log line.
    Memory is not here: it is a function of the settings, recorded once in run.yaml under cost."""

    def __init__(self, flops_per_update):
        self.flops_per_update = flops_per_update
        self.bytes = self.updates = 0
        self.area = self.flops = 0.0
        self.win_bytes, self.win_bits = 0, 0.0

    def add(self, n, b):
        self.bytes += n
        self.area += b
        self.updates += 1
        self.flops += self.flops_per_update
        self.win_bytes += n
        self.win_bits += b

    def line(self, wall):
        area, win = float(self.area), float(self.win_bits)
        out = dict(bytes=self.bytes, area_bits=area, bpb=area / max(self.bytes, 1),
                   bpb_window=win / max(self.win_bytes, 1), flops=self.flops, updates=self.updates, wall=round(wall, 3))
        self.win_bytes, self.win_bits = 0, 0.0
        return out

    def state_dict(self):
        return dict(bytes=self.bytes, area=float(self.area), flops=self.flops, updates=self.updates,
                    win_bytes=self.win_bytes, win_bits=float(self.win_bits))

    def load_state_dict(self, d):
        self.__dict__.update(d)


class Timer:
    """Where a run's wall time goes between two log lines: seconds in each phase of the loop, on the host and (on a GPU)
    on the GPU, and how busy the GPU was.

    Code marks a phase with `with phase(name):` (the loop marks data, predict, score and learn; the optimiser marks its
    step; the run marks log and checkpoint). Time is counted exclusively: a phase opened inside another stops the outer
    one's clock, so the phases and `other` (time in no phase) add up to the interval's wall time, on either clock.

    host: seconds the host spent in each phase. A phase returns once its kernels are queued, unless the queue is full,
    so on a GPU-bound run this says where the host waited, not where the GPU worked.
    gpu: seconds the GPU spent in each phase. Every phase boundary records a CUDA event on the device's stream at the start;
    the time between two events is charged to the phase the host was in between them. The GPU reaches an event after the
    kernels queued before it, so a kernel's time goes to the phase that queued it, and time the GPU sits idle goes to the
    phase the host is in meanwhile (on a host-bound run, gpu is close to host). Finished events are read without waiting,
    once per update; the log line waits for the last one. Work on other streams is not seen.
    gpu_busy: the share of time a kernel was running, as NVML reports it, sampled about once a second (for the whole
    device, other processes included). Near 1, the GPU is the bottleneck; well below 1, it waits for the host."""
    active = None                                                          # the Timer of the running loop, if any

    def __init__(self, device):
        self.gpu = torch.device(device) if str(device).startswith('cuda') else None
        self.stack, self.secs, self.gpu_secs, self.busy = [], defaultdict(float), defaultdict(float), []
        self.events, self.pool = deque(), []
        self.start = self.mark = self.sampled = time.perf_counter()
        if self.gpu is not None:
            self.stream = torch.cuda.current_stream(self.gpu)              # looked up once: the lookup costs more than a record
            self.last = self._event()

    def _event(self):
        e = self.pool.pop() if self.pool else torch.cuda.Event(enable_timing=True)
        e.record(self.stream)
        return e

    def _clock(self):
        now = time.perf_counter()
        label = self.stack[-1] if self.stack else 'other'
        if self.stack:
            self.secs[label] += now - self.mark
        self.mark = now
        if self.gpu is not None and not (torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()):
            # (no event inside a graph capture: it would be recorded into the graph, not on the stream)
            self.events.append((self._event(), label))                     # ends a stretch of GPU time in `label`
        return now

    def _drain(self):
        """Charge the stretches between finished events; never waits."""
        while self.events and self.events[0][0].query():
            e, label = self.events.popleft()
            self.gpu_secs[label] += self.last.elapsed_time(e) / 1e3
            self.pool.append(self.last)
            self.last = e

    def enter(self, name):
        self._clock()
        self.stack.append(name)

    def exit(self):
        self._clock()
        self.stack.pop()

    def sample(self):
        """Read finished events, and the GPU's utilisation at most once a second (call it every update)."""
        if self.gpu is None:
            return
        self._drain()
        if time.perf_counter() - self.sampled >= 1.0:
            self.busy.append(torch.cuda.utilization(self.gpu) / 100)
            self.sampled = time.perf_counter()

    def line(self):
        """Seconds per phase since the last line (host, and gpu or None), and gpu_busy (None on CPU); then a new interval
        starts."""
        now = self._clock()
        host = {k: round(v, 6) for k, v in self.secs.items()}
        host['other'] = round(now - self.start - sum(self.secs.values()), 6)
        gpu = busy = None
        if self.gpu is not None:
            self.events[-1][0].synchronize()                               # the boundary just recorded
            self._drain()
            gpu = {k: round(v, 6) for k, v in self.gpu_secs.items()}
            busy = sum(self.busy) / len(self.busy) if self.busy else torch.cuda.utilization(self.gpu) / 100
            busy = round(busy, 3)
        self.secs, self.gpu_secs, self.busy, self.start = defaultdict(float), defaultdict(float), [], now
        return dict(host=host, gpu=gpu, gpu_busy=busy)


@contextmanager
def phase(name):
    """Time the enclosed code as phase `name` of the running loop's Timer (exclusive of phases opened inside it).
    Outside a loop it does nothing."""
    t = Timer.active
    if t is None:
        yield
        return
    t.enter(name)
    try:
        yield
    finally:
        t.exit()
