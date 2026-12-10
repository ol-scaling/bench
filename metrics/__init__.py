"""What a run measures and writes down, one file each:

    meter.py    scoring (bits) and the running totals of a run (Meter): bytes, area, FLOPs, updates
    timer.py    where the wall time goes (Timer, and `with phase(name):` to mark a phase of the loop)
    logger.py   the run's log file (Logger): one JSON line per interval, written as the run goes

Only the loop scores; an algorithm never scores itself.
"""
from .logger import Logger
from .meter import Meter, bits
from .timer import Timer, phase

__all__ = ['Logger', 'Meter', 'Timer', 'bits', 'phase']
