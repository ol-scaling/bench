"""While a submission's code runs, the process cannot open the benchmark's files, reach the network or start another
process.

harness/submission.py checks what a submission's file says; this is the same rule kept while it runs, however the
code is written. Python reports such actions as audit events (sys.addaudithook), whoever asks for them, PyTorch
included; here the ones that matter are refused, with a PermissionError, while the harness is inside the submission's
code: building the algorithm, predict, learn, cost, state_dict, load_state_dict. So a submission cannot read the
stream it is scored on and find the bytes to come, nor the logs or checkpoints of other runs, nor fetch anything.

What is refused:
    files      opening anything under the protected paths (the data, the checkpoints, the repo, the submissions),
               except Python's and PyTorch's own files
    network    every socket and name lookup
    processes  starting one in any way (so PyTorch's compiler, torch.compile, does not work in a submission)

The harness's own work (the log, checkpoints, sending them) is done with the guard paused, or on another thread. Other
files, such as PyTorch's caches under the home folder, are left alone. This guards a machine that holds the repo and
the data and nothing else to cheat with; it does not make a run on a submitter's own machine trustworthy. That takes
someone else running it again.
"""
import os
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROCESSES: frozenset[str] = frozenset({'subprocess.Popen', 'os.system', 'os.exec', 'os.fork', 'os.forkpty',
                                       'os.posix_spawn', 'os.spawn', 'os.startfile', 'pty.spawn'})
NETWORK: frozenset[str] = frozenset({'urllib.Request', 'http.client.connect', 'ftplib.connect', 'smtplib.connect'})

protected: set[str] = set()                                                # folders and files, resolved
own: tuple[str, ...] = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)})
watching: bool = False                                                     # is a submission's code running?
watched: int = 0                                                           # the thread it runs on
installed: bool = False


def inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)


def hook(event: str, args: tuple[Any, ...]) -> None:
    if not watching or threading.get_ident() != watched:
        return
    if event == 'open':
        if not isinstance(args[0], (str, bytes, os.PathLike)):
            return                                                         # a file already open
        path = os.path.realpath(os.fsdecode(args[0]))
        if any(inside(path, root) for root in protected) and not any(inside(path, root) for root in own):
            raise PermissionError(f'a submission may not open {path}')
    elif event.startswith('socket.') or event in NETWORK:
        raise PermissionError(f'a submission may not reach the network ({event})')
    elif event in PROCESSES:
        raise PermissionError(f'a submission may not start a process ({event})')


def protect(*paths: Path) -> None:
    """Add files or folders that a submission's code may not open."""
    protected.update(os.path.realpath(p) for p in paths)


@contextmanager
def watch() -> Iterator[None]:
    """A submission's code runs inside this."""
    global watching, watched, installed
    if not installed:
        sys.addaudithook(hook)                                             # once: a hook cannot be taken off again
        installed = True
    before = watching, watched
    watching, watched = True, threading.get_ident()
    try:
        yield
    finally:
        watching, watched = before


@contextmanager
def pause() -> Iterator[None]:
    """The harness's own work, in the middle of a watch."""
    global watching
    before, watching = watching, False
    try:
        yield
    finally:
        watching = before
