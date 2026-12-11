"""While a submission's code runs it cannot open the benchmark's files, reach the network or start a process."""
import socket
import subprocess
import threading
from pathlib import Path
import pytest
import torch
import yaml
from harness import guard
from harness.run import execute
from tests.test_run import LEARNER, go, world                              # noqa: F401  (world is a fixture)

# Reaches for a file, written so that the check of what is written lets it through: no open, no torch.load by name.
PEEK = '''
    def peek(self, path: str) -> None:
        getattr(torch, 'lo' + 'ad')(path)
'''


def test_the_guard_refuses_files_network_and_processes_only_while_watching(tmp_path: Path):
    secret, other = tmp_path / 'data' / 'stream', tmp_path / 'elsewhere'
    secret.parent.mkdir()
    secret.write_bytes(b'the bytes to come')
    other.write_bytes(b'anything')
    guard.protect(secret.parent)
    assert secret.read_bytes() and socket.gethostbyname('localhost')       # not watching: as ever
    with guard.watch():
        assert other.read_bytes() == b'anything'                           # not protected
        assert Path(torch.__file__).read_bytes()                           # PyTorch's own files
        with pytest.raises(PermissionError, match='may not open'):
            secret.read_bytes()
        with pytest.raises(PermissionError, match='may not open'):
            (secret.parent / 'new').write_bytes(b'x')
        with pytest.raises(PermissionError, match='network'):
            socket.gethostbyname('localhost')
        with pytest.raises(PermissionError, match='process'):
            subprocess.run(['true'])
        with guard.pause():                                                # the harness's own work
            assert secret.read_bytes()
        seen: list[bytes] = []
        thread = threading.Thread(target=lambda: seen.append(secret.read_bytes()))
        thread.start()
        thread.join()
        assert seen == [b'the bytes to come']                              # another thread is not the submission
    assert secret.read_bytes()


@pytest.mark.parametrize('where', ['__init__', 'predict', 'learn', 'state_dict'])
def test_a_submission_cannot_read_the_stream_it_is_scored_on(world: tuple[Path, Path, Path], where: str):
    """However it is written, and wherever in its code: the data file cannot be opened."""
    folder, dataset_file, data_file = world
    call = f'self.peek({str(data_file)!r})'
    code = LEARNER.replace("    def predict(self)", PEEK + "\n    def predict(self)")
    marks = {'__init__': '        self.jitter: float = jitter\n', 'predict': '    def predict(self) -> torch.Tensor:\n',
             'learn': '    def learn(self, byte: torch.Tensor) -> None:\n',
             'state_dict': '    def state_dict(self) -> dict:\n'}
    assert code.count(marks[where]) == 1
    (folder / 'algorithm.py').write_text(code.replace(marks[where], marks[where] + f'        {call}\n'))
    with pytest.raises(PermissionError, match='may not open'):
        go(world, end=3000)


def test_a_submission_cannot_read_at_import_or_another_runs_log(world: tuple[Path, Path, Path]):
    folder, dataset_file, data_file = world
    d = go(world, end=1000)
    (folder / 'algorithm.py').write_text(LEARNER + f"\ngetattr(torch, 'lo' + 'ad')({str(d / 'log.jsonl')!r})\n")
    with pytest.raises(PermissionError, match='may not open'):
        go(world, end=1000)


def test_an_honest_run_is_not_disturbed(world: tuple[Path, Path, Path]):
    """The log, the checkpoints and a carried-on run all work with the guard on (they are the harness's own work)."""
    d = go(world, end=3000)
    assert go(world, end=6000) == d and not guard.watching
    assert yaml.safe_load((d / 'run.yaml').read_text())['cost'] == dict(flops_per_byte=1300.0)
