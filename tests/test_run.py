"""A run writes its folder; the same run again is checked against it; a longer one carries it on."""
import hashlib
import json
import shutil
from pathlib import Path
from typing import Optional
import pytest
import torch
import yaml
from harness import checkpoint, loop, remote
from harness.run import execute, main

LEARNER = '''
import random
import torch


class Algorithm:
    """Counts how often each byte follows each byte, from a random start. noise: where the start is drawn from; `wild`
    draws from the machine instead, so no two runs agree. jitter: fresh draws, from torch and from random, added to
    every prediction. blowup: after so many bytes, every prediction is not a number."""
    def __init__(self, device: str, *, start: float = 1.0, noise: str = 'torch', jitter: float = 0.0,
                 blowup: int = -1) -> None:
        self.jitter: float = jitter
        self.blowup: int = blowup
        self.seen: int = 0
        if noise == 'torch':
            draw = torch.rand(256, 256, dtype=torch.float64)
        elif noise == 'python':
            draw = torch.full((256, 256), random.random(), dtype=torch.float64)
        else:
            draw = torch.full((256, 256), torch.seed() % 65025 / 65025, dtype=torch.float64)
        self.table: torch.Tensor = start + draw
        self.last: int = 0

    def predict(self) -> torch.Tensor:
        if self.seen == self.blowup:
            return torch.full((256,), float('nan'), dtype=torch.float64)
        return self.table[self.last].log() + self.jitter * (torch.rand(256, dtype=torch.float64) + random.random())

    def state_dict(self) -> dict:
        return dict(table=self.table, last=self.last, seen=self.seen)

    def load_state_dict(self, state: dict) -> None:
        self.table, self.last, self.seen = state['table'], state['last'], state['seen']

    def learn(self, byte: torch.Tensor) -> None:
        self.seen += 1
        self.table[self.last, byte] += 1
        self.last = int(byte)

    def cost(self) -> dict:
        return dict(flops_per_byte=1300.0)                                 # what the harness counts, about
'''
RUNGS = [1000, 10_000]


@pytest.fixture
def world(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A submission folder, a dataset's yaml and its file of bytes."""
    folder = tmp_path / 'submissions' / 'learner'
    (folder / 'configs').mkdir(parents=True)
    (folder / 'algorithm.py').write_text(LEARNER)
    configs = dict(a='start: 1.0\n', b='start: 2.0\n', python='noise: python\n', wild='noise: wild\n',
                   jitter='jitter: 0.5\n', blowup='blowup: 1500\n')
    for name, text in configs.items():
        (folder / 'configs' / f'{name}.yaml').write_text(text)
    raw = bytes(torch.randint(0, 4, (RUNGS[-1],), generator=torch.Generator().manual_seed(0)).tolist())
    rungs = [dict(bytes=n, sha256=hashlib.sha256(raw[:n]).hexdigest()) for n in RUNGS]
    (tmp_path / 'tiny.yaml').write_text(yaml.safe_dump(dict(name='tiny', source='made up', rungs=rungs)))
    (tmp_path / 'tiny').write_bytes(raw)
    return folder, tmp_path / 'tiny.yaml', tmp_path / 'tiny'


def go(world: tuple[Path, Path, Path], config: str = 'a', end: int = 1000, seed: int = 0, replay: bool = False,
       minutes: float = 30.0, push: Optional[str] = None, pull: bool = False, count_flops: bool = False) -> Path:
    folder, dataset_file, data_file = world
    return execute(folder, config, dataset_file, data_file, end, seed, 'cpu', folder.parent / 'ckpts', minutes, replay,
                   push, pull, count_flops)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder standing for Hugging Face: what is sent to a repo lands in it, and its addresses are file:// ones."""
    def upload(file: Path, repo: str, name: str) -> str:
        there = tmp_path / 'hub' / repo / name
        there.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(file, there)
        return there.as_uri()
    monkeypatch.setattr(remote, 'upload', upload)
    monkeypatch.setattr(remote, 'check', lambda repo: None)
    return tmp_path / 'hub'


def fresh(world: tuple[Path, Path, Path], name: str) -> tuple[Path, Path, Path]:
    """The same submission in another place, never run, with no checkpoints."""
    other = world[0].parent / name / 'learner'
    shutil.copytree(world[0], other, ignore=shutil.ignore_patterns('runs'))
    return other, world[1], world[2]


def starts(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Records the byte each run of the loop is carried on from."""
    seen: list[int] = []
    inner = loop.run

    def spy(algo, data, points, write, done=0, total=None, after_block=None,        # type: ignore[no-untyped-def]
            before_block=None, vocabulary=None):
        seen.append(done)
        inner(algo, data, points, write, done, total, after_block, before_block, vocabulary)
    monkeypatch.setattr(loop, 'run', spy)
    return seen


def events(run_dir: Path) -> list[dict]:
    """Every line of the log."""
    return [json.loads(l) for l in (run_dir / 'log.jsonl').read_text().splitlines()]


def log(run_dir: Path) -> list[dict]:
    """The score lines of the log."""
    return [e for e in events(run_dir) if 'bytes' in e]


def ckpt_lines(run_dir: Path) -> list[dict]:
    return [e['ckpt'] for e in events(run_dir) if 'ckpt' in e]


def ckpt_files(world: tuple[Path, Path, Path]) -> list[int]:
    """The bytes at which there are checkpoint files, in order."""
    return sorted(int(f.stem.rsplit('-', 1)[1]) for f in (world[0].parent / 'ckpts').glob('*.pt'))


def test_a_run_writes_its_folder(world: tuple[Path, Path, Path]):
    d = go(world)
    assert d.parent == world[0] / 'runs' and d.name.startswith('tiny-a-s0-')
    lines = log(d)
    assert lines[-1]['bytes'] == 1000 and lines[-1]['flops'] == 1300000.0 and 0 < lines[-1]['bits'] < 8000
    run = yaml.safe_load((d / 'run.yaml').read_text())
    assert run['submission'] == dict(name='learner', code=hashlib.sha256(LEARNER.encode()).hexdigest())
    assert run['config'] == dict(name='a', values=dict(start=1.0)) and run['seed'] == 0
    assert run['dataset']['name'] == 'tiny' and run['dataset']['checked']['bytes'] == 1000
    assert run['cost'] == dict(flops_per_byte=1300.0) and run['identity'].startswith(d.name.rsplit('-', 1)[1])
    assert 'environment' not in run and sorted(f.name for f in d.iterdir()) == ['log.jsonl', 'run.yaml']


def test_the_same_run_again_is_the_same_folder_and_log(world: tuple[Path, Path, Path]):
    d = go(world)
    before = (d / 'log.jsonl').read_text()
    assert go(world) == d and (d / 'log.jsonl').read_text() == before


def test_a_longer_run_carries_the_same_folder_on(world: tuple[Path, Path, Path]):
    d = go(world, end=1000)
    short = log(d)
    assert go(world, end=5000) == d
    assert log(d)[:len(short)] == short and log(d)[-1]['bytes'] > 4000
    assert log(go(fresh(world, 'elsewhere'), end=5000)) == log(d)          # in one go: the same log


def test_what_a_run_is_decides_its_folder(world: tuple[Path, Path, Path]):
    a, b, s1 = go(world), go(world, config='b'), go(world, seed=1)
    assert len({a, b, s1}) == 3
    assert log(a) != log(b) and log(a) != log(s1)                          # other values, another start


@pytest.mark.parametrize('config', ['a', 'python'])
def test_the_seed_fixes_a_submissions_draws(world: tuple[Path, Path, Path], config: str):
    """Randomness from torch or from random is the harness's seed: the same run twice passes its own check."""
    d = go(world, config=config)
    assert go(world, config=config) == d
    assert log(d) != log(go(world, config=config, seed=1))


def test_a_run_that_is_not_deterministic_is_refused_the_second_time(world: tuple[Path, Path, Path]):
    go(world, config='wild')
    with pytest.raises(SystemExit, match='not the run in the folder'):
        go(world, config='wild')


def test_a_log_that_was_changed_is_noticed(world: tuple[Path, Path, Path]):
    d = go(world)
    lines = log(d)
    lines[3]['bits'] += 1e-9
    (d / 'log.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in lines))
    with pytest.raises(SystemExit, match=f"At {lines[3]['bytes']} bytes"):
        go(world)


def test_a_bad_config_leaves_no_folder(world: tuple[Path, Path, Path]):
    (world[0] / 'configs' / 'bad.yaml').write_text('strat: 1.0\n')
    with pytest.raises(TypeError):
        go(world, config='bad')
    assert not (world[0] / 'runs').exists()


def test_the_command(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('harness.run.REPO', world[1].parent)               # datasets/ and data/ are looked for here
    (world[1].parent / 'datasets').mkdir()
    world[1].rename(world[1].parent / 'datasets' / 'tiny.yaml')
    d = main([str(world[0]), 'a', 'tiny', '--end', '1e3', '--data', str(world[2])])
    assert log(d)[-1]['bytes'] == 1000
    with pytest.raises(SystemExit):
        main([str(world[0]), 'a', 'tiny', '--end', '10.5'])


@pytest.mark.parametrize('config', ['a', 'jitter'])
def test_a_run_is_carried_on_from_its_checkpoint(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
                                                 config: str):
    """To 3000, then on to 6000 from the checkpoint at 2048: the log of a run that went straight to 6000, exactly,
    the random draws along the way included."""
    seen = starts(monkeypatch)
    d = go(world, config, end=3000)
    ckpt = world[0].parent / 'ckpts' / f"{yaml.safe_load((d / 'run.yaml').read_text())['identity']}-2048.pt"
    assert ckpt_lines(d) == [dict(bytes=2048, sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest())]
    assert go(world, config, end=6000) == d and seen == [0, 2048]
    assert [c['bytes'] for c in ckpt_lines(d)] == [2048, 5120] and ckpt_files(world) == [5120]
    assert log(d) == log(go(fresh(world, 'straight'), config, end=6000))


def test_replay_starts_again_and_checks_the_log(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    seen = starts(monkeypatch)
    d = go(world, end=3000)
    before = (d / 'log.jsonl').read_text()
    assert go(world, end=3000, replay=True) == d and seen == [0, 0] and (d / 'log.jsonl').read_text() == before


def test_a_run_shorter_than_its_checkpoint_is_done_already(world: tuple[Path, Path, Path],
                                                           monkeypatch: pytest.MonkeyPatch):
    seen = starts(monkeypatch)
    d = go(world, end=6000)
    assert go(world, end=1000) == d and seen == [0] and log(d)[-1]['bytes'] > 5000


def test_checkpoints_also_follow_the_clock(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    saves: list[int] = []
    inner = checkpoint.save

    def spy(file, identity, algo, done, total, vocabulary=None):           # type: ignore[no-untyped-def]
        saves.append(done)
        return inner(file, identity, algo, done, total, vocabulary)
    monkeypatch.setattr(checkpoint, 'save', spy)
    d = go(world, end=3000, minutes=0.0)                                   # so: at every block
    assert saves == [1024, 2048] and [c['bytes'] for c in ckpt_lines(d)] == saves
    assert ckpt_files(world) == [2048]                                     # the one before it has gone
    go(fresh(world, 'slow'), end=3000)                                     # and by the clock not at all: only the last
    assert saves == [1024, 2048, 2048]


def test_a_checkpoint_that_is_not_the_runs_own_is_refused(world: tuple[Path, Path, Path]):
    d = go(world, end=3000)
    ckpt = next((world[0].parent / 'ckpts').glob('*.pt'))
    ckpt.write_bytes(ckpt.read_bytes() + b'x')
    with pytest.raises(ValueError, match='is not the checkpoint'):
        go(world, end=6000)
    ckpt.unlink()                                                          # without it, from the first byte
    assert go(world, end=6000) == d and log(d)[-1]['bytes'] > 5000


def test_a_submission_without_state_is_run_again(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    code = (world[0] / 'algorithm.py').read_text().replace('def state_dict', 'def state').replace(
        'def load_state_dict', 'def load_state')
    (world[0] / 'algorithm.py').write_text(code)
    seen = starts(monkeypatch)
    d = go(world, end=3000)
    assert ckpt_lines(d) == [] and not (world[0].parent / 'ckpts').exists()
    assert go(world, end=6000) == d and seen == [0, 0] and log(d)[-1]['bytes'] > 5000


def test_run_yaml_is_written_once(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    """Carried on, further and in another place: what the run is stays as it was first written."""
    d = go(world, end=1000)
    before = (d / 'run.yaml').read_text()
    monkeypatch.setattr('platform.platform', lambda: 'another machine')
    assert go(world, end=6000) == d and go(world, end=6000, replay=True) == d
    assert (d / 'run.yaml').read_text() == before


def test_the_log_says_where_it_was_made_once_and_again_when_that_changes(world: tuple[Path, Path, Path],
                                                                         monkeypatch: pytest.MonkeyPatch):
    d = go(world, end=1000)
    first = events(d)
    assert set(first[0]['env']) == {'python', 'torch', 'device', 'gpu', 'platform', 'threads'}
    assert sum('env' in e for e in first) == 1
    go(world, end=3000)                                                    # carried on in the same place: no new line
    assert sum('env' in e for e in events(d)) == 1
    monkeypatch.setattr('platform.platform', lambda: 'another machine')
    go(world, end=3000, replay=True)                                       # elsewhere, but nothing added: no new line
    assert sum('env' in e for e in events(d)) == 1
    before = len(events(d))
    go(world, end=6000)
    added = events(d)[before:]
    assert added[0]['env']['platform'] == 'another machine' and sum('env' in e for e in added) == 1


def test_the_checkpoint_at_a_rung_is_kept(world: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch):
    """The rungs are 1000 and 10000 bytes: the checkpoints nearest below them are at 0 (none) and 9216."""
    seen = starts(monkeypatch)
    d = go(world, end=10_000, minutes=0.0)
    assert [c['bytes'] for c in ckpt_lines(d)] == [1024 * k for k in range(1, 10)] and ckpt_files(world) == [9216]
    d2 = go(fresh(world, 'again'), end=9300)
    go((d2.parent.parent, world[1], world[2]), end=9900)
    assert seen == [0, 0, 9216]


def test_a_checkpoint_is_sent_and_the_log_says_where(world: tuple[Path, Path, Path], hub: Path):
    d = go(world, end=3000, push='someone/ckpts')
    identity = yaml.safe_load((d / 'run.yaml').read_text())['identity']
    there = hub / 'someone' / 'ckpts' / identity / '2048.pt'
    digest = hashlib.sha256(there.read_bytes()).hexdigest()
    assert ckpt_lines(d) == [dict(bytes=2048, sha256=digest), dict(bytes=2048, sha256=digest, url=there.as_uri())]
    before = (d / 'log.jsonl').read_text()
    go(world, end=3000, push='someone/ckpts')                              # sent already: nothing more to say
    assert (d / 'log.jsonl').read_text() == before


def test_a_checkpoint_of_an_earlier_sitting_is_sent_later(world: tuple[Path, Path, Path], hub: Path):
    d = go(world, end=3000)
    assert not hub.exists()
    go(world, end=3000, push='someone/ckpts')
    assert [c.get('url', '')[:5] for c in ckpt_lines(d)] == ['', 'file:']


def test_a_run_is_carried_on_from_a_checkpoint_fetched(world: tuple[Path, Path, Path], hub: Path,
                                                       monkeypatch: pytest.MonkeyPatch):
    """The checkpoint is nowhere but in the repo it was sent to: with --pull the run starts from it all the same."""
    seen = starts(monkeypatch)
    d = go(world, end=3000, push='someone/ckpts')
    shutil.rmtree(world[0].parent / 'ckpts')
    assert go(world, end=6000, pull=True) == d and seen == [0, 2048]
    assert log(d) == log(go(fresh(world, 'straight'), end=6000))


def test_without_pull_a_missing_checkpoint_is_not_fetched(world: tuple[Path, Path, Path], hub: Path,
                                                          monkeypatch: pytest.MonkeyPatch):
    seen = starts(monkeypatch)
    go(world, end=3000, push='someone/ckpts')
    shutil.rmtree(world[0].parent / 'ckpts')
    go(world, end=6000)
    assert seen == [0, 0]


def test_a_send_that_fails_does_not_stop_the_run(world: tuple[Path, Path, Path], hub: Path,
                                                 monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    def upload(file: Path, repo: str, name: str) -> str:
        raise ConnectionError('no network')
    monkeypatch.setattr(remote, 'upload', upload)
    d = go(world, end=3000, push='someone/ckpts')
    assert log(d)[-1]['bytes'] > 2800 and all('url' not in c for c in ckpt_lines(d))
    assert 'was not sent to someone/ckpts: no network' in capsys.readouterr().err


def test_push_without_a_token_stops_before_anything_is_written(world: tuple[Path, Path, Path],
                                                               monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr('huggingface_hub.get_token', lambda: None)
    with pytest.raises(SystemExit, match='no Hugging Face token'):
        go(world, end=3000, push='someone/ckpts')
    assert not (world[0] / 'runs').exists()


def test_a_run_has_one_thread_whatever_the_machine_offers(world: tuple[Path, Path, Path]):
    torch.set_num_threads(4)
    d = go(world)
    assert torch.get_num_threads() == 1 and events(d)[0]['env']['threads'] == 1


def test_a_run_that_diverges_is_stopped_and_its_log_says_where(world: tuple[Path, Path, Path]) -> None:
    with pytest.raises(SystemExit, match='diverged'):
        go(world, 'blowup', end=10_000)
    [run_dir] = (world[0] / 'runs').iterdir()
    assert events(run_dir)[-1] == {'diverged': {'bytes': 1500}}
    assert log(run_dir)[-1]['bytes'] == 1412                               # the last log point before byte 1501
    assert all(e['bytes'] <= 1024 for e in ckpt_lines(run_dir))            # nothing kept of the block it broke in


def test_a_run_that_diverged_is_not_started_again(world: tuple[Path, Path, Path],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        go(world, 'blowup', end=10_000)
    [run_dir] = (world[0] / 'runs').iterdir()
    before, seen = events(run_dir), starts(monkeypatch)
    with pytest.raises(SystemExit, match='diverged after 1500 bytes'):
        go(world, 'blowup', end=10_000)
    assert seen == [] and events(run_dir) == before
    assert go(world, 'blowup', end=1000) == run_dir                        # up to where it was fine, it is the run
    with pytest.raises(SystemExit, match='diverged'):
        go(world, 'blowup', end=10_000, replay=True)                       # again from byte 0: the same, to the line
    assert events(run_dir) == before


TOKENS = '''
import torch


class Algorithm:
    """Works in tokens: counts how often each follows each, and makes a token of two that came one after the other
    three times. made: the tokens it has made, which a test reads."""
    vocabulary = 300

    def __init__(self, device: str, *, start: float = 1.0) -> None:
        self.table: torch.Tensor = torch.full((300, 300), start, dtype=torch.float64)
        self.pieces: list[str] = [chr(b) for b in range(256)]
        self.met: dict[str, int] = {}
        self.last: int = 0

    def predict(self) -> torch.Tensor:
        return self.table[self.last].log()

    def learn(self, token: torch.Tensor):
        whole = self.pieces[self.last] + self.pieces[int(token)]
        self.table[self.last, token] += 1
        self.last = int(token)
        self.met[whole] = self.met.get(whole, 0) + 1
        if self.met[whole] == 3 and len(self.pieces) < 300 and whole not in self.pieces:
            self.pieces.append(whole)
            return [(len(self.pieces) - 1, whole.encode('latin-1'))]

    def state_dict(self) -> dict:
        return dict(table=self.table, pieces=self.pieces, met=self.met, last=self.last)

    def load_state_dict(self, state: dict) -> None:
        self.table, self.pieces, self.met, self.last = state['table'], state['pieces'], state['met'], state['last']

    def cost(self) -> dict:
        return dict(flops_per_byte=1300.0)
'''


def test_a_run_in_tokens_is_carried_on_with_its_tokens(world: tuple[Path, Path, Path],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """To 3000, then on to 6000 from the checkpoint at 2048, which holds the tokens made by then: the log of a run
    that went straight to 6000."""
    (world[0] / 'algorithm.py').write_text(TOKENS)
    seen = starts(monkeypatch)
    d = go(world, end=3000)
    identity = yaml.safe_load((d / 'run.yaml').read_text())['identity']
    held = torch.load(world[0].parent / 'ckpts' / f'{identity}-2048.pt', weights_only=True)['vocabulary']
    assert held['size'] == 300 and len(held['pieces']) > 10
    assert go(world, end=6000) == d and seen == [0, 2048]
    assert log(d) == log(go(fresh(world, 'straight'), end=6000)) and log(d)[-1]['bytes'] > 5000


def test_the_count_of_flops_passes_on_the_changes_to_the_tokens(world: tuple[Path, Path, Path]) -> None:
    (world[0] / 'algorithm.py').write_text(TOKENS)
    assert log(go(world, end=3000, count_flops=True)) == log(go(fresh(world, 'plain'), end=3000))


def test_a_vocabulary_that_is_not_a_number_is_refused(world: tuple[Path, Path, Path]) -> None:
    (world[0] / 'algorithm.py').write_text(TOKENS.replace('vocabulary = 300', "vocabulary = 'gpt2'"))
    with pytest.raises(SystemExit, match='vocabulary must be a whole number'):
        go(world)
    assert not (world[0] / 'runs').exists()
