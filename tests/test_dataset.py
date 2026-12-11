"""A dataset is its yaml: the rungs and the hash of the bytes up to each. A file is accepted by its bytes, not its
name."""
import hashlib
from pathlib import Path
import pytest
import torch
import yaml
from harness.dataset import Dataset, load, read

ROOT = Path(__file__).parent.parent
RUNGS = [1000, 10_000]


def make(tmp_path: Path, length: int = 10_000, seed: int = 0) -> tuple[Dataset, Path, bytes]:
    """A small dataset: its yaml read back, a file of `length` of its bytes, and all of its bytes."""
    stream = torch.randint(0, 256, (RUNGS[-1],), generator=torch.Generator().manual_seed(seed), dtype=torch.uint8)
    raw = bytes(stream.tolist())
    rungs = [dict(bytes=n, sha256=hashlib.sha256(raw[:n]).hexdigest()) for n in RUNGS]
    (tmp_path / 'tiny.yaml').write_text(yaml.safe_dump(dict(name='tiny', source='made up', rungs=rungs)))
    (tmp_path / 'tiny').write_bytes(raw[:length])
    return read(tmp_path / 'tiny.yaml'), tmp_path / 'tiny', raw


def test_a_dataset_is_read_from_its_yaml(tmp_path: Path):
    d, _, _ = make(tmp_path)
    assert (d.name, d.source, [r.bytes for r in d.rungs]) == ('tiny', 'made up', RUNGS)
    assert set(RUNGS) <= set(d.points()) and d.points()[-1] == 10_000      # logged at every rung, up to the last


@pytest.mark.parametrize('end', [1, 500, 1000, 1001, 10_000])
def test_the_bytes_of_a_run_are_those_of_the_stream(tmp_path: Path, end: int):
    d, file, raw = make(tmp_path)
    data = load(d, file, end, 'cpu')
    assert data.dtype == torch.uint8 and bytes(data.tolist()) == raw[:end]


def test_a_run_is_checked_against_the_rung_that_covers_it(tmp_path: Path):
    d, _, _ = make(tmp_path)
    assert [d.covering(n).bytes for n in (1, 1000, 1001, 10_000)] == [1000, 1000, 10_000, 10_000]
    with pytest.raises(ValueError, match='no rung of 10001 bytes'):
        d.covering(10_001)


def test_a_shorter_file_serves_the_rungs_it_covers(tmp_path: Path):
    d, file, raw = make(tmp_path, length=2000)                             # as enwik8 is to enwik9
    assert bytes(load(d, file, 1000, 'cpu').tolist()) == raw[:1000]
    with pytest.raises(ValueError, match='has 2000 bytes'):
        load(d, file, 1001, 'cpu')


@pytest.mark.parametrize('at', [0, 999])
def test_a_file_with_other_bytes_is_refused(tmp_path: Path, at: int):
    d, file, raw = make(tmp_path)
    file.write_bytes(raw[:at] + bytes([raw[at] ^ 1]) + raw[at + 1:])       # one bit, anywhere up to the rung
    with pytest.raises(ValueError, match='is not tiny'):
        load(d, file, 10, 'cpu')                                           # though the run reads only 10 bytes


def test_rungs_out_of_order_are_refused(tmp_path: Path):
    rungs = [dict(bytes=n, sha256='x') for n in (10, 10)]
    (tmp_path / 'bad.yaml').write_text(yaml.safe_dump(dict(name='bad', source='s', rungs=rungs)))
    with pytest.raises(ValueError, match='rising order'):
        read(tmp_path / 'bad.yaml')


COMMITTED = {'enwik9': [10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9], 'babylm': [10 ** 6, 10 ** 7, 10 ** 8, 543_302_195]}
LOCAL = [('enwik9', 'enwik8', b'<medi'), ('enwik9', 'enwik9', b'<medi'), ('babylm', 'babylm', b'*COL:')]


@pytest.mark.parametrize('name', sorted(COMMITTED))
def test_the_datasets_as_committed(name: str):
    d = read(ROOT / 'datasets' / f'{name}.yaml')
    assert d.name == name and [r.bytes for r in d.rungs] == COMMITTED[name]
    assert all(len(r.sha256) == 64 for r in d.rungs) and d.points()[-1] == COMMITTED[name][-1]


def test_every_dataset_file_is_checked_here():
    assert sorted(p.stem for p in (ROOT / 'datasets').glob('*.yaml')) == sorted(COMMITTED)


@pytest.mark.parametrize('name,file,start', LOCAL)
def test_the_local_files_are_the_datasets(name: str, file: str, start: bytes):
    """Where the data is present: the file gives the first megabyte, with the hash the yaml records."""
    path = ROOT / 'data' / file
    if not path.exists():
        pytest.skip(f'no {path}')
    data = load(read(ROOT / 'datasets' / f'{name}.yaml'), path, 10 ** 6, 'cpu')
    assert len(data) == 10 ** 6 and bytes(data[:5].tolist()) == start
