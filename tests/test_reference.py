"""The measured references: what the standard library's compressors make of a rung, on the bytes the rung names."""
import bz2
import hashlib
import lzma
from pathlib import Path
from typing import Any
import pytest
from harness import reference

TEXT: bytes = b'the cat sat on the mat. ' * 400                           # 9600 bytes


def rungs(*lengths: int) -> list[dict[str, Any]]:
    return [{'bytes': n, 'sha256': hashlib.sha256(TEXT[:n]).hexdigest()} for n in lengths]


def stream(folder: Path) -> Path:
    file = folder / 'stream'
    file.write_bytes(TEXT)
    return file


def test_the_sizes_are_those_of_the_first_bytes_alone(tmp_path: Path) -> None:
    [rung] = rungs(5000)
    got = reference.sizes(stream(tmp_path), 5000, rung['sha256'])
    assert got['bzip2 -9'] == len(bz2.compress(TEXT[:5000], 9))
    assert got['xz -9e'] == len(lzma.compress(TEXT[:5000], preset=9 | lzma.PRESET_EXTREME))
    assert 0 < got['gzip -9'] < 500                                        # a text that repeats takes few bytes


def test_bytes_that_are_not_the_rungs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='hash'):
        reference.sizes(stream(tmp_path), 5000, 'not the hash')
    with pytest.raises(ValueError, match='9600 bytes'):
        reference.sizes(stream(tmp_path), 20000, 'x')


def test_an_entry_per_compressor_per_rung_the_file_reaches(tmp_path: Path) -> None:
    found = reference.entries('toy', stream(tmp_path), rungs(1000, 9600) + [{'bytes': 10 ** 6, 'sha256': 'x'}])
    assert [(e['name'], e['bytes']) for e in found] == [(c, n) for n in (1000, 9600) for c in reference.CODECS]
    assert all(e['kind'] == 'measured' and 0 < e['bits_per_byte'] < 8 for e in found)
    assert found[0]['source'] == 'python -m harness.reference toy'


def test_it_needs_no_pytorch() -> None:
    assert 'torch' not in Path(reference.__file__).read_text().replace('PyTorch', '')
