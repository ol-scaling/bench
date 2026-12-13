"""Reference scores measured here: what the standard library's compressors make of each rung of a dataset.

    python -m harness.reference enwik9 [--data FILE]

A compressor reads the stream once and has nothing but what it has read, so the bits of its output over the bytes it
read are a score as a run's is: bits per byte over the first N bytes, from nothing. What is printed is the entries to
put under `references:` in datasets/<name>.yaml (the other entries there are numbers other people published). Nothing
here needs PyTorch.
"""
import argparse
import bz2
import hashlib
import lzma
import zlib
from pathlib import Path
from typing import Any, Callable
import yaml

REPO: Path = Path(__file__).resolve().parent.parent
BLOCK: int = 1 << 20                                                       # bytes read at a time
CODECS: dict[str, Callable[[], Any]] = {                                   # each at its strongest setting
    'gzip -9': lambda: zlib.compressobj(9, zlib.DEFLATED, 31),
    'bzip2 -9': lambda: bz2.BZ2Compressor(9),
    'xz -9e': lambda: lzma.LZMACompressor(preset=9 | lzma.PRESET_EXTREME),
}


def sizes(file: Path, rung: int, sha256: str) -> dict[str, int]:
    """The bytes each compressor makes of the first `rung` bytes of file, by its name. Those bytes must have the hash
    given: a score on another text is not a score on this one."""
    codecs = {name: make() for name, make in CODECS.items()}
    made, seen, left = dict.fromkeys(codecs, 0), hashlib.sha256(), rung
    with open(file, 'rb') as f:
        while left:
            block = f.read(min(BLOCK, left))
            if not block:
                raise ValueError(f'{file} has {rung - left} bytes; the rung is {rung}')
            seen.update(block)
            for name, codec in codecs.items():
                made[name] += len(codec.compress(block))
            left -= len(block)
    if seen.hexdigest() != sha256:
        raise ValueError(f'the first {rung} bytes of {file} do not have the hash recorded')
    return {name: made[name] + len(codec.flush()) for name, codec in codecs.items()}


def entries(dataset: str, file: Path, rungs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reference entries of a dataset, as its yaml holds them: one per compressor per rung the file reaches."""
    found = []
    for rung in rungs:
        if file.stat().st_size >= rung['bytes']:
            for name, size in sizes(file, rung['bytes'], rung['sha256']).items():
                found.append({
                    'name': name, 'kind': 'measured', 'bytes': rung['bytes'],
                    'bits_per_byte': round(8 * size / rung['bytes'], 4),
                    'note': f"Python's own, on the first {rung['bytes']} bytes alone: {size} bytes out.",
                    'source': f'python -m harness.reference {dataset}',
                })
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="What the standard library's compressors make of a dataset's rungs.")
    parser.add_argument('dataset', help='its name: datasets/<name>.yaml')
    parser.add_argument('--data', type=Path, help='the stream; data/<name> if not given')
    args = parser.parse_args()
    with open(REPO / 'datasets' / f'{args.dataset}.yaml') as f:
        rungs = yaml.safe_load(f)['rungs']
    found = entries(args.dataset, args.data or REPO / 'data' / args.dataset, rungs)
    print(yaml.safe_dump(found, sort_keys=False, width=110), end='')


if __name__ == '__main__':
    main()
