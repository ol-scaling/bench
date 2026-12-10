"""Test 1: the stream hands over every byte exactly once, in order, and names the file it read by its sha256."""
import hashlib, os
import numpy as np
import pytest
import torch
from data import Stream


def test_stream_names_its_file(datadir):
    s = Stream(os.path.join(datadir, 'tiny'))
    with open(os.path.join(datadir, 'tiny'), 'rb') as f:
        raw = f.read()
    assert s.name == 'tiny' and s.sha256 == hashlib.sha256(raw).hexdigest() and len(s.bytes) == len(raw)


@pytest.mark.parametrize('sizes', [[1], [7], [1, 5, 64, 3], [1000]])
def test_blocks_of_any_size_return_the_stream_once(datadir, sizes):
    s = Stream(os.path.join(datadir, 'tiny'), start=10, end=5000)
    pos, xs, ys, i = s.start, [], [], 0
    while pos + sizes[i % len(sizes)] + 1 <= s.end:
        n = sizes[i % len(sizes)]
        x, y = s.get(pos, n)
        assert torch.equal(x[1:], y[:-1])                                  # each target is the next input
        xs.append(x)
        ys.append(y)
        pos, i = pos + n, i + 1
    raw = torch.from_numpy(np.fromfile(s.path, dtype=np.uint8)[s.start:pos + 1].astype(np.int64))
    assert torch.equal(torch.cat(xs), raw[:-1])                            # inputs: every byte once, in order
    assert torch.equal(torch.cat(ys), raw[1:])                             # targets: every later byte once


def test_reading_past_the_end_is_refused(datadir):
    s = Stream(os.path.join(datadir, 'tiny'), end=100)
    with pytest.raises(AssertionError):
        s.get(95, 5)
