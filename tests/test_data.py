"""Test 1: the stream hands over every byte exactly once, in order, and the file matches its recorded hash."""
import os
import numpy as np
import pytest
import torch
from data import Stream
from prepare import sha256


def test_file_matches_meta(datadir):
    s = Stream('tiny', root=datadir)
    assert sha256(os.path.join(datadir, 'tiny', 'tiny.bin')) == s.meta['sha256']
    assert len(s.bytes) == s.meta['bytes']


@pytest.mark.parametrize('sizes', [[1], [7], [1, 5, 64, 3], [1000]])
def test_blocks_of_any_size_return_the_stream_once(datadir, sizes):
    s = Stream('tiny', root=datadir, start=10, end=5000)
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
    s = Stream('tiny', root=datadir, end=100)
    with pytest.raises(AssertionError):
        s.get(95, 5)
