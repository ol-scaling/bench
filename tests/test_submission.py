"""A submission is read from its folder: its class, its configs, and the hash of its code that names it."""
from pathlib import Path
import pytest
import torch
from harness.api import Line
from harness.loop import run
from harness.submission import Submission, load

UNIFORM = '''
import torch


class Algorithm:
    """Predicts every byte equally likely. width and lr do nothing but be hyperparameters."""
    def __init__(self, device: str, *, width: int, lr: float = 0.0) -> None:
        self.device, self.width, self.lr = device, width, lr

    def predict(self) -> torch.Tensor:
        return torch.zeros(256, device=self.device)

    def learn(self, byte: torch.Tensor) -> None:
        pass

    def cost(self) -> dict:
        return dict(flops_per_byte=float(self.width))
'''


def write(tmp_path: Path, name: str, code: str, **configs: str) -> Path:
    """A submission folder called name, holding this algorithm.py and these configs (name -> YAML text)."""
    folder = tmp_path / name
    (folder / 'configs').mkdir(parents=True)
    (folder / 'algorithm.py').write_text(code)
    for config, text in configs.items():
        (folder / 'configs' / f'{config}.yaml').write_text(text)
    return folder


def test_a_submission_loads_builds_and_runs(tmp_path: Path):
    s = load(write(tmp_path, 'uniform', UNIFORM, small='width: 4\n'))
    assert isinstance(s, Submission) and s.name == 'uniform'
    algo = s.build('cpu', s.config('small'))
    assert (getattr(algo, 'width'), getattr(algo, 'device')) == (4, 'cpu')   # on the device the harness names
    out: list[Line] = []
    run(algo, torch.zeros(100, dtype=torch.uint8), [100], out.append)
    assert out == [dict(bytes=100, bits=pytest.approx(800.0), flops=pytest.approx(400.0))]


def test_config_numbers_are_numbers(tmp_path: Path):
    s = load(write(tmp_path, 'uniform', UNIFORM, a='width: 8\nlr: 1e-3\n', empty=''))
    assert s.config('a') == dict(width=8, lr=1e-3) and isinstance(s.config('a')['lr'], float)
    assert s.config('empty') == {}                                         # an empty file is no hyperparameters
    with pytest.raises(TypeError):
        s.build('cpu', s.config('empty'))                                  # and width is required
    with pytest.raises(TypeError):
        s.build('cpu', dict(width=1, lrr=0.1))                                 # an unknown name is refused by the class


def test_a_submission_is_named_by_its_code(tmp_path: Path):
    a = load(write(tmp_path / 'x', 'one', UNIFORM))
    b = load(write(tmp_path / 'y', 'two', UNIFORM, extra='width: 1\n'))    # another folder, another config: same code
    c = load(write(tmp_path / 'z', 'one', UNIFORM + '\n# changed\n'))
    assert a.code == b.code != c.code and len(a.code) == 64
    assert (a.name, b.name) == ('one', 'two')


def test_two_submissions_keep_their_own_classes(tmp_path: Path):
    a = load(write(tmp_path, 'a', UNIFORM))
    b = load(write(tmp_path, 'b', UNIFORM.replace('float(self.width)', '7.0')))
    assert a.algorithm is not b.algorithm
    assert a.build('cpu', dict(width=2)).cost() == dict(flops_per_byte=2.0)
    assert b.build('cpu', dict(width=2)).cost() == dict(flops_per_byte=7.0)


@pytest.mark.parametrize('line,name', [('import harness.loop', 'harness'), ('from harness import api', 'harness'),
                                       ('import numpy as np', 'numpy'), ('from . import helper', r'\.'),
                                       ('from submissions.other import algorithm', 'submissions'),
                                       ('import os', 'os'), ('from pathlib import Path', 'pathlib'),
                                       ('import urllib.request', 'urllib'), ('import subprocess', 'subprocess'),
                                       ('import multiprocessing', 'multiprocessing'), ('import io, sys', 'io, sys')])
def test_a_submission_imports_only_torch_and_modules_that_compute(tmp_path: Path, line: str, name: str):
    with pytest.raises(ImportError, match=f'imports {name}'):
        load(write(tmp_path, 'needy', line + '\n' + UNIFORM))
    load(write(tmp_path, 'fine', 'import math, dataclasses, random\nimport torch.nn.functional as F\n' + UNIFORM))


@pytest.mark.parametrize('line,name', [('future = open("data/enwik9", "rb").read()', 'open'),
                                       ('x = eval("1 + 1")', 'eval'), ('os = __import__("os")', '__import__'),
                                       ('weights = torch.load("weights.pt")', 'load'),
                                       ('net = torch.hub.load("someone/repo", "net")', 'hub, load'),
                                       ('import torch.multiprocessing as mp', 'multiprocessing'),
                                       ('from torch import hub', 'hub'),
                                       ('from torch.utils.cpp_extension import load_inline', 'cpp_extension')])
def test_a_submission_may_not_read_files_reach_out_or_start_processes(tmp_path: Path, line: str, name: str):
    with pytest.raises(ImportError, match=f'uses {name}:'):
        load(write(tmp_path, 'reaching', line + '\n' + UNIFORM))
    load(write(tmp_path, 'fine', 'state = dict(load_state_dict=1)\nopened = loaded = saved = 0\n' + UNIFORM))


@pytest.mark.parametrize('code,message', [('x = 1\n', 'must define a class called Algorithm'),
                                          (UNIFORM.replace('def learn', 'def learns'), 'has no learn'),
                                          (UNIFORM.replace('def cost', 'def costs'), 'has no cost')])
def test_a_file_without_the_api_is_refused(tmp_path: Path, code: str, message: str):
    with pytest.raises(TypeError, match=message):
        load(write(tmp_path, 'bad', code))
