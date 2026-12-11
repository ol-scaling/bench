"""A submission, read from its folder:

    submissions/<name>/
      algorithm.py            defines the class Algorithm (harness/api.py says what it must have)
      configs/<config>.yaml   hyperparameters: the keyword arguments Algorithm is built with

algorithm.py is complete in itself. It may import PyTorch and a few modules of Python's standard library that only
compute (ALLOWED), and nothing else: not the harness, not another submission, and nothing that reads files, reaches
the network or starts processes. For the same reason it may not use the names in NAMES (open, eval, ...) or those
parts of PyTorch that do such things (PARTS: torch.load, torch.hub, ...). So a submission cannot read the stream it
is scored on, or anything made beforehand, by any ordinary means. This is checked in what is written, before the file
is run. Code written to get round it (getattr and a name put together) would show as such to a reader, and is met
again when it runs: harness/guard.py refuses the action itself.

A submission is known by the sha256 of algorithm.py: the same code is the same submission whatever its folder is
called, and a changed file is another one.
"""
import ast
import hashlib
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
from harness import guard
from harness.api import Algorithm

METHODS: tuple[str, ...] = ('predict', 'learn', 'cost')                    # what the harness calls
ALLOWED: frozenset[str] = frozenset({                                      # what a submission may import
    'torch', '__future__', 'abc', 'bisect', 'collections', 'copy', 'dataclasses', 'enum', 'functools', 'heapq',
    'itertools', 'math', 'numbers', 'operator', 'random', 'statistics', 'typing'})
NAMES: frozenset[str] = frozenset({'open', 'exec', 'eval', 'compile', '__import__', 'input', 'breakpoint'})
PARTS: frozenset[str] = frozenset({                                        # of PyTorch: files, network, processes
    'load', 'save', 'from_file', 'serialization', 'hub', 'model_zoo', 'multiprocessing', 'distributed',
    'cpp_extension'})


class Loader(yaml.SafeLoader):
    """YAML, reading 1e-3 and 1e6 as numbers (plain YAML wants 1.0e-3)."""


Loader.add_implicit_resolver('tag:yaml.org,2002:float', re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$'),
                             list('-+0123456789.'))


@dataclass(frozen=True)
class Submission:
    name: str                                                              # its folder's name
    folder: Path
    code: str                                                              # sha256 of algorithm.py
    algorithm: type[Algorithm]                                             # the class algorithm.py defines

    def config(self, name: str) -> dict[str, Any]:
        """The hyperparameters in configs/<name>.yaml."""
        with open(self.folder / 'configs' / f'{name}.yaml') as f:
            config = yaml.load(f, Loader) or {}
        if not isinstance(config, dict):
            raise ValueError(f'{self.name}: config {name} must be a mapping of names to values')
        return config

    def build(self, device: str, config: dict[str, Any]) -> Algorithm:
        """The algorithm on device (the one the harness chose), with these hyperparameters."""
        with guard.watch():
            return self.algorithm(device, **config)


def imports(source: str) -> set[str]:
    """The modules a file's import statements name, each by its first part (torch.nn -> torch; relative -> '.')."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add('.' if node.level else (node.module or '').split('.')[0])
    return names


def uses(source: str) -> set[str]:
    """What a file names that a submission may not use: the names in NAMES, and the parts of PyTorch in PARTS,
    whether reached as an attribute (torch.load) or imported (import torch.hub; from torch import hub)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in NAMES:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in PARTS:
            found.add(node.attr)
        elif isinstance(node, ast.Import):
            found |= {part for a in node.names for part in a.name.split('.')[1:] if part in PARTS}
        elif isinstance(node, ast.ImportFrom):
            found |= {part for part in (node.module or '').split('.')[1:] if part in PARTS}
            found |= {a.name for a in node.names if a.name in PARTS}
    return found


def load(folder: Path) -> Submission:
    """The submission in folder. Running its algorithm.py is what defines the class, so this runs the file."""
    folder = Path(folder)
    path = folder / 'algorithm.py'
    source = path.read_bytes()
    refused = sorted(imports(source.decode()) - ALLOWED)
    if refused:
        raise ImportError(f'{path} imports {", ".join(refused)}: a submission may import only torch and '
                          f'{", ".join(sorted(ALLOWED - {"torch", "__future__"}))}')
    used = sorted(uses(source.decode()))
    if used:
        raise ImportError(f'{path} uses {", ".join(used)}: a submission may not read files, reach the network, start '
                          'processes or run code it builds')
    code = hashlib.sha256(source).hexdigest()
    module_name = f'submission_{code[:16]}'                                # by its code: no two share a module
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module                                      # the file may look itself up
    compiled = compile(source, str(path), 'exec')
    with guard.watch():
        exec(compiled, module.__dict__)
    algorithm = getattr(module, 'Algorithm', None)
    if not isinstance(algorithm, type):
        raise TypeError(f'{path} must define a class called Algorithm')
    missing = [m for m in METHODS if not callable(getattr(algorithm, m, None))]
    if missing:
        raise TypeError(f'{path}: Algorithm has no {", ".join(missing)}')
    return Submission(name=folder.name, folder=folder, code=code, algorithm=algorithm)
