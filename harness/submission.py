"""A submission, read from its folder:

    submissions/<name>/
      algorithm.py            defines the class Algorithm (harness/api.py says what it must have)
      configs/<config>.yaml   hyperparameters: the keyword arguments Algorithm is built with

algorithm.py is complete in itself: it may import Python's standard library and PyTorch, and nothing else, so not the
harness and not another submission. Its import statements are checked before it is run (a check of what is written,
not a sandbox). A submission is known by the sha256 of algorithm.py: the same code is the same submission whatever its
folder is called, and a changed file is another one.
"""
import ast
import hashlib
import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
from harness.api import Algorithm

METHODS: tuple[str, ...] = ('predict', 'learn', 'cost')                    # what the harness calls
ALLOWED: frozenset[str] = frozenset(sys.stdlib_module_names) | {'torch'}   # what a submission may import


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


def load(folder: Path) -> Submission:
    """The submission in folder. Running its algorithm.py is what defines the class, so this runs the file."""
    folder = Path(folder)
    path = folder / 'algorithm.py'
    source = path.read_bytes()
    refused = sorted(imports(source.decode()) - ALLOWED)
    if refused:
        raise ImportError(f'{path} imports {", ".join(refused)}: a submission may import only the standard library '
                          'and torch')
    code = hashlib.sha256(source).hexdigest()
    module_name = f'submission_{code[:16]}'                                # by its code: no two share a module
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot read {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module                                      # the file may look itself up
    spec.loader.exec_module(module)
    algorithm = getattr(module, 'Algorithm', None)
    if not isinstance(algorithm, type):
        raise TypeError(f'{path} must define a class called Algorithm')
    missing = [m for m in METHODS if not callable(getattr(algorithm, m, None))]
    if missing:
        raise TypeError(f'{path}: Algorithm has no {", ".join(missing)}')
    return Submission(name=folder.name, folder=folder, code=code, algorithm=algorithm)
