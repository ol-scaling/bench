"""Settings of a run: defaults, then a YAML file, then key=value arguments.

    python train.py --config config/window_backprop_gpt_small.yaml algo.optimizer.lr=3e-4 device=cuda
    python train.py --config config/rtrl_rnn32.yaml algo.net.hidden=64 end=1e6
    python train.py --resume runs/<run id> [end=2e7]                      # continue a stopped run exactly
    python train.py --config runs/<run id>/run.yaml                       # a new run with exactly that run's settings

A YAML file can hold everything: the universal settings (listed below) at the top level, and the algorithm under
`algo:`, a nested dict: its name picks an algorithm in algorithms/, and the rest are its keyword arguments (nested ones, net
and optimizer, go on to models.make and to optimizers.make). Arguments override the file, each a key=value whose key
is a dotted path into the same structure (seed=1, algo.optimizer.lr=3e-4) and whose value is read as YAML, so lists and
null work (algo.optimizer.betas=[0.9,0.99]). OmegaConf merges the three and checks the universal settings against
Settings: an unknown name or a value of the wrong type is refused. The algorithm is built before anything is written,
so an unknown, missing or bad setting of its own stops the run before it starts. Every run writes
runs/<run id>/run.yaml (its commands and their code, settings, costs) beside its log and checkpoint.
"""
import argparse, os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Optional
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
import algorithms

RESUMABLE = {'end', 'device', 'graphs', 'log_every', 'ckpt_every', 'ckpt_minutes', 'wandb'}   # all a resume may change


def setting(default, help):
    return field(default=default, metadata=dict(help=help))


@dataclass
class Settings:
    """The settings of a run: the universal ones (the same for every algorithm), with their types, defaults and
    --help lines, and `algo`. dataclasses.asdict of it is what run.yaml saves as `config`."""
    data: str = setting('data/enwik8', 'the stream: any file, read as raw bytes')
    start: int = setting(0, 'first byte of the stream')
    end: Optional[int] = setting(None, 'stop at this byte; null = the end of the data')
    seed: int = setting(0, 'seeds the initial weights')
    device: str = setting('cpu', 'cpu, cuda, cuda:1, ...')
    dtype: Literal['float32', 'float64'] = setting('float32', 'precision of weights and states')
    graphs: bool = setting(False, 'replay each update as CUDA graphs after a few eager ones (same numbers; algorithms '
                                  'that allow it)')
    log_every: int = setting(100_000, 'bytes')
    ckpt_every: int = setting(10_000_000, 'bytes; 0 = never checkpoint, not even at the end')
    ckpt_minutes: float = setting(30, 'also checkpoint after this much wall-clock time')
    diverged_bpb: float = setting(0, 'stop, with status diverged, once a logged window is above this many bits per '
                                     'byte (0 = never)')
    diverged_after: int = setting(200_000, 'bytes before diverged_bpb applies (a window that is NaN stops the run at '
                                           'any point)')
    diverged_windows: int = setting(1, 'logged windows in a row above diverged_bpb before the run stops (one hard '
                                       'stretch is not divergence)')
    name: Optional[str] = setting(None, 'part of the run id; null = the algorithm')
    out: str = setting('runs', 'folder of run folders')
    wandb: Optional[str] = setting(None, 'also send each log line to this wandb project (log.jsonl stays the record); '
                                         'null = off')
    algo: dict[str, Any] = field(default_factory=dict, metadata=dict(help='the algorithm: its name and its own settings'))


@dataclass
class Launch:
    """How a run was launched. Not settings: they are not saved in run.yaml's config and no file can give them."""
    resume: Optional[str] = None                                           # the run folder to continue; None: a new run
    allow_dirty: bool = False                                              # run without a clean commit


WHOLE = [f.name for f in fields(Settings) if f.type in (int, Optional[int])]   # may be written like 1e6


def parser():
    lines = [f'  {f.name:18s}{f.metadata["help"]}' + ('' if f.name == 'algo' else f' (default: {f.default})')
             for f in fields(Settings)]
    p = argparse.ArgumentParser(prog='train.py', description=__doc__, epilog='settings:\n' + '\n'.join(lines),
                                formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument('--config', help='YAML file of settings (a template in config/, or a run.yaml)')
    p.add_argument('--resume', help='run folder to continue exactly')
    p.add_argument('--allow_dirty', action='store_true', help='run without a clean commit (saves the diff)')
    p.add_argument('settings', nargs='*', metavar='key=value', help='settings, over the file: seed=1 algo.optimizer.lr=3e-4')
    return p


def parse(argv):
    """(Settings, Launch) of a command. Settings: defaults, then the YAML file (--config, or the run's own run.yaml on
    --resume), then the arguments."""
    p = parser()
    a = p.parse_intermixed_args(argv)                                      # settings and flags in any order
    if a.config and a.resume:
        p.error('give --config or --resume, not both')
    if any('=' not in s for s in a.settings):
        p.error('settings are given as key=value')
    path = os.path.join(a.resume, 'run.yaml') if a.resume else a.config
    try:
        file = OmegaConf.load(path) if path else OmegaConf.create()
        if 'commands' in file:
            file = file.config                                             # a run.yaml: take its settings
        given_ = OmegaConf.merge(file, OmegaConf.from_dotlist(a.settings))
        for k in WHOLE:
            if isinstance(given_.get(k), float) and given_[k].is_integer():
                given_[k] = int(given_[k])
        cfg = OmegaConf.merge(OmegaConf.structured(Settings), given_)     # typed and checked here
    except OmegaConfBaseException as e:
        p.error(str(e).splitlines()[0])
    args = OmegaConf.to_object(cfg)                                        # a Settings
    if args.algo.get('name') not in algorithms.ALGORITHMS:
        p.error(f'algo.name must be one of {sorted(algorithms.ALGORITHMS)}, not {args.algo.get("name")!r}')
    if a.resume:
        saved = OmegaConf.to_container(file)
        changed = {k for k, v in asdict(args).items() if v != saved.get(k)} - RESUMABLE
        if changed:
            p.error(f'a resume may change only {sorted(RESUMABLE)}, not {sorted(changed)}')
    return args, Launch(resume=a.resume, allow_dirty=a.allow_dirty)
