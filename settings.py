"""Settings of a run: defaults, then a YAML file, then flags; and the algorithm built from them.

    python train.py --config config/window_backprop_gpt_small.yaml --algo.optimizer.lr 3e-4 --device cuda
    python train.py --config config/rtrl_rnn32.yaml --algo.net.hidden 64 --end 1e6
    python train.py --resume runs/<run id> [--end 2e7]                    # continue a stopped run exactly
    python train.py --config runs/<run id>/run.yaml                       # a new run with exactly that run's settings

A YAML file can hold everything: the universal settings (the flags below) at the top level, and the algorithm under
`algo:`, a nested dict: its name picks an algorithm in algos/, and the rest are its keyword arguments (nested ones, net
and optimizer, go on to models.make and to optimizers.make). Flags override the file: universal settings by name
(--seed 1), anything in the algorithm by its dotted path (--algo.optimizer.lr 3e-4); the value is read as YAML, so lists
and null work (--algo.optimizer.betas [0.9,0.99]). The algorithm is built before anything is written, so an unknown,
missing or bad setting stops the run before it starts. Every run writes runs/<run id>/run.yaml (its commands and their
code, settings, costs) beside its log and checkpoint.
"""
import argparse, inspect, os, re
import yaml
import algos, models, optimizers

INVOCATION = {'config', 'resume', 'allow_dirty', 'help'}      # how a run was started, not what it is
NESTED = {'net': models.MODELS, 'optimizer': optimizers.OPTIMIZERS}  # nested settings whose name picks a class
RESUMABLE = {'end', 'device', 'graphs', 'log_every', 'ckpt_every', 'ckpt_minutes'}      # the only settings a resume may change


def count(s):
    """A whole number, which may be written like 1e6."""
    v = float(s)
    if not v.is_integer():
        raise argparse.ArgumentTypeError(f'not a whole number: {s}')
    return int(v)


class Help(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """--help keeps the line breaks of the description and shows every flag's default."""


class Loader(yaml.SafeLoader):
    """YAML, reading 1e-3 and 1e6 as numbers (plain YAML 1.1 wants 1.0e-3)."""


Loader.add_implicit_resolver('tag:yaml.org,2002:float', re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$'),
                             list('-+0123456789.'))


def parser():
    p = argparse.ArgumentParser(prog='train.py', description=__doc__, formatter_class=Help, allow_abbrev=False)
    p.add_argument('--config', help='YAML file of settings (a template in config/, or a run.yaml)')
    p.add_argument('--resume', help='run folder to continue exactly')
    p.add_argument('--allow_dirty', action='store_true', help='run without a clean commit (saves the diff)')
    g = p.add_argument_group('data')
    g.add_argument('--data', default='enwik8', help='dataset name, prepared by prepare.py')
    g.add_argument('--data_root', default='data', help='folder of prepared datasets')
    g.add_argument('--start', type=count, default=0, help='first byte of the stream')
    g.add_argument('--end', type=count, default=None, help='stop at this byte; None = the end of the data')
    g = p.add_argument_group('run')
    g.add_argument('--seed', type=int, default=0, help='seeds the initial weights')
    g.add_argument('--device', default='cpu', help='cpu, cuda, cuda:1, ...')
    g.add_argument('--dtype', choices=['float32', 'float64'], default='float32', help='precision of weights and states')
    g.add_argument('--graphs', action=argparse.BooleanOptionalAction, default=False,
                   help='replay each update as CUDA graphs after a few eager ones (same numbers; algorithms that allow it)')
    g.add_argument('--log_every', type=count, default=100_000, help='bytes')
    g.add_argument('--ckpt_every', type=count, default=10_000_000, help='bytes; 0 = never checkpoint, not even at the end')
    g.add_argument('--ckpt_minutes', type=float, default=30, help='also checkpoint after this much wall-clock time')
    g.add_argument('--diverged_bpb', type=float, default=0,
                   help='stop, with status diverged, once a logged window is above this many bits per byte (0 = never)')
    g.add_argument('--diverged_after', type=count, default=200_000,
                   help='bytes before --diverged_bpb applies (a window that is NaN stops the run at any point)')
    g.add_argument('--diverged_windows', type=int, default=1,
                   help='logged windows in a row above --diverged_bpb before the run stops (one hard stretch is not divergence)')
    g.add_argument('--name', default=None, help='part of the run id; None = the algorithm')
    g.add_argument('--out', default='runs', help='folder of run folders')
    return p


def overrides(rest, p):
    """--algo.a.b value  or  --algo.a.b=value  ->  [(['a', 'b'], value)], each value read as YAML."""
    out, i = [], 0
    while i < len(rest):
        flag, value = rest[i], None
        if not flag.startswith('--algo.'):
            p.error(f'unrecognized argument {flag} (algorithm settings are set as --algo.<path> <value>)')
        if '=' in flag:
            flag, value = flag.split('=', 1)
        elif i + 1 < len(rest):
            i, value = i + 1, rest[i + 1]
        else:
            p.error(f'{flag} needs a value')
        out.append((flag[len('--algo.'):].split('.'), yaml.load(value, Loader)))
        i += 1
    return out


def read_yaml(path):
    with open(path) as f:
        d = yaml.load(f, Loader) or {}
    return d['config'] if 'commands' in d else d                           # a run.yaml: take its settings


def parse(argv):
    """Settings: defaults, then the YAML file (--config, or the run's own run.yaml on --resume), then the flags."""
    p = parser()
    first, _ = p.parse_known_args(argv)
    if first.config and first.resume:
        p.error('give --config or --resume, not both')
    path = os.path.join(first.resume, 'run.yaml') if first.resume else first.config
    file = read_yaml(path) if path else {}
    algo = dict(file.get('algo') or {})
    universal = {k: v for k, v in file.items() if k != 'algo'}
    known = set(vars(p.parse_args([]))) - INVOCATION
    for k in universal:
        if k not in known:
            p.error(f'{path}: unknown setting {k!r}')
    # the file's settings go in as flags ahead of the command's own, so argparse types and checks them and the command wins
    p.set_defaults(**{k: None for k, v in universal.items() if v is None})
    from_file = [a for k, v in universal.items() if v is not None
                 for a in ((f'--{k}',) if v is True else (f'--no-{k}',) if v is False else (f'--{k}', str(v)))]
    args, rest = p.parse_known_args(from_file + argv)
    for keys, value in overrides(rest, p):
        d = algo
        for k in keys[:-1]:
            d[k] = d = dict(d.get(k) or {})
        d[keys[-1]] = value
    if algo.get('name') not in algos.ALGOS:
        p.error(f'algo.name must be one of {sorted(algos.ALGOS)}, not {algo.get("name")!r}')
    args.algo = algo
    if first.resume:
        changed = {k for k, v in given(args).items() if v != file.get(k)} - RESUMABLE
        if changed:
            p.error(f'a resume may change only {sorted(RESUMABLE)}, not {sorted(changed)}')
    return args


def given(args):
    """Every setting as given (the defaults of the algorithm's arguments are not written out here; see resolved)."""
    return {k: v for k, v in vars(args).items() if k not in INVOCATION}


def resolve(cls, kw):
    """kw with every keyword default of cls's constructor written out (and of its base classes', which it passes on);
    a nested setting that names a net or an optimiser is resolved by that class the same way."""
    out = {}
    for c in reversed(cls.__mro__):
        if '__init__' in vars(c):
            for k, p in inspect.signature(c.__init__).parameters.items():
                if p.kind is p.KEYWORD_ONLY and p.default is not p.empty:
                    out[k] = list(p.default) if isinstance(p.default, tuple) else p.default
    out.update(kw)
    for k, registry in NESTED.items():
        if isinstance(out.get(k), dict) and out[k].get('name') in registry:
            name = out[k]['name']
            out[k] = dict(name=name, **resolve(registry[name], {a: v for a, v in out[k].items() if a != 'name'}))
    return out


def resolved(args):
    """Every setting, the algorithm's defaults written out: two runs with the same resolved settings and commit are the
    same run, however their settings were given."""
    name = args.algo['name']
    algo = resolve(algos.ALGOS[name], {k: v for k, v in args.algo.items() if k != 'name'})
    return dict(given(args), algo=dict(name=name, **algo))


def build(args):
    """The algorithm, from its settings: name picks the class, the rest are its keyword arguments."""
    kw = {k: v for k, v in args.algo.items() if k != 'name'}
    algo = algos.ALGOS[args.algo['name']](args.device, **kw)
    return algos.Graphed(algo) if args.graphs else algo
