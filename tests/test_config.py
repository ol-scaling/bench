"""Settings: a YAML file gives everything, key=value arguments override it (the algorithm's by dotted path), and
the algorithm's constructor decides what it accepts. Anything unknown, missing or malformed fails before a run starts."""
import glob, os
from dataclasses import asdict
import pytest
import yaml
import algorithms, settings, train


def parse(argv):
    return settings.parse(argv)[0]                                         # the Settings; not how it was launched


def build(args):
    return algorithms.make(args.device, **args.algo)


def write(tmp_path, d):
    p = tmp_path / 'c.yaml'
    p.write_text(yaml.safe_dump(d))
    return str(p)


def test_templates_build_and_arguments_override_them():
    a = parse(['--config', 'config/window_backprop_gpt_small.yaml', 'algo.optimizer.lr=3e-4',
                        'algo.next_n=1', 'seed=3'])
    assert (a.algo['net']['n_layer'], a.algo['optimizer']['lr'], a.algo['next_n'], a.seed) == (4, 3e-4, 1, 3)
    for t in sorted(glob.glob('config/*.yaml')):                            # every template, its net made small
        small = ['algo.net.hidden=8'] + (['algo.net.fan_in=2'] if 'sparse' in t else [])
        a = parse(['--config', t] + (small if 'rnn' in t else []))
        assert isinstance(a.algo['optimizer']['lr'], float)
        build(a)


def test_numbers_are_read_as_numbers(tmp_path):
    p = tmp_path / 'c.yaml'
    p.write_text('end: 1e6\nalgo: {name: rtrl, optimizer: {lr: 1e-3}}\n')   # plain YAML would read both as strings
    a = parse(['--config', str(p), 'algo.optimizer.betas=[0.5, 0.6]'])
    assert a.end == 1_000_000 and a.algo['optimizer'] == dict(lr=1e-3, betas=[0.5, 0.6])
    assert parse(['algo.name=bptt', 'algo.T=null']).algo['T'] is None


RTRL = dict(name='rtrl', net=dict(name='rnn', hidden=4, cell='tanh'), next_n=1, optimizer=dict(name='adamw', lr=1e-3))


def changed(path, value):
    """RTRL with one setting changed, or removed (value None)."""
    root = d = yaml.safe_load(yaml.safe_dump(RTRL))
    *keys, last = path.split('.')
    for k in keys:
        d = d[k]
    if value is None:
        del d[last]
    else:
        d[last] = value
    return root


def test_a_complete_config_builds(tmp_path):
    build(parse(['--config', write(tmp_path, dict(algo=RTRL))]))


@pytest.mark.parametrize('path,value', [('net.n_layer', 2),          # not an argument of the net
                                        ('lrr', 1e-3),               # not an argument of the algorithm
                                        ('optimizer.lrr', 1e-3),     # not an argument of the optimiser
                                        ('next_n', None),            # required
                                        ('optimizer.lr', None),      # required
                                        ('net.cell', 'lstm'),        # no such cell
                                        ('net.name', 'lstm'),        # no such net
                                        ('net.name', 'gpt'),         # a net RTRL does not train
                                        ('optimizer.name', 'adam'),  # no such optimiser
                                        ('optimizer.schedule', 'cosine')])
def test_a_bad_algorithm_setting_fails_before_the_run(tmp_path, path, value):
    with pytest.raises((TypeError, ValueError)):
        build(parse(['--config', write(tmp_path, dict(algo=changed(path, value)))]))


@pytest.mark.parametrize('bad', [dict(seeds=3), dict(dtype='float16'), dict(algo=dict(name='lstm')), dict(end=10.5)])
def test_bad_yaml_is_refused(tmp_path, bad):
    with pytest.raises(SystemExit):
        parse(['--config', write(tmp_path, dict(dict(algo=RTRL), **bad))])


@pytest.mark.parametrize('argv', [['end=10.5'], ['seed=x'], ['algo.name=lstm'], ['lr=0.1'], ['algo.next_n'],
                                  ['--seed', '1'], ['--algo.next_n', '2']])           # settings are key=value
def test_bad_arguments_are_refused(argv):
    with pytest.raises(SystemExit):
        parse(['algo.name=rtrl', *argv])


def test_a_bad_run_leaves_no_folder(tmp_path, datadir):
    out = tmp_path / 'runs'
    with pytest.raises(TypeError):
        train.main(['--config', write(tmp_path, dict(algo=changed('optimizer.lrr', 1e-3))), f"data={os.path.join(datadir, 'tiny')}",
                     f'out={out}', '--allow_dirty'])
    assert not out.exists()


def test_resume_may_change_only_where_to_stop(tmp_path):
    d = tmp_path / 'run'
    d.mkdir()
    config = asdict(parse(['--config', write(tmp_path, dict(algo=RTRL))]))
    (d / 'run.yaml').write_text(yaml.safe_dump(dict(commands=['x'], config=config)))
    assert parse(['--resume', str(d), 'end=5000']).end == 5000
    for change in (['algo.optimizer.lr=0.5'], ['seed=1'], ['--config', 'config/rtrl_rnn32.yaml']):
        with pytest.raises(SystemExit):
            parse(['--resume', str(d), *change])


def test_an_algorithm_refuses_a_net_of_the_wrong_kind(tmp_path):
    gpt = dict(name='gpt', n_layer=1, n_head=1, n_embd=8, context=4)       # a valid net, but not a recurrent one
    with pytest.raises(ValueError, match='trains a RecurrentNet'):
        build(parse(['--config', write(tmp_path, dict(algo=dict(RTRL, net=gpt)))]))
