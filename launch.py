"""Turn an experiment file into one train.py command per run.

    python launch.py config/exp_ladder.py            print the commands
    python launch.py config/exp_ladder.py --local    run them here, one after another

An experiment file defines `base` (config files every run uses) and `runs` (a list of dicts of settings, nested by
section). Each run becomes `python train.py <base files> --section.key=value ...`; train.py writes that exact command to
the run's cmd.txt. Commit the experiment file before launching, so each run's commit also pins the experiment.
"""
import shlex, subprocess, sys


def commands(path):
    ns = {}
    with open(path) as f:
        exec(f.read(), ns)
    out = []
    for run in ns['runs']:
        flags = [f'--{section}.{k}={v!r}' if isinstance(v, str) else f'--{section}.{k}={v}'
                 for section, d in run.items() for k, v in d.items()]
        out.append(['python', 'train.py', *ns.get('base', []), *flags])
    return out


if __name__ == '__main__':
    for cmd in commands(sys.argv[1]):
        print(shlex.join(cmd))
        if '--local' in sys.argv:
            subprocess.run([sys.executable, *cmd[1:]], check=True)
