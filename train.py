"""The one loop: hand the stream to an algorithm, score every prediction before its target is learned from.

    python train.py --config config/window_backprop_gpt_small.yaml algo.optimizer.lr=3e-4 device=cuda
    python train.py --resume runs/<run id> [end=2e7]
    python train.py --help                                                # every setting, and how they combine

Settings are read in settings.py; the run folder and the run as it goes (log, checkpoint, resume, final status) are
kept by rundir.py.
"""
import shlex, sys
import torch
import algorithms, data, metrics, rundir, settings


def main(argv):
    args, launch = settings.parse(argv)
    stream = data.Stream(args.data, start=args.start, end=args.end, device=args.device)
    torch.set_default_dtype(getattr(torch, args.dtype))                    # initial weights are drawn in this precision
    torch.manual_seed(args.seed)
    algo = algorithms.make(args.device, **args.algo)                       # before anything is written
    if args.graphs:
        algo = algorithms.Graphed(algo)
    command = shlex.join(['python', 'train.py', *argv])
    with rundir.Run(args, launch, algo, stream, command) as run:           # on --resume, restored to its checkpoint
        while not run.stopped:                                             # SIGTERM or SIGINT: stop after this update
            n = algo.next_n()                                              # bytes before the next update
            if run.pos + n + 1 > stream.end:
                break
            with metrics.phase('data'):
                x, y = stream.get(run.pos, n)
            with metrics.phase('predict'):
                logits = algo.predict(x)
            with metrics.phase('score'):
                run.score(n, metrics.bits(logits, y))                      # scored before the algorithm learns from y
            with metrics.phase('learn'):
                algo.learn(y)
            run.advance(n)                                                 # logs and checkpoints when due
    return run.dir                                                         # leaving the block wrote the final line


if __name__ == '__main__':
    print(main(sys.argv[1:]))
