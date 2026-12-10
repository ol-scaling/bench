"""The one loop: hand the stream to an algorithm, score every prediction before its target is learned from.

    python train.py --config config/window_backprop_gpt_small.yaml algo.optimizer.lr=3e-4 device=cuda
    python train.py --resume runs/<run id> [end=2e7]
    python train.py --help                                                # every setting, and how they combine

Settings are read in settings.py; the run folder (run.yaml, log, checkpoint, resume) is kept by rundir.py.
"""
import sys
import torch
import algorithms, data, metrics, rundir, settings


def main(argv):
    args = settings.parse(argv)
    stream = data.Stream(args.data, start=args.start, end=args.end, device=args.device)
    torch.set_default_dtype(getattr(torch, args.dtype))                    # initial weights are drawn in this precision
    torch.manual_seed(args.seed)
    algo = algorithms.make(args.device, **args.algo)                       # before anything is written
    if args.graphs:
        algo = algorithms.Graphed(algo)
    run = rundir.Run(args, algo, stream, argv)                             # on --resume, restored to its checkpoint
    try:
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
    except BaseException as e:
        run.fail(e)
        raise
    run.finish()
    return run.dir


if __name__ == '__main__':
    print(main(sys.argv[1:]))
