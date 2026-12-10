"""The log of a run: log.jsonl, one JSON object per line, appended as the run goes; and, when asked, a mirror on wandb.

Every `interval` line is a point of the run's curve (bytes, area, bits per byte, FLOPs, updates, wall time, and where
the time went); the last line is `final`, with the run's status. A file without a final line is a run still going, or
one that was killed. Appending a line at a time means a reader sees every finished interval and a crash loses nothing
already written.

log.jsonl is the record: bench.py, resume and the tests read only it. The mirror (the setting wandb=<project>) sends
each line to wandb as well, for a live view: a wandb run with the run folder's name, its settings as the config, and
bytes as the x axis. wandb keeps its own files in the run folder (wandb/). A resume continues the same wandb run.
Each line is logged at step = its bytes, and wandb ignores a step it already has, so the lines a resume writes again
(those after the checkpoint) are not doubled there: they are the same numbers, the run being exact.
Without a network, set WANDB_MODE=offline and upload later with `wandb sync`.
"""
import json, os

NOT_METRICS = ('kind', 'status', 'error')                                  # of a line: text, not numbers to plot


class Logger:
    def __init__(self, folder, wandb_project=None, config=None):
        """folder: the run folder, whose log.jsonl this is. wandb_project: mirror to this wandb project (None: no
        mirror), with config (a dict) as the run's config."""
        self.path, self.mirror = os.path.join(folder, 'log.jsonl'), None
        if wandb_project:
            import wandb                                                   # only a mirrored run needs it
            run_id = os.path.basename(os.path.abspath(folder))
            self.mirror = wandb.init(project=wandb_project, id=run_id, name=run_id, dir=folder, config=config,
                                     resume='allow')
            self.mirror.define_metric('*', step_metric='bytes')

    def write(self, line):
        """Append one line (a dict). The final line also ends the mirror, with the run's status in its summary."""
        with open(self.path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        if self.mirror is not None:
            self.mirror.log({k: v for k, v in line.items() if k not in NOT_METRICS}, step=line['bytes'])
            if line['kind'] == 'final':
                self.mirror.summary['status'] = line['status']
                self.mirror.finish(exit_code=0 if line['status'] == 'done' else 1)
                self.mirror = None

    def rewind(self, nbytes):
        """Keep only the interval lines up to nbytes scored: on resume, what was logged after the checkpoint (and the
        final line) goes, so the log continues as that of a run that never stopped."""
        with open(self.path) as f:
            keep = [l for l in map(json.loads, f) if l['kind'] == 'interval' and l['bytes'] <= nbytes]
        with open(self.path + '.tmp', 'w') as f:
            f.writelines(json.dumps(l) + '\n' for l in keep)
        os.replace(self.path + '.tmp', self.path)
