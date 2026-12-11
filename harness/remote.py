"""Checkpoints kept somewhere else as well: sent to a Hugging Face repo, and fetched back from their address.

Sending needs a token that may write to the repo, which the Hugging Face library finds by itself: the HF_TOKEN
environment variable, or the one `huggingface-cli login` saved. It is never read from a file of this repo. A
checkpoint is sent in the background, by one thread, one file at a time, so a run does not wait for it; a file that
could not be sent is reported and the run goes on. Anyone may send to a repo of their own: the address goes in the
run's log beside the file's hash, and the hash is what a file fetched from anywhere is checked against.

Fetching is a plain download of that address and needs no token for a public repo.
"""
import os
import queue
import shutil
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Callable, Optional


def check(repo: str) -> None:
    """Stop now, before any work, if there is no token to send with."""
    from huggingface_hub import get_token
    if get_token() is None:
        sys.exit(f'--push {repo}: no Hugging Face token. Set HF_TOKEN, or run `huggingface-cli login`, with a token '
                 'that may write to that repo')


def upload(file: Path, repo: str, name: str) -> str:
    """Send file to the model repo `repo` as `name`; returns its address."""
    from huggingface_hub import HfApi, hf_hub_url
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()                                                # they would fill the run's output
    HfApi().upload_file(path_or_fileobj=str(file), path_in_repo=name, repo_id=repo, commit_message=f'checkpoint {name}')
    return hf_hub_url(repo, name)


def fetch(url: str, file: Path) -> None:
    """Download url to file: whole, or not at all."""
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.part')
    with urllib.request.urlopen(url) as response, open(tmp, 'wb') as f:
        shutil.copyfileobj(response, f)
    os.replace(tmp, file)


class Pusher:
    """Sends checkpoints to `repo` one after another, off the run's own thread. sent(bytes, sha256, url) is called
    for each that arrived."""
    def __init__(self, repo: str) -> None:
        self.repo: str = repo
        self.sent: Callable[[int, str, str], None] = lambda at, digest, url: None
        self.jobs: queue.Queue[Optional[tuple[Path, str, int, str]]] = queue.Queue()
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def push(self, file: Path, name: str, at: int, digest: str) -> None:
        self.jobs.put((file, name, at, digest))

    def work(self) -> None:
        while (job := self.jobs.get()) is not None:
            file, name, at, digest = job
            try:
                self.sent(at, digest, upload(file, self.repo, name))
            except Exception as error:                                     # whatever it is, the run matters more
                print(f'the checkpoint at {at} bytes was not sent to {self.repo}: {error}', file=sys.stderr)

    def close(self) -> None:
        """Wait for what is still to be sent."""
        self.jobs.put(None)
        self.thread.join()
