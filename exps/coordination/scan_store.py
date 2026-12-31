"""Atomic publication of ordinary PyTorch checkpoints and text files."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def _replace(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            yield fp
            fp.close()
            os.replace(temp, path)
        finally:
            fp.close()
            temp.unlink(missing_ok=True)


def write_text(path: Path, text: str):
    with _replace(path) as fp:
        fp.write(text.encode("utf-8"))


def save_checkpoint(path: Path, state: dict):
    with _replace(path) as fp:
        torch.save(state, fp)


def load_checkpoint(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)
