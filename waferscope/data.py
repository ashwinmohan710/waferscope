"""The labelled WM-811K wafers and how a wafer map becomes model input."""

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MIRROR = "https://huggingface.co/datasets/lslattery/wafer-defect-detection/resolve/main/"
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
SIZE = 48


def fetch() -> None:
    DATA.mkdir(exist_ok=True)
    for split in ("train", "valid", "test"):
        path = DATA / f"{split}.pkl"
        if not path.exists():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{MIRROR}{split}.pkl", partial)
            partial.rename(path)


def fingerprint(wafer: np.ndarray) -> str:
    return hashlib.sha1(str(wafer.shape).encode() + wafer.tobytes()).hexdigest()


def load(split: str) -> tuple[list[np.ndarray], np.ndarray]:
    # pickle can run code: only load the files fetch() downloads.
    frame = pd.read_pickle(DATA / f"{split}.pkl")
    maps = [np.asarray(m, dtype=np.uint8) for m in frame["waferMap"]]
    labels = np.array([CLASSES.index(str(t)) for t in frame["failureType"]])
    return maps, labels


def replay_order(count: int) -> np.ndarray:
    """The order test wafers arrive on the line. Fixed, so ids mean the same wafer after a restart."""
    return np.random.default_rng(3).permutation(count)


def encode(wafer: np.ndarray) -> np.ndarray:
    """Two channels: where there is silicon, and the share of failed dies in each cell."""
    silicon = cv2.resize((wafer > 0).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    failed = cv2.resize((wafer == 2).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return np.stack([silicon, failed])
