"""Classify a wafer, measure its failed dies and show which failures drove the answer."""

import cv2
import numpy as np
import onnxruntime

from .data import CLASSES, ROOT, encode

REVIEW_BELOW = 0.9  # a person looks at anything the model is less sure of than this


class Inspector:
    def __init__(self) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(str(ROOT / "models" / "wafer.onnx"), options)

    def logits(self, wafer: np.ndarray) -> np.ndarray:
        return self.session.run(["logits"], {"wafer": encode(wafer)[None]})[0][0]

    def classify(self, wafer: np.ndarray) -> np.ndarray:
        logits = self.logits(wafer)
        shifted = np.exp(logits - logits.max())
        return shifted / shifted.sum()

    def attention(self, wafer: np.ndarray) -> np.ndarray:
        """Which failed dies the answer depends on, by occlusion.

        Pretend the failures in one window had passed, and see how much the top class loses.
        """
        base = self.logits(wafer)
        top = int(base.argmax())
        height, width = wafer.shape
        heat, seen = np.zeros(wafer.shape), np.zeros(wafer.shape)
        tall, wide = max(height // 4, 2), max(width // 4, 2)
        for row in range(0, height, max(tall // 2, 1)):
            for col in range(0, width, max(wide // 2, 1)):
                window = (slice(row, row + tall), slice(col, col + wide))
                if not (wafer[window] == 2).any():
                    continue
                healed = wafer.copy()
                healed[window][healed[window] == 2] = 1
                heat[window] += max(float(base[top] - self.logits(healed)[top]), 0)
                seen[window] += 1
        heat /= np.maximum(seen, 1)
        return heat / (heat.max() or 1)


def measure(wafer: np.ndarray) -> dict:
    """Yield and the size of the connected groups of failed dies."""
    failed = (wafer == 2).astype(np.uint8)
    dies = int((wafer > 0).sum())
    count, _, stats, _ = cv2.connectedComponentsWithStats(failed, connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    return {
        "dies": dies,
        "failed": int(failed.sum()),
        "yield": round(1 - failed.sum() / max(dies, 1), 4),
        "clusters": int((sizes >= 3).sum()),
        "largest_cluster": int(sizes.max()) if count > 1 else 0,
    }


def verdict(probs: np.ndarray) -> tuple[str, float, bool]:
    top = int(probs.argmax())
    return CLASSES[top], float(probs[top]), bool(probs[top] < REVIEW_BELOW)
