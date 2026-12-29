"""Train the pattern classifier and score it on the test wafers: python -m waferscope.train"""

import json
import time

import numpy as np
import torch
from torch import nn

from .data import CLASSES, ROOT, SIZE, encode, fetch, fingerprint, load
from .inspect import REVIEW_BELOW

NORMAL_WAFERS = 12000  # most wafers have no pattern; this many are enough to learn what that looks like
EPOCHS = 10


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers, inside = [], 2
        for outside, pool in ((24, True), (48, True), (80, True), (112, False)):
            layers += [
                nn.Conv2d(inside, outside, 3, padding=1, bias=False),
                nn.BatchNorm2d(outside),
                nn.ReLU(),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            inside = outside
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(inside, len(CLASSES))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def tensor(maps) -> torch.Tensor:
    """Stored as bytes, a quarter of the memory of floats."""
    out = np.empty((len(maps), 2, SIZE, SIZE), dtype=np.uint8)
    for i, wafer in enumerate(maps):
        out[i] = np.round(encode(wafer) * 255)
    return torch.from_numpy(out)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """A pattern is the same pattern when the wafer is turned or mirrored."""
    batch = torch.rot90(batch, int(torch.randint(4, ())), dims=(2, 3))
    return batch.flip(3) if torch.rand(()) < 0.5 else batch


@torch.no_grad()
def predict(net: nn.Module, x: torch.Tensor) -> np.ndarray:
    net.eval()
    return torch.cat([net(chunk.float() / 255).softmax(1) for chunk in x.split(256)]).numpy()


def report(labels: np.ndarray, probs: np.ndarray) -> dict:
    guess = probs.argmax(1)
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (labels, guess), 1)
    per_class = {}
    for i, name in enumerate(CLASSES):
        found, said, real = matrix[i, i], matrix[:, i].sum(), matrix[i].sum()
        precision, recall = found / max(said, 1), found / max(real, 1)
        per_class[name] = {
            "wafers": int(real),
            "precision": round(float(precision), 3),
            "recall": round(float(recall), 3),
            "f1": round(float(2 * precision * recall / max(precision + recall, 1e-9)), 3),
        }
    return {
        "wafers": int(len(labels)),
        "accuracy": round(float((guess == labels).mean()), 4),
        "macro_f1": round(float(np.mean([c["f1"] for c in per_class.values()])), 4),
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def main() -> None:
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    fetch()
    maps, labels = load("train")
    normal = np.flatnonzero(labels == 0)
    keep = np.concatenate([rng.choice(normal, NORMAL_WAFERS, replace=False), np.flatnonzero(labels != 0)])
    x, y = tensor([maps[i] for i in keep]), torch.from_numpy(labels[keep])
    seen = {fingerprint(m) for m in maps}
    del maps
    valid_maps, valid_y = load("valid")
    valid_x = tensor(valid_maps)

    net = Net()
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.mean() / counts).pow(0.4))
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 4e-3, epochs=EPOCHS, steps_per_epoch=len(y) // 128
    )
    best = 0.0
    (ROOT / "models").mkdir(exist_ok=True)
    for epoch in range(EPOCHS):
        start = time.time()
        net.train()
        order = torch.randperm(len(y))
        for step in range(len(y) // 128):
            batch = order[step * 128 : (step + 1) * 128]
            optimizer.zero_grad()
            loss = loss_fn(net(augment(x[batch].float() / 255)), y[batch])
            loss.backward()
            optimizer.step()
            schedule.step()
        score = report(valid_y, predict(net, valid_x))["macro_f1"]
        print(
            f"epoch {epoch + 1} loss {loss.item():.3f} valid macro F1 {score} {time.time() - start:.0f}s",
            flush=True,
        )
        if score > best:
            best = score
            torch.save(net.state_dict(), ROOT / "models" / "wafer.pt")

    net.load_state_dict(torch.load(ROOT / "models" / "wafer.pt", weights_only=True))
    test_maps, test_y = load("test")
    fresh = np.array([fingerprint(m) not in seen for m in test_maps])
    probs = predict(net, tensor(test_maps))
    result = {
        "test": report(test_y, probs),
        "test_without_training_duplicates": report(test_y[fresh], probs[fresh]),
    }
    sure = probs.max(1) >= REVIEW_BELOW
    right = probs.argmax(1) == test_y
    result["routing_without_training_duplicates"] = {
        "review_below": REVIEW_BELOW,
        "sent_to_review": int((~sure & fresh).sum()),
        "automatic": int((sure & fresh).sum()),
        "automatic_accuracy": round(float(right[sure & fresh].mean()), 4),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    net.eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 2, SIZE, SIZE),
        ROOT / "models" / "wafer.onnx",
        input_names=["wafer"],
        output_names=["logits"],
        dynamo=False,
    )
    for name, block in list(result.items())[:2]:
        print(name, block["wafers"], "accuracy", block["accuracy"], "macro F1", block["macro_f1"])


if __name__ == "__main__":
    main()
