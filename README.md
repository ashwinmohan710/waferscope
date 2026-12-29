# WaferScope

Wafer map inspection. A small model names the failure pattern on each wafer, shows which failed dies
the answer depends on, and sends the ones it is unsure about to a person. Line health is in Grafana.

![A wafer with an edge ring](docs/line.png)

![The review queue](docs/queue.png)

![Grafana dashboard](docs/grafana.png)

## Data

The labelled part of WM-811K, real wafer maps from production (Wu, Jang and Chen, IEEE Transactions on
Semiconductor Manufacturing, 2015), using the train, validation and test split
[published on Hugging Face](https://huggingface.co/datasets/lslattery/wafer-defect-detection). It is
downloaded on first run.

## Results

Of the 9,875 test wafers, 7,871 are exact copies of a training wafer. Scoring those would flatter the
model, so the numbers below are for the 2,004 that are not.

| | |
| --- | --- |
| Accuracy | 96.8% |
| Macro F1 over the nine classes | 0.855 |
| Handled automatically (confidence 0.9 or higher) | 1,789, of which 99.4% correct |
| Sent to a person | 215 |

Weakest classes: Donut (recall 0.56, only 9 test wafers) and Scratch (recall 0.62, 26 wafers).
The split is by wafer, not by production lot, so wafers from one lot can be on both sides.

The running app replays all 9,875 test wafers, copies included. The batches and timestamps in it are
made up for the replay.

## Run it

```bash
docker compose up --build
```

The app is at http://localhost:8098 and Grafana at http://localhost:3000. The first start inspects
every test wafer, which takes a minute or two.

## Develop

```bash
pip install -r requirements-dev.txt
docker compose up -d db
python -m waferscope.seed
(cd web && npm ci && npm run build)
uvicorn waferscope.server:app --port 8098
pytest
```

To retrain (about 15 minutes on two CPU cores): `pip install -r requirements-train.txt`, then
`python -m waferscope.train`.

## Stack

Python, PyTorch, ONNX Runtime, OpenCV, FastAPI, PostgreSQL, Grafana, Docker, React, TypeScript.
