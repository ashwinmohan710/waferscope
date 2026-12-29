"""Run every dashboard query through Grafana and fail if any is empty or errors."""

import base64
import json
import sys
import urllib.request

from .data import ROOT


def main(base: str = "http://localhost:3000") -> None:
    dashboard = json.loads((ROOT / "grafana/dashboards/line.json").read_text())
    token = base64.b64encode(b"admin:admin").decode()
    bad = []
    for panel in dashboard["panels"]:
        body = {"queries": panel["targets"], "from": "now-18h", "to": "now"}
        request = urllib.request.Request(
            f"{base}/api/ds/query",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Basic {token}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                frames = json.load(response)["results"]["A"]["frames"]
            if not any(frame["data"]["values"] and frame["data"]["values"][0] for frame in frames):
                bad.append(f"{panel['title']}: no data")
        except OSError as error:
            bad.append(f"{panel['title']}: {error}")
    print(f"{len(dashboard['panels'])} panels checked, {len(bad)} failed", *bad, sep="\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
