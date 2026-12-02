#!/usr/bin/env python3
"""Load parma_light-catalog files into a running PARMA-light server (v2.1, REST API).

PARMA-light's upload routes take one kind of definition each. The catalog's files mix them (a
workflow file holds its data, workflows and runs), so this script splits them and uploads in an
order where every reference exists: nodes, data, workflows (and refines), then runs, one at a time.

    export PARMA_URL=http://localhost:8080 PARMA_USER=... PARMA_PASSWORD=...
    python3 scripts/parma_upload.py parma/nodes.parma workflows/4_compute_to_data.parma
    python3 scripts/parma_upload.py --no-runs parma/nodes.parma workflows/*.parma   # definitions only

Relative `user_path`s in data definitions are resolved by the server against its `store.base_dir`:
set it to this repository's root in PARMA-light's parma_light.yaml. Exit code 0 when every upload
and every run succeeded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

ROUTES = {"node": "/node/upload", "data": "/data/upload", "workflow": "/workflow/upload",
          "refine": "/workflow/upload", "run": "/run/upload"}
ORDER = ["node", "data", "workflow", "run"]       # refine goes with workflow


def split(text: str) -> list[tuple[str, str]]:
    """(keyword, block text) for every `keyword { ... };` block, in order."""
    out, pos, dec = [], 0, json.JSONDecoder()
    while True:
        while pos < len(text) and (text[pos].isspace() or text[pos] == ";"):
            pos += 1
        if pos >= len(text):
            return out
        if text.startswith("//", pos) or text.startswith("#", pos):     # comment line
            pos = text.find("\n", pos) if "\n" in text[pos:] else len(text)
            continue
        kw = next((k for k in ROUTES if text.startswith(k, pos) and not text[pos + len(k)].isalnum()), None)
        if kw is None:
            raise SystemExit(f"unexpected text at {pos}: {text[pos:pos + 40]!r}")
        start = pos
        pos += len(kw)
        while text[pos].isspace():
            pos += 1
        _, pos = dec.raw_decode(text, pos)
        out.append((kw, text[start:pos] + ";"))


def post(url: str, route: str, body: dict, token: str | None = None) -> dict:
    req = urllib.request.Request(url + route, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"X-Auth-Token": token} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return {"success": False, "error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--no-runs", action="store_true", help="upload the definitions, start no runs")
    a = ap.parse_args()
    url = os.environ.get("PARMA_URL", "http://localhost:8080").rstrip("/")
    user, password = os.environ.get("PARMA_USER"), os.environ.get("PARMA_PASSWORD")
    if not user or not password:
        print("set PARMA_USER and PARMA_PASSWORD", file=sys.stderr)
        return 2

    blocks: dict[str, list[str]] = {k: [] for k in ORDER}
    for f in a.files:
        with open(f, encoding="utf-8") as fh:
            for kw, block in split(fh.read()):
                blocks["workflow" if kw == "refine" else kw].append(block)

    login = post(url, "/user/login", {"name": user, "password": password})
    token = login.get("token")
    if not token:
        print(f"login failed: {login}", file=sys.stderr)
        return 1
    ok = True
    try:
        for kind in ORDER:
            if not blocks[kind] or (kind == "run" and a.no_runs):
                continue
            # runs one by one, so a failing run names itself; definitions of a kind in one upload
            batches = [[b] for b in blocks[kind]] if kind == "run" else [blocks[kind]]
            for batch in batches:
                res = post(url, ROUTES[kind], {"content": "\n".join(batch)}, token)
                good = res.get("success", True) is not False and "error" not in res
                label = json.loads(batch[0][batch[0].index("{"):-1]).get("name", "") if kind == "run" else f"{len(batch)}"
                print(f"{'ok  ' if good else 'FAIL'} {kind:8s} {label}", flush=True)
                if not good:
                    print("     " + json.dumps(res)[:2000], flush=True)
                    ok = False
    finally:
        post(url, "/user/logout", {}, token)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
