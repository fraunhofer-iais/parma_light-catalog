#!/usr/bin/env python3
"""Validate PARMA-light command files against PARMA-light's own schema, and check that every node,
data and workflow a definition refers to is defined (definitions accumulate across the files).

    curl -fsSL -o parma-schema.json \\
      https://raw.githubusercontent.com/fraunhofer-iais/parma_light/v2.1/src/parma/intern/schema-def-for-user-commands.json
    uv run --no-project --with jsonschema python3 scripts/validate.py --schema parma-schema.json \\
        parma/nodes.parma workflows/*.parma

Exit code 0 when there are no errors.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parma_upload import split  # noqa: E402  (the same block parser the upload uses)


def refs(kind: str, obj: dict) -> list[tuple[str, str]]:
    """(kind, name) of every definition `obj` refers to."""
    out = []
    if kind == "workflow":
        for use in obj.get("nodes", {}).values():
            for k in ("node", "workflow"):
                if k in use:
                    out.append((k, use[k]["name"]))
        for bind in obj.get("bind", {}).values():
            if isinstance(bind, dict) and "data" in bind:
                out.append(("data", bind["data"]["name"]))
    elif kind == "run":
        out.append(("workflow", obj["workflow"]["name"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schema", required=True, help="PARMA-light's schema-def-for-user-commands.json")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    schema = json.loads(Path(a.schema).read_text())
    defined: dict[str, set[str]] = {"node": set(), "data": set(), "workflow": set()}
    pending, errors = [], 0
    for f in a.files:
        for kind, block in split(Path(f).read_text(encoding="utf-8")):
            obj = json.loads(block[block.index("{"):-1])
            sub = {"$defs": schema["$defs"], **schema["$defs"][f"{kind}_def"]}
            for e in jsonschema.Draft202012Validator(sub).iter_errors(obj):
                print(f"{f}: {kind} {obj.get('name', '?')}: {'/'.join(map(str, e.absolute_path))}: {e.message[:200]}")
                errors += 1
            if kind in defined:
                defined[kind].add(obj["name"])
            pending += [(f, kind, obj.get("name", "?"), r) for r in refs(kind, obj)]
    for f, kind, name, (rk, rn) in pending:
        if rn not in defined.get(rk, set()):
            print(f"{f}: {kind} {name}: refers to {rk} {rn!r}, which is not defined")
            errors += 1
    print(f"{errors} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
