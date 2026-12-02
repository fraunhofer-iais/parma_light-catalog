"""PARMA-light node declarations for every node of this repository, from its compiled
reproflow.spec.json, by the rules of `reproflow export parma`:

  inputs/outputs bound to an env var with a default -> file/directory channel at the default path
  the seed variable and declared options             -> environment_var input channels
  pinned artifacts (Hugging Face, URL)               -> no channel: they are inside the image

`reproflow onboard && reproflow export parma` in a node directory gives the authoritative
declaration (with the image's real version); this script gives the same declarations without
building images.

    python3 scripts/parma_node_defs.py > parma/nodes.parma
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMATS = {"json": "json"}  # the formats PARMA-light knows; everything else is "any"


def ident(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", name)
    return name if re.match(r"^[a-zA-Z]", name) else "n_" + name


def node_defs(spec: dict) -> list[dict]:
    defs = []
    for name, node in spec["nodes"].items():
        project = spec["project"]["name"]
        decl = {"name": ident(project if len(spec["nodes"]) == 1 else f"{project}_{name}"),
                "image": {"name": ident(project).lower(), "version": "1"}, "input": {}, "output": {}}

        def value(var):
            return {"type": "environment_var", "format": "str", "environment_var_in_container": var}

        if node.get("seed") and node["seed"].get("env"):
            decl["input"]["seed"] = value(node["seed"]["env"])
        for var in (node.get("options") or {}).get("env", []):
            decl["input"][ident(var.lower())] = value(var)
        for role, key in (("inputs", "input"), ("outputs", "output")):
            for art in node.get(role) or []:
                a = spec["artifacts"][art]
                if a.get("source"):
                    continue  # pinned: built into the image
                b = node["bindings"][art]
                path = b.get("path") or (b["default"].rstrip("/") + ("/" + b["file"] if b.get("file") else ""))
                decl[key][art] = {"type": "directory" if a["kind"] == "dir" else "file",
                                  "format": FORMATS.get(a.get("format") or "", "any"), "path_in_container": path}
        defs.append(decl)
    return defs


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for spec_path in sorted(ROOT.glob("nodes/*/reproflow.spec.json")):
        for decl in node_defs(json.loads(spec_path.read_text())):
            print("node " + json.dumps(decl, indent=2) + ";\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
