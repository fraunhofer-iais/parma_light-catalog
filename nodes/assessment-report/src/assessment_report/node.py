"""Assessment report: all reports of a workflow combined into one HTML document plus a
machine-readable summary with the overall verdict.

Third-party assessment (scenario 1): the document the testing body hands over, with
the hash of every input it is based on. Release gate (scenario 3): summary.passed is
the release decision a workflow (or a human) acts on.

Input: a directory of reports in this repository's envelope (parma-catalog/report/v1).
REQUIRED: comma-separated node names that must be present (a missing procedure fails
the assessment instead of silently passing it).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from jinja2 import Environment, select_autoescape

NODE, VERSION = "assessment-report", "0.1.0"

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title>
<style>body{font-family:sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:.3rem .5rem;text-align:left}
.pass{color:#1a7f37}.fail{color:#cf222e}code{font-size:.85em}</style></head><body>
<h1>{{ title }}</h1>
<p>Overall: <strong class="{{ 'pass' if passed else 'fail' }}">{{ 'PASSED' if passed else 'FAILED' }}</strong>
({{ reports|length }} procedures, {{ failed|length }} failed checks{% if missing %}, missing: {{ missing|join(', ') }}{% endif %})</p>
{% for r in reports %}
<h2 class="{{ 'pass' if r.passed else 'fail' }}">{{ r.node }} {{ r.version }} — {{ 'passed' if r.passed else 'failed' }}</h2>
<p>Inputs: {% for k, v in r.inputs.items() %}<code>{{ k }}={{ v[:19] }}…</code> {% endfor %}</p>
{% if r.checks %}<table><tr><th>check</th><th>value</th><th>limit</th><th></th></tr>
{% for c in r.checks %}<tr><td>{{ c.name }}</td><td>{{ c.value }}</td><td>{{ c.limit }}</td>
<td class="{{ 'pass' if c.passed else 'fail' }}">{{ 'ok' if c.passed else 'FAIL' }}</td></tr>{% endfor %}</table>
{% else %}<p>(no checks: informative procedure)</p>{% endif %}
{% endfor %}
</body></html>
"""


def env_path(var: str, default: str) -> Path:
    """Where a channel is: the env var if set (local runs), else the fixed container path (PARMA mounts it there)."""
    return Path(os.environ.get(var, default))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(f.relative_to(path).as_posix().encode() + b"\0" + bytes.fromhex(sha256(f)))
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, passed, value=None, limit=None) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "limit": limit}


def write_report(path: Path, inputs: dict, results: dict, checks: list) -> None:
    """The envelope every report of this repository has (parma-catalog/report/v1): what went in
    (sha256), what came out, the checks against the configured limits, and whether all passed."""
    report = {"schema": "parma-catalog/report/v1", "node": NODE, "version": VERSION,
              "inputs": {k: "sha256:" + sha256(p) for k, p in inputs.items()},
              "results": results, "checks": checks, "passed": all(c["passed"] for c in checks)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=_plain) + "\n")


def _plain(value):
    """numpy scalars and arrays in reports."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def main() -> None:
    results_path = env_path("RESULTS", "/data/in/results")
    html_path = env_path("REPORT_HTML", "/data/out/report.html")
    summary_path = env_path("SUMMARY", "/data/out/summary.json")
    title = os.environ.get("TITLE", "Assessment report")
    required = [n for n in os.environ.get("REQUIRED", "").split(",") if n]

    reports = []
    for f in sorted(results_path.glob("*.json")):
        doc = json.loads(f.read_text())
        if doc.get("schema") in ("parma-catalog/report/v1", "parma-nodes/report/v1"):  # the repository's earlier name
            reports.append({**doc, "file": f.name})
        else:
            print(f"note: {f.name} is not a parma-catalog report; left out")
    missing = sorted(set(required) - {r["node"] for r in reports})
    failed = [{"node": r["node"], **c} for r in reports for c in r["checks"] if not c["passed"]]
    passed = not failed and not missing and bool(reports)

    html = Environment(autoescape=select_autoescape(default=True)).from_string(TEMPLATE).render(
        title=title, reports=reports, failed=failed, missing=missing, passed=passed)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html)
    results = {"title": title, "procedures": [{"node": r["node"], "version": r["version"], "passed": r["passed"],
                                               "file": r["file"]} for r in reports],
               "failed_checks": failed, "missing_procedures": missing}
    checks = [check("all procedures passed", not failed, len(failed), 0),
              check("all required procedures present", not missing, missing, required)]
    write_report(summary_path, {"results": results_path}, results, checks)
    print(f"{'PASSED' if passed else 'FAILED'}: {len(reports)} procedures, {len(failed)} failed checks, missing {missing or 'none'}")
