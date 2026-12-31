"""Test how well an AI assistant writes Tellurion code (#142).

``prepare`` makes a directory for each goal in ``goals.toml``, with the prompt
to give the assistant, a copy of the documentation, and a ``run`` script that
logs each try. ``score`` runs the ``solution.py`` left in each, and compares its
answers with the recorded ones::

    python evaluate.py prepare WORK --python VENV/bin/python --docs docs/source
    python evaluate.py score WORK --python VENV/bin/python

Give a new assistant each ``WORK/<goal>/prompt.md`` and nothing else. The
Python named should have the version of Tellurion being tested, installed so
that it isn't an editable copy of the repository. ``score`` runs the code the
assistant wrote, so use it somewhere that code can do no harm.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

HERE = Path(__file__).parent
TIMEOUT = 300  # seconds for each solution
RUN = """#!/bin/sh
# Run a script and keep what it prints, in tries/
cd "$(dirname "$0")" && mkdir -p tries
n=$(($(ls tries | wc -l) + 1))
timeout {timeout} {python} "$1" > "tries/$n.txt" 2>&1
code=$?
echo "exit code $code" >> "tries/$n.txt"
cat "tries/$n.txt"
exit $code
"""


def goals():
    """The goals, by name."""
    return tomllib.loads((HERE / "goals.toml").read_text(encoding="utf-8"))


def prepare(work, python, docs):
    """Make a directory for each goal under ``work``."""
    prompt = (HERE / "prompt.md").read_text(encoding="utf-8")
    for name, goal in goals().items():
        folder = work / name
        folder.mkdir(parents=True)
        shutil.copytree(docs, folder / "docs")
        units = [f"- `{key}` ({a['unit']})" for key, a in goal["answers"].items()]
        text = prompt.format(
            python=shlex.quote(python),
            answers="\n".join(units),
            text=goal["text"].strip(),
        )
        (folder / "prompt.md").write_text(text, encoding="utf-8")
        run = folder / "run"
        run.write_text(RUN.format(timeout=TIMEOUT, python=shlex.quote(python)))
        run.chmod(0o755)


def read_answers(output):
    """The values printed as ``ANSWER name = number``; the last one counts."""
    number = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
    found = re.findall(rf"^ANSWER\s+(\w+)\s*=\s*({number})", output, re.MULTILINE)
    return {key: float(value) for key, value in found}


def is_right(value, answer):
    """Whether a value is within the answer's tolerance."""
    if value is None:
        return False
    error = value - answer["value"]
    if "wrap" in answer:
        half = answer["wrap"] / 2
        error = (error + half) % answer["wrap"] - half
    return abs(error) <= answer["tolerance"]


def score(work, python):
    """Run each solution and compare its answers; returns a list of dicts."""
    rows = []
    for name, goal in goals().items():
        folder = work / name
        tries = sorted((folder / "tries").glob("*.txt"), key=lambda p: int(p.stem))
        failed = [p for p in tries if not p.read_text().endswith("exit code 0\n")]
        row = {"goal": name, "tries": len(tries), "failed_tries": len(failed)}
        row["first_try_ran"] = bool(tries) and tries[0] not in failed
        first = read_answers(tries[0].read_text()) if tries else {}
        output, row["runs"] = "", False
        if (folder / "solution.py").exists():
            try:
                done = subprocess.run(
                    [python, "solution.py"],
                    cwd=folder,
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT,
                    check=False,
                )
                output, row["runs"] = done.stdout, done.returncode == 0
            except subprocess.TimeoutExpired:
                pass
        values = read_answers(output)
        expected = goal["answers"]
        row["answers"] = values
        row["wrong"] = [
            k for k, a in expected.items() if not is_right(values.get(k), a)
        ]
        row["right"] = row["runs"] and not row["wrong"]
        row["first_try_right"] = row["first_try_ran"] and all(
            is_right(first.get(k), a) for k, a in expected.items()
        )
        rows.append(row)
    return rows


def main():
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--python", required=True)
    parser.add_argument("--docs", type=Path, help="needed by prepare")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.docs is None:
            parser.error("prepare needs --docs")
        prepare(args.work, args.python, args.docs)
        return
    rows = score(args.work, args.python)
    (args.work / "scores.json").write_text(json.dumps(rows, indent=1))
    print("| Goal | Right | Right first time | Tries | Failed tries | Wrong |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        cells = [r["goal"], "yes" if r["right"] else "no"]
        cells += ["yes" if r["first_try_right"] else "no", r["tries"]]
        cells += [r["failed_tries"], ", ".join(r["wrong"])]
        print("| " + " | ".join(map(str, cells)) + " |")
    for key in ("right", "first_try_right", "failed_tries"):
        print(f"{key}: {sum(r[key] for r in rows)}")


if __name__ == "__main__":
    main()
