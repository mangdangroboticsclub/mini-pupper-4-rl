#!/usr/bin/env python
"""Run a training recipe without a POSIX shell (Windows): the recipe's own command line, read from its ``.sh`` file.

    python tools/run_recipe.py mp4_rl/skills/walker/recipes/sku4q/start_flat.sh [SEED] [PARENT] [ITERS]
    python tools/run_recipe.py --print mp4_rl/skills/getup/recipes/sku4q/finetune.sh        # only show the command

The arguments after the recipe are the recipe's own, in its order (its header; ``-`` or an empty one keeps the default:
Windows PowerShell drops an empty argument), and it reads the same environment variables (``ENVS``, ``OUT``, ``ANCHOR``, ``EXTRA``; in PowerShell
``$env:ENVS = "2048"``). Run it from the repository root with the environment's Python: that interpreter runs the trainer
unless ``PYTHON`` names another. The ``.sh`` file stays the one place a recipe's settings are written; this tool reads

- the defaults (``SEED=${1:-71}``, ``ANCHOR=${ANCHOR:-path}``, ``PARENT=${PARENT:-$ANCHOR}``),
- "the last checkpoint of the newest run in ``runs/...``" (the ``if [ -z "$PARENT" ]`` blocks),
- and the trainer's command line (``exec env ... python -B -m module flags``),

and stops at any other line, so a recipe that does more (the SKU1 walker's, which exports its anchor first) is refused
rather than run differently. ``MUJOCO_GL=egl`` is set on Linux only (MuJoCo has no EGL elsewhere).
``tests/cpu/test_run_recipe.py`` checks its command lines against ``sh`` for every recipe it reads.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ASSIGN = re.compile(r"^(\w+)=(\S*)$")
LATEST = re.compile(
    r'if \[ -z "\$\{?(?P<var>\w+)(?::-)?\}?" \]; then\n'
    r'\s*run=\$\(ls -d (?P<glob>\S+) 2>/dev/null \| tail -n 1\)\n'
    r'\s*\[ -n "\$run" \] && (?P=var)=\$\(ls -v "\$run"/model_\*\.pt \| tail -n 1\)\n'
    r'\s*\[ -n "\$\{?(?P=var)(?::-)?\}?" \] \|\| \{ echo "(?P<msg>[^"]*)" >&2; exit 2; \}\n'
    r'fi\n')
REF = re.compile(r"\$\{(\w+)(?::-([^{}]*))?\}|\$(\w+)")
SPLIT = "EXTRA"                 # the one variable the recipes leave unquoted: its value is split into words


class Unsupported(ValueError):
    pass


def expand(text: str, scope: dict) -> str:
    """``$NAME``, ``${NAME}`` and ``${NAME:-default}`` in ``text`` (an unset or empty NAME takes the default)."""
    def one(m):
        name, default = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), None)
        value = scope.get(name, "")
        if value:
            return value
        if default is None and name not in scope:
            raise Unsupported(f"${name} is not set")
        return expand(default or "", scope)
    return REF.sub(one, text)


def checkpoints(run: str) -> list:
    """A run's ``model_<k>.pt`` in the order of ``ls -v`` (by k)."""
    return sorted(glob.glob(os.path.join(run, "model_*.pt")),
                  key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))])


def command(recipe: Path, args: list, environ: dict) -> tuple:
    """The recipe's (argv after the interpreter, environment changes {name: value or None to unset}); raises
    ``Unsupported`` for a line it does not read and ``SystemExit(2)`` where the recipe itself would stop."""
    text = recipe.read_text()
    parts = re.split(r"^exec env ", text, maxsplit=1, flags=re.M)
    if len(parts) != 2:
        raise Unsupported("no 'exec env ...' command line")
    head, tail = parts
    scope = dict(environ)
    scope.update({str(i + 1): "" if a == "-" else a for i, a in enumerate(args)})
    pos = 0
    while pos < len(head):
        m = LATEST.match(head, pos)
        if m:
            var = m.group("var")
            if not scope.get(var):
                runs = sorted(glob.glob(m.group("glob")))
                found = checkpoints(runs[-1]) if runs else []
                if not found:
                    print(m.group("msg"), file=sys.stderr)
                    raise SystemExit(2)
                scope[var] = found[-1].replace(os.sep, "/")
            pos = m.end()
            continue
        end = head.index("\n", pos) if "\n" in head[pos:] else len(head)
        line = head[pos:end].strip()
        pos = end + 1
        if not line or line.startswith("#") or line == "set -eu":
            continue
        a = ASSIGN.match(line)
        if not a:
            raise Unsupported(f"line not read: {line!r}")
        scope[a.group(1)] = expand(a.group(2).strip('"'), scope)
    words = shlex.split(tail.replace("\\\n", " "))
    env, i = {}, 0
    while i < len(words):                       # env's own arguments, up to the interpreter
        w = words[i]
        if w == "-u":
            env[words[i + 1]] = None
            i += 2
        elif re.match(r"^\w+=", w):
            name, value = w.split("=", 1)
            env[name] = expand(value, {**scope, "PWD": os.getcwd()})
            i += 1
        else:
            break
    if not REF.fullmatch(words[i]) or "PYTHON" not in words[i]:
        raise Unsupported(f"the interpreter is not ${{PYTHON:-...}}: {words[i]!r}")
    argv = []
    for w in words[i + 1:]:
        m = REF.fullmatch(w)
        if m and (m.group(1) or m.group(3)) == SPLIT:
            argv += expand(w, scope).split()
        else:
            argv.append(expand(w, scope))
    if not sys.platform.startswith("linux") and env.get("MUJOCO_GL") == "egl":
        del env["MUJOCO_GL"]
    return argv, env


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print", action="store_true", dest="show", help="print the command and stop")
    ap.add_argument("recipe", help="a recipe's .sh file")
    ap.add_argument("args", nargs="*", help="the recipe's own arguments, in its order ('-' keeps a default)")
    a = ap.parse_args(argv)
    try:
        args, changes = command(Path(a.recipe), a.args, dict(os.environ))
    except Unsupported as e:
        print(f"{a.recipe}: {e}; run this recipe with sh (Linux, macOS, WSL or Git Bash)", file=sys.stderr)
        return 3
    python = os.environ.get("PYTHON") or sys.executable
    if a.show:
        print(" ".join(f"{k}={v}" for k, v in changes.items() if v is not None), shlex.join([python, *args]))
        return 0
    env = dict(os.environ)
    for name, value in changes.items():
        env.pop(name, None)
        if value is not None:
            env[name] = value
    return subprocess.call([python, *args], env=env)


if __name__ == "__main__":
    sys.exit(main())
