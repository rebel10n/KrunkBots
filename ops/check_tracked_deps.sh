#!/usr/bin/env bash
# Check that local imports and sourced paths in tracked .py, .mjs, and .sh files
# resolve to tracked files in git ls-files.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

python3 - <<'PY'
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
tracked = set(
    subprocess.check_output(["git", "ls-files"], text=True).splitlines()
)

# Stdlib module names (Python 3.10+).
stdlib = set(getattr(sys, "stdlib_module_names", ()))

# Directories in the repo that scripts add to sys.path.
local_roots = {
    "",
    "python",
    "ops",
    "harness",
    "c",
    "colab",
    "scripts",
}

def is_optional_import_handler(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    if t is None:
        return True
    names = set()
    if isinstance(t, ast.Name):
        names.add(t.id)
    elif isinstance(t, ast.Tuple):
        for elt in t.elts:
            if isinstance(elt, ast.Name):
                names.add(elt.id)
    return bool(names & {"ImportError", "ModuleNotFoundError", "Exception"})

def collect_optional_import_lines(tree: ast.AST) -> set[int]:
    opt = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            if any(is_optional_import_handler(h) for h in node.handlers):
                for stmt in node.body:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)) and hasattr(sub, "lineno"):
                            opt.add(sub.lineno)
    return opt

def module_rel_candidates(mod: str, base_dir: str) -> list[str]:
    parts = mod.split(".")
    cands = []
    search_dirs = [base_dir]
    for r in local_roots:
        if r != base_dir:
            search_dirs.append(r)
    for d in search_dirs:
        prefix = f"{d}/" if d else ""
        cands.append(prefix + "/".join(parts) + ".py")
        cands.append(prefix + "/".join(parts) + "/__init__.py")
    return cands

def exists_on_disk(cands: list[str]) -> str | None:
    for c in cands:
        if (repo / c).exists():
            return c
    return None

def exists_in_tracked(cands: list[str]) -> str | None:
    for c in cands:
        if c in tracked:
            return c
    return None

errors: list[str] = []

# 1. Check tracked Python files via AST (no execution).
py_files = sorted(f for f in tracked if f.endswith(".py"))
for rel in py_files:
    path = repo / rel
    if not path.exists():
        continue
    base_dir = str(Path(rel).parent)
    if base_dir == ".":
        base_dir = ""
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
    except SyntaxError as exc:
        errors.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}")
        continue

    optional_lines = collect_optional_import_lines(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if node.lineno in optional_lines:
                continue
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in stdlib:
                    continue
                cands = module_rel_candidates(alias.name, base_dir)
                if not exists_in_tracked(cands):
                    disk_hit = exists_on_disk(cands)
                    if disk_hit:
                        errors.append(
                            f"{rel}:{node.lineno}: import '{alias.name}' resolves to untracked file {disk_hit}"
                        )
        elif isinstance(node, ast.ImportFrom):
            if node.lineno in optional_lines:
                continue
            if node.level > 0:
                # Relative import.
                cur = Path(rel).parent
                for _ in range(node.level - 1):
                    cur = cur.parent
                cur_str = "" if str(cur) == "." else str(cur)
                if node.module:
                    cands = [
                        (f"{cur_str}/" if cur_str else "") + node.module.replace(".", "/") + ".py",
                        (f"{cur_str}/" if cur_str else "") + node.module.replace(".", "/") + "/__init__.py",
                    ]
                    if not exists_in_tracked(cands):
                        errors.append(
                            f"{rel}:{node.lineno}: relative import '.{node.module}' missing from tracked files"
                        )
                continue
            if not node.module:
                continue
            top = node.module.split(".")[0]
            if top in stdlib:
                continue
            cands = module_rel_candidates(node.module, base_dir)
            if not exists_in_tracked(cands):
                disk_hit = exists_on_disk(cands)
                if disk_hit:
                    errors.append(
                        f"{rel}:{node.lineno}: from '{node.module}' import resolves to untracked file {disk_hit}"
                    )

# 2. Check tracked .mjs files for relative static/dynamic imports and requires.
mjs_re = re.compile(r"""(?:from\s+|import\s*\(\s*|require\s*\(\s*)['"](\.{1,2}/[^'"]+)['"]""")
mjs_files = sorted(f for f in tracked if f.endswith(".mjs"))
for rel in mjs_files:
    path = repo / rel
    if not path.exists():
        continue
    parent = path.parent
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("//") or stripped.startswith("*"):
            continue
        for m in mjs_re.finditer(line):
            spec = m.group(1)
            resolved = (parent / spec).resolve()
            try:
                rel_target = str(resolved.relative_to(repo))
            except ValueError:
                continue
            cands = [rel_target]
            if not Path(rel_target).suffix:
                cands.extend([rel_target + ".mjs", rel_target + ".js", rel_target + "/index.mjs", rel_target + "/index.js"])
            if not exists_in_tracked(cands):
                errors.append(f"{rel}:{lineno}: import '{spec}' -> {rel_target} is not tracked")

# 3. Check tracked .sh files for source / dot-source of relative paths.
sh_re = re.compile(r"""^\s*(?:source|\.)\s+['"]?(\.{1,2}/[^\s'";]+|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/[^\s'";]+)['"]?""")
sh_files = sorted(f for f in tracked if f.endswith(".sh"))
for rel in sh_files:
    path = repo / rel
    if not path.exists():
        continue
    parent = path.parent
    for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        m = sh_re.match(line)
        if not m:
            continue
        spec = m.group(1)
        if spec.startswith("$"):
            spec_norm = re.sub(r"^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?/", "", spec)
            cands = [spec_norm, str((parent / spec_norm).resolve().relative_to(repo)) if (parent / spec_norm).resolve().is_relative_to(repo) else spec_norm]
        else:
            resolved = (parent / spec).resolve()
            try:
                cands = [str(resolved.relative_to(repo))]
            except ValueError:
                continue
        if not exists_in_tracked(cands):
            errors.append(f"{rel}:{lineno}: source '{spec}' is not tracked")

if errors:
    print("check_tracked_deps: FAILED", file=sys.stderr)
    for err in errors:
        print(f"  {err}", file=sys.stderr)
    sys.exit(1)

print(f"check_tracked_deps: OK (py={len(py_files)} mjs={len(mjs_files)} sh={len(sh_files)})")
PY
