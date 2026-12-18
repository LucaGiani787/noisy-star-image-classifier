"""Lightweight repository static quality, docstring, and notebook integrity checker.

Runs with Python standard library only (zero third-party dependencies) so pull-request
CI can execute fast syntax, PEP 257 docstring, notebook structure, and metadata checks
before heavier test jobs.
"""

from __future__ import annotations

import argparse
import ast
import json
import py_compile
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EMOJI_MIN_CODEPOINT = 0x1F300


def _contains_emoji(text: str) -> str | None:
    """Return the first emoji/pictograph codepoint found in ``text``, or ``None``.

    Args:
        text: Input text to scan.

    Returns:
        Formatted Unicode codepoint string (e.g., ``'U+1F680'``) if found, else ``None``.
    """
    for ch in text:
        if ord(ch) >= EMOJI_MIN_CODEPOINT:
            return f"U+{ord(ch):X}"
    return None


def check_python_files(repo_root: Path) -> list[str]:
    """Validate syntax and PEP 257 docstrings across ``src/``, ``scripts/``, and ``tests/``.

    Args:
        repo_root: Repository root directory.

    Returns:
        List of human-readable error strings (empty when all checks pass).
    """
    errors: list[str] = []
    targets: list[Path] = []
    for folder in ("src", "scripts", "tests"):
        base = repo_root / folder
        if base.is_dir():
            targets.extend(sorted(base.rglob("*.py")))

    if not targets:
        return ["No Python source files found under src/, scripts/, or tests/."]

    for path in targets:
        rel = path.relative_to(repo_root).as_posix()
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel}: py_compile failed: {exc}")
            continue

        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
        except (OSError, SyntaxError) as exc:
            errors.append(f"{rel}: failed to parse AST: {exc}")
            continue

        if not ast.get_docstring(tree):
            errors.append(f"{rel}: module missing docstring")

        # Require strict PEP 257 docstrings on package and CLI code (tests may omit per-test docstrings)
        enforce_defs = not rel.startswith("tests/")
        if enforce_defs:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if not ast.get_docstring(node):
                        errors.append(f"{rel}:{node.lineno}: {node.name} missing docstring")

    return errors


def check_notebooks(repo_root: Path) -> list[str]:
    """Verify JSON validity, nbformat, cell syntax, markdown pairing, and zero emojis.

    Args:
        repo_root: Repository root directory.

    Returns:
        List of human-readable error strings (empty when all notebooks pass).
    """
    errors: list[str] = []
    nb_dir = repo_root / "notebooks"
    if not nb_dir.is_dir():
        return errors

    for path in sorted(nb_dir.glob("*.ipynb")):
        rel = path.relative_to(repo_root).as_posix()
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: invalid notebook JSON: {exc}")
            continue

        if not isinstance(nb, dict) or nb.get("nbformat", 0) < 4:
            errors.append(f"{rel}: expected nbformat >= 4")
            continue

        cells = nb.get("cells")
        if not isinstance(cells, list) or not cells:
            errors.append(f"{rel}: notebook contains no cells")
            continue

        prev_type: str | None = None
        for idx, cell in enumerate(cells):
            ctype = cell.get("cell_type")
            raw_src = cell.get("source", "")
            src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
            if ctype == "markdown":
                emoji = _contains_emoji(src)
                if emoji is not None:
                    errors.append(f"{rel}: cell {idx} markdown contains emoji ({emoji})")
            elif ctype == "code":
                if prev_type != "markdown":
                    errors.append(
                        f"{rel}: cell {idx} code cell must be preceded by a markdown cell (got {prev_type!r})"
                    )
                cleaned = "\n".join(
                    "" if line.lstrip().startswith(("%", "!")) else line
                    for line in src.splitlines()
                )
                try:
                    ast.parse(cleaned, filename=f"{rel}:cell_{idx}")
                except SyntaxError as exc:
                    errors.append(f"{rel}: cell {idx} Python syntax error: {exc}")
            prev_type = ctype

    return errors


def check_project_metadata(repo_root: Path) -> list[str]:
    """Verify ``pyproject.toml`` parses cleanly and ``README.md`` contains no emojis.

    Args:
        repo_root: Repository root directory.

    Returns:
        List of human-readable error strings (empty when metadata checks pass).
    """
    errors: list[str] = []
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        errors.append("pyproject.toml: file not found")
    else:
        try:
            with pyproject_path.open("rb") as fh:
                data = tomllib.load(fh)
            project = data.get("project", {})
            for field in ("name", "version", "requires-python"):
                if not project.get(field):
                    errors.append(f"pyproject.toml: missing [project].{field}")
        except (OSError, tomllib.TOMLDecodeError) as exc:
            errors.append(f"pyproject.toml: invalid TOML: {exc}")

    readme_path = repo_root / "README.md"
    if readme_path.is_file():
        emoji = _contains_emoji(readme_path.read_text(encoding="utf-8"))
        if emoji is not None:
            errors.append(f"README.md: contains emoji ({emoji})")
    else:
        errors.append("README.md: file not found")

    return errors


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for repository static quality checks.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Run lightweight syntax, PEP 257 docstring, notebook, and metadata checks."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory to inspect (defaults to parent of scripts/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute all repository static quality gates and return a process exit code.

    Args:
        argv: Optional CLI argument sequence; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` if every check passes, otherwise ``1``.
    """
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()

    checks = [
        ("Python syntax & PEP 257 docstrings", check_python_files(repo_root)),
        ("Notebook integrity & syntax", check_notebooks(repo_root)),
        ("Project metadata & README", check_project_metadata(repo_root)),
    ]

    all_errors: list[str] = []
    for label, errs in checks:
        if errs:
            print(f"[FAIL] {label} ({len(errs)} issue(s)):")
            for err in errs:
                print(f"  - {err}")
            all_errors.extend(errs)
        else:
            print(f"[OK]   {label}")

    return 1 if all_errors else 0


if __name__ == "__main__":
    sys.exit(main())
