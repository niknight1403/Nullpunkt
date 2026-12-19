#!/usr/bin/env python3
"""Validate Nullpunkt scene JSON files against scenes/schema/scene.schema.json.

Usage
-----
    python render/validate_scene.py                          # validates every scene in scenes/
    python render/validate_scene.py scenes/foo.json          # validates single file
    python render/validate_scene.py scenes/ --schema other.json

Exit codes
----------
    0  all files valid
    1  at least one file invalid
    2  usage / IO / environment problem
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA = REPO_ROOT / "scenes" / "schema" / "scene.schema.json"
DEFAULT_SCENE_DIR = REPO_ROOT / "scenes"

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_ERROR = 2


class ValidationError(RuntimeError):
    """Raised for environment or IO problems (never for schema violations)."""


def load_json(path: Path) -> object:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise ValidationError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON in {path}: line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    except OSError as exc:
        raise ValidationError(f"cannot read {path}: {exc}") from exc


def collect_scene_files(targets: Sequence[str]) -> list[Path]:
    """Expand CLI targets into a sorted list of JSON files.

    A directory target is searched non-recursively for *.json, skipping the
    schema folder so the schema itself is never validated as a scene.
    """
    files: list[Path] = []
    for raw in targets:
        path = Path(raw)
        if not path.is_absolute():
            candidate = (Path.cwd() / path)
            if not candidate.exists():
                candidate = REPO_ROOT / path
            path = candidate
        if path.is_dir():
            found = [
                item
                for item in sorted(path.glob("*.json"))
                if item.is_file() and item.parent.name != "schema"
            ]
            if not found:
                raise ValidationError(f"no *.json scene files found in directory: {path}")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise ValidationError(f"path does not exist: {path}")
    if not files:
        raise ValidationError("no scene files to validate")
    return files


def load_schema(schema_path: Path) -> dict:
    schema = load_json(schema_path)
    if not isinstance(schema, dict):
        raise ValidationError(f"schema must be a JSON object: {schema_path}")
    return schema


def validate_document(document: object, schema: dict, label: str) -> list[str]:
    """Return a list of human readable validation errors (empty == valid)."""
    try:
        import jsonschema
    except ModuleNotFoundError as exc:  # pragma: no cover - environment problem
        raise ValidationError(
            "python package 'jsonschema' is missing. Install it with:\n"
            "    pip install -r render/requirements-ci.txt"
        ) from exc

    validator = jsonschema.Draft202012Validator(schema)
    errors: list[str] = []
    for error in sorted(validator.iter_errors(document), key=lambda err: list(err.absolute_path)):
        location = "/".join(str(part) for part in error.absolute_path) or "<root>"
        errors.append(f"{label}: {location}: {error.message}")
    return errors


def validate_files(files: Iterable[Path], schema: dict) -> tuple[list[Path], list[str]]:
    valid: list[Path] = []
    errors: list[str] = []
    for path in files:
        try:
            document = load_json(path)
        except ValidationError as exc:
            errors.append(str(exc))
            continue
        file_errors = validate_document(document, schema, path.name)
        if file_errors:
            errors.extend(file_errors)
        else:
            valid.append(path)
    return valid, errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_scene.py",
        description="Validate Nullpunkt scene JSON files against the scene schema.",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=[str(DEFAULT_SCENE_DIR)],
        help="Scene files or directories (default: scenes/).",
    )
    parser.add_argument(
        "--schema",
        default=str(DEFAULT_SCHEMA),
        help=f"Path to the JSON schema (default: {DEFAULT_SCHEMA}).",
    )
    parser.add_argument("--quiet", action="store_true", help="Only print errors.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        schema = load_schema(Path(args.schema))
        files = collect_scene_files(args.targets)
        valid, errors = validate_files(files, schema)
    except ValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if not args.quiet:
        for path in valid:
            print(f"OK    {path}")

    if errors:
        print("", file=sys.stderr)
        for message in errors:
            print(f"FAIL  {message}", file=sys.stderr)
        print(
            f"\n{len(errors)} schema error(s) in {len(files) - len(valid)} file(s); "
            f"{len(valid)} file(s) valid.",
            file=sys.stderr,
        )
        return EXIT_INVALID

    if not args.quiet:
        print(f"\nAll {len(valid)} scene file(s) valid against {args.schema}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
