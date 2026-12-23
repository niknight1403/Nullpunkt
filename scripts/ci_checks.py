#!/usr/bin/env python3
"""Nullpunkt repository checks - one entry point for local runs and CI.

Usage
-----
    python scripts/ci_checks.py                 # run every check
    python scripts/ci_checks.py --only schema   # run a single check
    python scripts/ci_checks.py --list          # show available checks

Exit codes
----------
    0  all selected checks passed
    1  at least one check failed
    2  the check runner itself could not start
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_DIR = REPO_ROOT / "scenes"
SCHEMA_PATH = SCENE_DIR / "schema" / "scene.schema.json"
RENDER_DIR = REPO_ROOT / "render"
KAGGLE_META = REPO_ROOT / "kaggle" / "kernel-metadata.json"
NOTEBOOK = REPO_ROOT / "notebooks" / "nullpunkt_preview.ipynb"
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"
PUSH_SCRIPT = REPO_ROOT / "kaggle" / "push_job.sh"
EXAMPLE_SCENE = SCENE_DIR / "example_nullpunkt_001.json"

PYTHON = sys.executable

GREEN = "\033[0;32m"
RED = "\033[0;31m"
DIM = "\033[0;90m"
RESET = "\033[0m"


class CheckFailed(RuntimeError):
    pass


def run(cmd: Sequence[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, cwd=str(cwd or REPO_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        output = (result.stdout + result.stderr).strip()
        raise CheckFailed(f"command failed ({result.returncode}): {' '.join(cmd)}\n{output}")
    return result


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def check_syntax() -> str:
    """Compile every render/*.py and scripts/*.py file."""
    files = sorted(RENDER_DIR.glob("*.py")) + sorted((REPO_ROOT / "scripts").glob("*.py"))
    if not files:
        raise CheckFailed("no python files found")
    for path in files:
        run([PYTHON, "-m", "py_compile", str(path)])
    return f"{len(files)} python file(s) compile"


def check_schema() -> str:
    """Validate every scene against the JSON schema."""
    run([PYTHON, str(RENDER_DIR / "validate_scene.py"), str(SCENE_DIR), "--quiet"])
    scenes = sorted(SCENE_DIR.glob("*.json"))
    return f"{len(scenes)} scene file(s) valid against scene.schema.json"


def check_dryrun() -> str:
    """Run render_scene.py --dry-run and verify the produced artifacts."""
    with tempfile.TemporaryDirectory() as tmp:
        run([
            PYTHON, str(RENDER_DIR / "render_scene.py"),
            "--scene", str(EXAMPLE_SCENE),
            "--dry-run",
            "--output-dir", tmp,
        ])
        scene = json.loads(EXAMPLE_SCENE.read_text(encoding="utf-8"))
        scene_id = scene["id"]
        video = Path(tmp) / f"{scene_id}.mp4"
        meta = Path(tmp) / f"{scene_id}_meta.json"
        if not video.is_file() or video.stat().st_size == 0:
            raise CheckFailed(f"dry-run did not create {video}")
        if not meta.is_file():
            raise CheckFailed(f"dry-run did not create {meta}")
        payload = json.loads(meta.read_text(encoding="utf-8"))
        for key in ("id", "seed", "render_seconds", "vram_peak_gb", "memory_profile", "dry_run"):
            if key not in payload:
                raise CheckFailed(f"meta file is missing key '{key}'")
        if payload["dry_run"] is not True:
            raise CheckFailed("meta file does not mark the run as dry_run")
        return f"dry-run ok ({video.stat().st_size} bytes, meta with {len(payload)} keys)"


def check_plan() -> str:
    """Resolve the render plan for draft and final and check the mode presets."""
    out = run([
        PYTHON, str(RENDER_DIR / "render_scene.py"),
        "--scene", str(EXAMPLE_SCENE), "--mode", "draft", "--json-plan",
    ]).stdout
    draft = json.loads(out)["plan"]
    out = run([
        PYTHON, str(RENDER_DIR / "render_scene.py"),
        "--scene", str(EXAMPLE_SCENE), "--mode", "final", "--json-plan",
    ]).stdout
    final = json.loads(out)["plan"]
    if (draft["width"], draft["height"]) != (832, 480):
        raise CheckFailed(f"draft preset is not 832x480: {draft['width']}x{draft['height']}")
    if (final["width"], final["height"]) != (1280, 704):
        raise CheckFailed(f"final preset is not 1280x704: {final['width']}x{final['height']}")
    if final["width"] * final["height"] <= draft["width"] * draft["height"]:
        raise CheckFailed("final preset must have a higher resolution than draft")
    if final["steps"] <= draft["steps"]:
        raise CheckFailed("final preset must use more steps than draft")
    for plan in (draft, final):
        for side in ("width", "height"):
            if plan[side] % 32:
                raise CheckFailed(
                    f"{plan['mode']} {side} {plan[side]} is not a multiple of 32 "
                    "(diffusers rejects such sizes)")
    return f"draft {draft['width']}x{draft['height']}/{draft['steps']} steps, final {final['width']}x{final['height']}/{final['steps']} steps"


def check_invalid_scene() -> str:
    """A broken scene must fail validation with a non-zero exit code."""
    broken = {
        "id": "Bad Id",
        "title": "broken",
        "prompt": "too short",
        "camera": {"movement": "warp", "focal_length": 4, "duration_sec": 0, "fps": 60},
        "render": {"mode": "cinema", "width": 100, "height": 100, "steps": 1, "seed": -1, "model": "x"},
        "output": {"filename": "bad.txt", "upload_target": "ftp"},
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "broken.json"
        path.write_text(json.dumps(broken), encoding="utf-8")
        result = subprocess.run(
            [PYTHON, str(RENDER_DIR / "validate_scene.py"), str(path), "--quiet"],
            capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
    if result.returncode == 0:
        raise CheckFailed("validator accepted an invalid scene")
    return f"invalid scene rejected with exit code {result.returncode}"


def check_drift() -> str:
    """The schema embedded in render_scene.py must match the schema file."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    sys.path.insert(0, str(RENDER_DIR))
    try:
        import render_scene  # noqa: WPS433 - deliberate late import
    finally:
        sys.path.pop(0)
    embedded = render_scene._embedded_schema()  # noqa: SLF001 - internal by design
    if embedded != schema:
        raise CheckFailed(
            "render_scene.py embeds an outdated schema copy. Regenerate it with:\n"
            "    python scripts/sync_embedded_schema.py"
        )
    return "embedded schema matches scenes/schema/scene.schema.json"


def check_grid() -> str:
    """Off-grid resolutions must be rejected by the schema and snapped by the renderer."""
    scene = json.loads(EXAMPLE_SCENE.read_text(encoding="utf-8"))
    scene["id"] = "grid_probe"
    scene["render"]["width"] = 848
    scene["render"]["height"] = 470
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "grid_probe.json"
        probe.write_text(json.dumps(scene), encoding="utf-8")
        result = subprocess.run(
            [PYTHON, str(RENDER_DIR / "validate_scene.py"), str(probe)],
            capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
    if result.returncode == 0:
        raise CheckFailed("validator accepted an off-grid resolution (848x470)")
    if "multiple of 32" not in (result.stdout + result.stderr):
        raise CheckFailed("validator error does not mention the 32px grid")

    sys.path.insert(0, str(RENDER_DIR))
    try:
        import render_scene
    finally:
        sys.path.pop(0)
    snapped = (render_scene._round_to(848), render_scene._round_to(470))  # noqa: SLF001
    if snapped != (832, 480):
        raise CheckFailed(f"renderer snapping is wrong: 848x470 -> {snapped[0]}x{snapped[1]}")
    return "off-grid sizes rejected by schema, snapped to 832x480 by the renderer"


def check_meta() -> str:
    """kaggle/kernel-metadata.json must be valid JSON with GPU + internet enabled."""
    meta = json.loads(KAGGLE_META.read_text(encoding="utf-8"))
    required = ("id", "title", "code_file", "language", "kernel_type", "enable_gpu", "enable_internet")
    missing = [key for key in required if key not in meta]
    if missing:
        raise CheckFailed(f"kernel-metadata.json is missing: {', '.join(missing)}")
    if meta["enable_gpu"] is not True or meta["enable_internet"] is not True:
        raise CheckFailed("kernel-metadata.json must enable GPU and internet")
    if meta["kernel_type"] != "script":
        raise CheckFailed("kernel_type must be 'script'")
    if meta["code_file"] != "../render/render_scene.py":
        raise CheckFailed("code_file must point to ../render/render_scene.py")
    return "kernel-metadata.json valid (GPU + internet enabled, script kernel)"


def check_notebook() -> str:
    """The Colab notebook must be valid JSON and valid nbformat."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4:
        raise CheckFailed("notebook nbformat must be 4")
    if not notebook.get("cells"):
        raise CheckFailed("notebook has no cells")
    try:
        import nbformat
    except ModuleNotFoundError:
        return f"notebook JSON valid ({len(notebook['cells'])} cells, nbformat not installed)"
    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    return f"notebook valid nbformat 4 ({len(notebook['cells'])} cells, {len(code_cells)} code cells)"


def check_workflows() -> str:
    """Workflow YAML must parse and declare the expected triggers."""
    try:
        import yaml
    except ModuleNotFoundError:
        raise CheckFailed("PyYAML missing: pip install -r render/requirements-ci.txt") from None
    files = sorted(WORKFLOW_DIR.glob("*.yml"))
    if not files:
        raise CheckFailed("no workflow files found")
    names = {path.name for path in files}
    for expected in ("validate-scenes.yml", "render-kaggle.yml"):
        if expected not in names:
            raise CheckFailed(f"missing workflow: {expected}")
    for path in files:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or "jobs" not in document:
            raise CheckFailed(f"{path.name} has no jobs block")
        # PyYAML maps the bare key `on:` to the boolean True
        triggers = document.get("on", document.get(True))
        if not triggers:
            raise CheckFailed(f"{path.name} has no trigger definition")
    return f"{len(files)} workflow file(s) parse cleanly"


def check_shell() -> str:
    """Bash syntax check for every shell script."""
    scripts = sorted((REPO_ROOT / "kaggle").glob("*.sh"))
    if not scripts:
        raise CheckFailed("no shell scripts found")
    for path in scripts:
        run(["bash", "-n", str(path)])
    return f"{len(scripts)} shell script(s) pass bash -n"


def check_push_staging() -> str:
    """Build the Kaggle staging directory in check-only mode (no push, no secrets)."""
    env_script = PUSH_SCRIPT
    if not env_script.is_file():
        raise CheckFailed("kaggle/push_job.sh is missing")
    result = subprocess.run(
        ["bash", str(env_script), "--scene", str(EXAMPLE_SCENE), "--mode", "draft", "--check-only"],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(Path.home())},
    )
    if result.returncode != 0:
        raise CheckFailed(f"push_job.sh --check-only failed:\n{result.stdout}\n{result.stderr}")
    staging = REPO_ROOT / "kaggle" / ".kaggle_staging"
    meta = staging / "kernel-metadata.json"
    code_file = staging / "render_scene.py"
    if not meta.is_file() or not code_file.is_file():
        raise CheckFailed("staging directory is incomplete")
    payload = json.loads(meta.read_text(encoding="utf-8"))
    if payload["code_file"] != "render_scene.py":
        raise CheckFailed("staged metadata has the wrong code_file")
    if "__KAGGLE_USERNAME__" in meta.read_text(encoding="utf-8"):
        raise CheckFailed("staged metadata still contains the username placeholder")
    if "INLINE_JOB: dict[str, Any] | None = None" in code_file.read_text(encoding="utf-8"):
        raise CheckFailed("job payload was not injected into the staged code file")
    return "staging build ok (metadata rewritten, payload injected, code compiles)"


def check_auth() -> str:
    """Credential handling: clear error without secrets, both routes wired in CI."""
    clean_env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(Path.home())}
    result = subprocess.run(
        ["bash", str(PUSH_SCRIPT), "--scene", str(EXAMPLE_SCENE), "--mode", "draft"],
        capture_output=True, text=True, cwd=str(REPO_ROOT), env=clean_env,
    )
    if result.returncode == 0:
        raise CheckFailed("push_job.sh pushed without any Kaggle credentials")
    if "KAGGLE_API_TOKEN" not in result.stderr:
        raise CheckFailed(f"credential error message does not mention KAGGLE_API_TOKEN:\n{result.stderr}")

    workflow = (WORKFLOW_DIR / "render-kaggle.yml").read_text(encoding="utf-8")
    for needle in ("secrets.KAGGLE_API_TOKEN", "secrets.KAGGLE_KEY", "secrets.KAGGLE_USERNAME"):
        if needle not in workflow:
            raise CheckFailed(f"render-kaggle.yml does not wire {needle}")
    script = PUSH_SCRIPT.read_text(encoding="utf-8")
    if "KAGGLE_API_TOKEN" not in script:
        raise CheckFailed("push_job.sh does not support KAGGLE_API_TOKEN")
    if "--accelerator" not in script:
        raise CheckFailed("push_job.sh does not request the 2x T4 accelerator")
    return "missing credentials fail cleanly, both auth routes wired, T4 x2 requested"


STUB_KAGGLE_REJECT = """#!/usr/bin/env bash
if [[ "$1 $2" == "kernels push" ]]; then
  echo "Your kernel title does not resolve to the specified id."
  echo "Kernel push error: Your account is too new to run notebooks. Please try again later."
  exit 0
fi
echo "unknown"
"""

STUB_KAGGLE_SILENT = """#!/usr/bin/env bash
if [[ "$1 $2" == "kernels push" ]]; then
  echo "Kernel version 1 successfully pushed."
  exit 0
fi
if [[ "$1 $2" == "kernels status" ]]; then
  echo "unknown"
  exit 0
fi
echo "unknown"
"""


def _run_push_with_stub(stub_source: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as tmp:
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "kaggle"
        stub.write_text(stub_source, encoding="utf-8")
        stub.chmod(0o755)
        env = {
            "PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(Path.home()),
            "KAGGLE_API_TOKEN": "stub-token-not-a-real-secret",
            "KAGGLE_USERNAME": "stubuser",
        }
        env.update(extra_env)
        return subprocess.run(
            ["bash", str(PUSH_SCRIPT), "--scene", str(EXAMPLE_SCENE), "--mode", "draft", "--wait"],
            capture_output=True, text=True, cwd=str(REPO_ROOT), env=env, timeout=120,
        )


def check_pushfail() -> str:
    """A Kaggle rejection that exits 0 must fail fast with the Kaggle message."""
    result = _run_push_with_stub(STUB_KAGGLE_REJECT, {})
    if result.returncode == 0:
        raise CheckFailed("push_job.sh ignored a rejected push (exit 0)")
    if "too new" not in result.stderr:
        raise CheckFailed(f"rejection message not surfaced:\n{result.stderr}")
    if "waiting for the kernel" in result.stdout:
        raise CheckFailed("push_job.sh started waiting although the push was rejected")
    return "rejected push aborts immediately with the Kaggle message"


def check_pushwait() -> str:
    """A kernel that never appears must abort the wait instead of hanging for an hour."""
    result = _run_push_with_stub(
        STUB_KAGGLE_SILENT,
        {"NULLPUNKT_POLL_INTERVAL": "1", "NULLPUNKT_MAX_UNKNOWN": "3", "NULLPUNKT_WAIT_MINUTES": "1"},
    )
    if result.returncode == 0:
        raise CheckFailed("push_job.sh reported success for a kernel that never appeared")
    if "never showed up" not in result.stderr:
        raise CheckFailed(f"missing early-abort message:\n{result.stderr}")
    return "missing kernel aborts after 3 polls instead of waiting an hour"


SECRET_PATTERNS = (
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abpsr]-[A-Za-z0-9-]{10,}")),
    ("Private key block", re.compile(r"-----BEGIN (RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("Kaggle API key", re.compile(r"\bKAGGLE_KEY\s*[=:]\s*['\"]?[0-9a-f]{32}\b")),
)

SCAN_SUFFIXES = {".py", ".sh", ".json", ".yml", ".yaml", ".ipynb", ".md", ".txt", ".cfg", ".toml"}
SKIP_PARTS = {".git", "outputs", "__pycache__", ".kaggle_staging", "node_modules"}


def check_secrets() -> str:
    """Scan tracked text files for accidental credentials."""
    findings: list[str] = []
    scanned = 0
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        if SKIP_PARTS & set(path.parts):
            continue
        scanned += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                line = text[: match.start()].count("\n") + 1
                findings.append(f"{path.relative_to(REPO_ROOT)}:{line}: possible {label}")
    if findings:
        raise CheckFailed("possible secrets found:\n  " + "\n  ".join(findings))
    return f"no secrets found in {scanned} scanned file(s)"


CHECKS: dict[str, Callable[[], str]] = {
    "syntax": check_syntax,
    "schema": check_schema,
    "invalid": check_invalid_scene,
    "dryrun": check_dryrun,
    "plan": check_plan,
    "drift": check_drift,
    "grid": check_grid,
    "meta": check_meta,
    "notebook": check_notebook,
    "workflows": check_workflows,
    "shell": check_shell,
    "staging": check_push_staging,
    "auth": check_auth,
    "pushfail": check_pushfail,
    "pushwait": check_pushwait,
    "secrets": check_secrets,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Nullpunkt repository checks.")
    parser.add_argument("--only", action="append", choices=sorted(CHECKS),
                        help="Run only the named check (repeatable).")
    parser.add_argument("--list", action="store_true", help="List available checks and exit.")
    parser.add_argument("--quiet", action="store_true", help="Only print failures.")
    args = parser.parse_args(argv)

    if args.list:
        for name, func in CHECKS.items():
            print(f"{name:12s} {(func.__doc__ or '').strip().splitlines()[0]}")
        return 0

    selected = args.only or list(CHECKS)
    failures: list[str] = []
    for name in selected:
        try:
            detail = CHECKS[name]()
            if not args.quiet:
                print(f"{GREEN}PASS{RESET} {name:10s} {DIM}{detail}{RESET}")
        except CheckFailed as exc:
            failures.append(name)
            print(f"{RED}FAIL{RESET} {name:10s} {exc}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - report, never crash the runner
            failures.append(name)
            print(f"{RED}FAIL{RESET} {name:10s} unexpected {type(exc).__name__}: {exc}", file=sys.stderr)

    print()
    if failures:
        print(f"{RED}{len(failures)} check(s) failed:{RESET} {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"{GREEN}All {len(selected)} check(s) passed.{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
