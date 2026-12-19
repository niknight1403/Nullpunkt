#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nullpunkt - push a render job to the free Kaggle 2x NVIDIA T4 runner.
#
# The Kaggle CLI only uploads a single script file, so this script builds a
# staging directory that contains render_scene.py with the job payload (scene
# JSON + CLI args) injected, plus a rewritten kernel-metadata.json.
#
# Usage:
#   ./kaggle/push_job.sh --scene scenes/example_nullpunkt_001.json --mode draft
#   ./kaggle/push_job.sh --scene nullpunkt_001 --mode final --wait
#   ./kaggle/push_job.sh --scene scenes/example_nullpunkt_001.json --check-only
#
# Environment (never hardcode these). Two supported auth routes:
#   KAGGLE_API_TOKEN                      modern token from kaggle.com/settings/api
#   KAGGLE_USERNAME + KAGGLE_KEY          legacy kaggle.json credentials
# KAGGLE_USERNAME is also used for the kernel id; without it the username is
# read back from the token.
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
STAGING_DIR="${SCRIPT_DIR}/.kaggle_staging"

SCENE=""
MODE=""
WAIT=0
CHECK_ONLY=0
PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

log()  { printf '\033[0;36m[push_job]\033[0m %s\n' "$*"; }
warn() { printf '\033[0;33m[push_job] WARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[0;31m[push_job] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

trap 'die "failed at line ${LINENO}: ${BASH_COMMAND}"' ERR

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene)       SCENE="${2:-}"; shift 2 ;;
    --mode)        MODE="${2:-}"; shift 2 ;;
    --wait)        WAIT=1; shift ;;
    --check-only)  CHECK_ONLY=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             die "unknown argument: $1 (try --help)" ;;
  esac
done

[[ -n "${SCENE}" ]] || die "--scene is required (path or scene id, e.g. nullpunkt_001)"
[[ -z "${MODE}" || "${MODE}" == "draft" || "${MODE}" == "final" ]] \
  || die "--mode must be 'draft' or 'final', got '${MODE}'"

# --- 1. resolve the scene file ------------------------------------------------
resolve_scene() {
  local raw="$1"
  if [[ -f "${raw}" ]]; then printf '%s\n' "${raw}"; return 0; fi
  if [[ -f "${REPO_ROOT}/${raw}" ]]; then printf '%s\n' "${REPO_ROOT}/${raw}"; return 0; fi
  if [[ -f "${REPO_ROOT}/scenes/${raw}" ]]; then printf '%s\n' "${REPO_ROOT}/scenes/${raw}"; return 0; fi
  if [[ -f "${REPO_ROOT}/scenes/${raw}.json" ]]; then printf '%s\n' "${REPO_ROOT}/scenes/${raw}.json"; return 0; fi
  return 1
}
SCENE_PATH="$(resolve_scene "${SCENE}")" || die "scene not found: ${SCENE}"
log "scene: ${SCENE_PATH}"

# --- 2. validate before spending GPU minutes ---------------------------------
"${PYTHON_BIN}" "${REPO_ROOT}/render/validate_scene.py" "${SCENE_PATH}" --quiet \
  || die "scene validation failed - fix the scene before pushing"
log "scene schema: valid"

# --- 3. credentials -----------------------------------------------------------
# Kaggle CLI 2.x prefers KAGGLE_API_TOKEN (username is read from the token),
# older CLIs and kaggle.json setups use KAGGLE_USERNAME + KAGGLE_KEY.
AUTH_MODE=""
if [[ -n "${KAGGLE_API_TOKEN:-}" ]]; then
  AUTH_MODE="api-token"
elif [[ -n "${KAGGLE_USERNAME:-}" && -n "${KAGGLE_KEY:-}" ]]; then
  AUTH_MODE="legacy-key"
fi

if [[ -z "${AUTH_MODE}" ]]; then
  if [[ ${CHECK_ONLY} -eq 1 ]]; then
    warn "no Kaggle credentials in the environment (expected in check-only mode)"
  else
    die "no Kaggle credentials found.
  Set KAGGLE_API_TOKEN (kaggle.com/settings/api -> Generate New Token), or
  KAGGLE_USERNAME + KAGGLE_KEY from the legacy kaggle.json."
  fi
else
  log "credentials: ${AUTH_MODE}"
fi

resolve_username() {
  if [[ -n "${KAGGLE_USERNAME:-}" ]]; then
    printf '%s\n' "${KAGGLE_USERNAME}"
    return 0
  fi
  "${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
import sys

try:
    import kaggle

    api = kaggle.KaggleApi()
    api.authenticate()
    print(api.config_values.get("username", "") or "")
except Exception:
    print("")
PY
}

KAGGLE_USER="$(resolve_username)"
if [[ -z "${KAGGLE_USER}" ]]; then
  if [[ ${CHECK_ONLY} -eq 1 ]]; then
    warn "could not determine the Kaggle username (check-only mode)"
    KAGGLE_USER="check-only-user"
  else
    die "could not determine the Kaggle username.
  Set the KAGGLE_USERNAME secret, or use a valid KAGGLE_API_TOKEN."
  fi
fi
log "kaggle user: ${KAGGLE_USER}"

# --- 4. build the staging directory -----------------------------------------
if [[ -d "${STAGING_DIR}" ]]; then
  find "${STAGING_DIR}" -mindepth 1 -delete
fi
mkdir -p "${STAGING_DIR}"

SCENE_ID="$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "${SCENE_PATH}")"
KERNEL_SLUG="nullpunkt-${SCENE_ID//_/-}"
KERNEL_ID="${KAGGLE_USER}/${KERNEL_SLUG}"

# 4a. code file: render_scene.py + injected job payload
KAGGLE_ARGS=()
if [[ -n "${MODE}" ]]; then KAGGLE_ARGS+=(--mode "${MODE}"); fi

"${PYTHON_BIN}" - "${REPO_ROOT}/render/render_scene.py" "${SCENE_PATH}" "${STAGING_DIR}/render_scene.py" \
                "${KAGGLE_ARGS[@]+"${KAGGLE_ARGS[@]}"}" <<'PY'
import json
import pathlib
import sys

src_path, scene_path, out_path = (pathlib.Path(arg) for arg in sys.argv[1:4])
extra_args = sys.argv[4:]
source = src_path.read_text(encoding="utf-8")
scene = json.loads(scene_path.read_text(encoding="utf-8"))

needle = "INLINE_JOB: dict[str, Any] | None = None"
if needle not in source:
    sys.exit("render_scene.py is missing the INLINE_JOB marker - refusing to stage")
payload = json.dumps({"scene": scene, "args": extra_args, "scene_dir": "/kaggle/working"},
                     ensure_ascii=False, indent=2)
source = source.replace(needle, f"INLINE_JOB: dict[str, Any] | None = {payload}", 1)
out_path.write_text(source, encoding="utf-8")
print(f"staged code file: {out_path} ({len(source)} bytes)")
PY

# 4b. kernel metadata with the real Kaggle account
"${PYTHON_BIN}" - "${SCRIPT_DIR}/kernel-metadata.json" "${STAGING_DIR}/kernel-metadata.json" \
                "${KERNEL_ID}" "Nullpunkt Render ${SCENE_ID}" <<'PY'
import json
import pathlib
import sys

template_path, out_path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
kernel_id, title = sys.argv[3], sys.argv[4]
meta = json.loads(template_path.read_text(encoding="utf-8"))
meta["id"] = kernel_id
meta["title"] = title
meta["code_file"] = "render_scene.py"          # staged next to this metadata
meta["enable_gpu"] = True
meta["enable_internet"] = True
meta["kernel_type"] = "script"
out_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print(f"staged metadata: {out_path} -> {kernel_id}")
PY

if [[ ${CHECK_ONLY} -eq 1 ]]; then
  log "staging OK: ${STAGING_DIR}"
  "${PYTHON_BIN}" -m py_compile "${STAGING_DIR}/render_scene.py" || die "staged code file does not compile"
  log "check-only finished (nothing pushed)"
  exit 0
fi

# --- 5. push -----------------------------------------------------------------
command -v kaggle >/dev/null 2>&1 || die "kaggle CLI not found. Install it with: pip install 'kaggle>=2.2,<3'"

PUSH_ARGS=(-p "${STAGING_DIR}")
# Kaggle CLI >= 2.x can request the exact accelerator: NvidiaTeslaT4 == GPU T4 x2.
if kaggle kernels push --help 2>/dev/null | grep -q -- "--accelerator"; then
  PUSH_ARGS+=(--accelerator NvidiaTeslaT4)
  log "accelerator requested: NvidiaTeslaT4 (GPU T4 x2)"
else
  warn "this kaggle CLI cannot select an accelerator; the kernel default (GPU T4 x2) is used"
fi

log "pushing ${KERNEL_ID} to the free GPU runner"
kaggle kernels push "${PUSH_ARGS[@]}" || die "kaggle kernels push failed (check the token, phone verification and GPU quota)"

log "job pushed: https://www.kaggle.com/code/${KERNEL_ID}"

# --- 6. optional wait + output download --------------------------------------
if [[ ${WAIT} -eq 1 ]]; then
  log "waiting for the kernel to finish (max 60 min)"
  STATUS="unknown"
  for _ in $(seq 1 120); do
    STATUS="$(kaggle kernels status "${KERNEL_ID}" 2>/dev/null || echo "unknown")"
    log "status: ${STATUS}"
    case "${STATUS}" in
      *complete*) break ;;
      *error*|*failed*|*cancel*)
        kaggle kernels logs "${KERNEL_ID}" 2>/dev/null | tail -60 || true
        die "kernel ended with status: ${STATUS}"
        ;;
    esac
    sleep 30
  done
  case "${STATUS}" in
    *complete*) ;;
    *) die "kernel did not finish within the wait window (last status: ${STATUS})" ;;
  esac
  mkdir -p "${REPO_ROOT}/outputs"
  kaggle kernels output "${KERNEL_ID}" -p "${REPO_ROOT}/outputs" \
    && log "outputs downloaded to ${REPO_ROOT}/outputs" \
    || warn "could not download kernel output"
fi

log "done"
