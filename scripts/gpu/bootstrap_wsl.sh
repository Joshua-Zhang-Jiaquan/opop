#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
CANONICAL_LOCK="$REPO_DIR/gpu-env/lock.json"
LOCK_PATH="$CANONICAL_LOCK"
JSON_PATH=""
PYTHON_BIN="/usr/bin/python3"
VERIFY_ONLY=false

usage() {
  printf '%s\n' "usage: bootstrap_wsl.sh --verify-only --json PATH [--lock PATH] [--python /usr/bin/python3]"
}

normalize_path() {
  local value="$1"
  if [[ "$value" =~ ^[A-Za-z]:\\ ]] && command -v wslpath >/dev/null 2>&1; then
    wslpath -u "$value"
  else
    printf '%s\n' "$value"
  fi
}

write_cli_report() {
  local status="$1"
  local detail="$2"
  if [[ -n "$JSON_PATH" ]]; then
    mkdir -p -- "$(dirname -- "$JSON_PATH")"
    printf '{"detail":"%s","installation_attempted":false,"schema_version":1,"status":"%s"}\n' \
      "$detail" "$status" > "$JSON_PATH"
  fi
}

fail_cli() {
  local detail="$1"
  write_cli_report "cli_invalid" "$detail"
  printf '{"detail":"%s","status":"cli_invalid"}\n' "$detail" >&2
  exit 64
}

args=("$@")
for ((index = 0; index < ${#args[@]}; index++)); do
  if [[ "${args[index]}" == "--json" ]] && ((index + 1 < ${#args[@]})) && [[ "${args[index + 1]}" != --* ]]; then
    JSON_PATH="$(normalize_path "${args[index + 1]}")"
    write_cli_report "verification_incomplete" "verification did not complete"
    break
  fi
done

while (($#)); do
  case "$1" in
    --verify-only)
      [[ "$VERIFY_ONLY" == false ]] || fail_cli "duplicate --verify-only"
      VERIFY_ONLY=true
      shift
      ;;
    --json)
      (($# >= 2)) && [[ "$2" != --* ]] || fail_cli "--json requires a value"
      JSON_PATH="$(normalize_path "$2")"
      shift 2
      ;;
    --lock)
      (($# >= 2)) && [[ "$2" != --* ]] || fail_cli "--lock requires a value"
      LOCK_PATH="$(normalize_path "$2")"
      shift 2
      ;;
    --python)
      (($# >= 2)) && [[ "$2" != --* ]] || fail_cli "--python requires a value"
      [[ "$2" == "/usr/bin/python3" || "$2" == "/usr/bin/python3.12" ]] || fail_cli "--python must be the trusted WSL Python 3.12"
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail_cli "unknown option"
      ;;
  esac
done

[[ "$VERIFY_ONLY" == true ]] || fail_cli "--verify-only is required"
[[ -n "$JSON_PATH" ]] || fail_cli "--json requires a value"
[[ -x "$PYTHON_BIN" ]] || fail_cli "trusted WSL Python 3.12 is unavailable"
[[ "$(realpath -- "$PYTHON_BIN")" == "/usr/bin/python3.12" ]] || fail_cli "--python must resolve to /usr/bin/python3.12"

"$PYTHON_BIN" -I -c \
  'import runpy, sys; script_dir = sys.argv.pop(1); script = sys.argv.pop(1); sys.path.insert(0, script_dir); runpy.run_path(script, run_name="__main__")' \
  "$SCRIPT_DIR" "$SCRIPT_DIR/verify_wsl.py" "$LOCK_PATH" "$JSON_PATH" "$CANONICAL_LOCK"
