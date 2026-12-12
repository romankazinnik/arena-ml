# Sourced by arena.sh and kaggle_part/kaggle.sh: finds the one Python environment the kit runs in.
# Order: ARENA_PYTHON (a path you set), then <kit>/.venv, then the python of the environment that is active now.
arena_python() {
  local root="$1" cand
  if [ -n "${ARENA_PYTHON:-}" ]; then
    if [ -x "$ARENA_PYTHON" ]; then echo "$ARENA_PYTHON"; return 0; fi
    echo "FAIL  ARENA_PYTHON is set to '$ARENA_PYTHON', which is not a program that can be run." >&2
    echo "      Fix: set it to the python of your environment, for example:  export ARENA_PYTHON=\"\$(which python)\"" >&2
    return 1
  fi
  if [ -x "$root/.venv/bin/python" ]; then echo "$root/.venv/bin/python"; return 0; fi
  for cand in python python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      command -v "$cand"; return 0
    fi
  done
  echo "FAIL  no Python 3.10 or newer was found." >&2
  echo "      Fix: activate the environment that holds your libraries (for example:  conda activate arena," >&2
  echo "      or:  source ~/arena-env/bin/activate), or set ARENA_PYTHON to its python. Then run this command again." >&2
  return 1
}
