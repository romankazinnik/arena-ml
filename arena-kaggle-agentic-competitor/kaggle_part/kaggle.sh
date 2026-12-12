#!/bin/bash
# Launcher of the Kaggle part. It runs in the same Python environment as the core (see docs/SETUP.md):
# that environment needs the packages 'kaggle' and 'six'.  bash kaggle_part/kaggle.sh check  says what is missing.
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$DIR")"
. "$ROOT/python_env.sh"
PY="$(arena_python "$ROOT")" || exit 1
if [ "$1" = "selftest" ]; then
  exec "$PY" "$DIR/selftest_kaggle.py"
fi
exec "$PY" "$DIR/kaggle_tool.py" "$@"
