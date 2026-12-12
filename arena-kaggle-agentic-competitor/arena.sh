#!/bin/bash
# Launcher. The kit installs nothing: it runs in the Python environment you prepared (see docs/SETUP.md).
DIR="$(cd "$(dirname "$0")" && pwd)"
. "$DIR/python_env.sh"
PY="$(arena_python "$DIR")" || exit 1
if [ "$1" = "py" ]; then
  shift
  exec "$PY" "$@"
fi
case " $* " in *" --chat "*) CHAT=1 ;; *) CHAT=0 ;; esac
if [ "$1" = "doctor" ] && [ "$CHAT" = "0" ] && [ -f "$DIR/kaggle_part/kaggle.sh" ]; then
  "$PY" "$DIR/core/run.py" "$@"
  core=$?
  echo
  echo "Kaggle part (needed only for Kaggle competitions)"
  bash "$DIR/kaggle_part/kaggle.sh" check
  kag=$?
  [ $kag -ne 0 ] && echo "      The core does not need the Kaggle part; fix the line above before a Kaggle competition."
  exit $core
fi
exec "$PY" "$DIR/core/run.py" "$@"
