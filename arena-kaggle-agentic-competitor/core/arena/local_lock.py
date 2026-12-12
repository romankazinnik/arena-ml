"""Optional Linux process lock for the local Codex deployment."""
from contextlib import contextmanager
import os
@contextmanager
def lock(key, nonblocking=False):
    path=os.environ.get(key)
    if not path:
        yield
        return
    import fcntl
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield
