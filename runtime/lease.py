"""Per-pack OS-owned lease. Never unlink the lock file (inode races)."""
from pathlib import Path
import os


def acquire(path, wait=0.0):
    """Take the lease; ``wait`` seconds are allowed for a previous holder to exit (restart)."""
    import time
    deadline = time.monotonic() + max(0.0, wait)
    while True:
        try:
            return _acquire(path)
        except ValueError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)


def _acquire(path):
    path = Path(path)
    if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
        raise ValueError(f'Unsafe lock path: {path}')
    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    handle = os.fdopen(fd, 'r+b')
    try:
        if os.fstat(fd).st_size == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise ValueError(f'Another installation or loaded pack holds {path.name}. Stop or disable the pack and restart before replacement.') from exc
    except BaseException:
        handle.close()
        raise
    return handle


def pack_lease(target, wait=0.0):
    target = Path(target)
    return acquire(target.parent / ('.' + target.name + '.install.lock'), wait)
