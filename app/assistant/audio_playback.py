"""Cross-process coordination for the shared mirror speaker."""

import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


import threading

_identity = getattr(os, "getuid", lambda: os.environ.get("USERNAME", "user"))()
_lock_path = Path(tempfile.gettempdir()) / f"reflectai-speaker-{_identity}.lock"
_process_thread_lock = threading.Lock()


def _lock_file(blocking):
    descriptor = os.open(_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    if os.name == "nt":
        import msvcrt

        os.write(descriptor, b"\0") if os.fstat(descriptor).st_size == 0 else None
        while True:
            try:
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
                return descriptor
            except OSError:
                if not blocking:
                    os.close(descriptor)
                    return None
                time.sleep(0.02)

    import fcntl

    operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
    try:
        fcntl.flock(descriptor, operation)
        return descriptor
    except (BlockingIOError, OSError):
        os.close(descriptor)
        return None


def _unlock_file(descriptor):
    if descriptor is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
    except Exception:
        pass
    finally:
        try:
            os.close(descriptor)
        except Exception:
            pass


@contextmanager
def speaker_playback_lock():
    _process_thread_lock.acquire()
    descriptor = None
    try:
        descriptor = _lock_file(blocking=True)
        yield
    finally:
        try:
            if descriptor is not None:
                _unlock_file(descriptor)
        finally:
            _process_thread_lock.release()


def is_speaker_busy():
    if _process_thread_lock.locked():
        return True
    descriptor = _lock_file(blocking=False)
    if descriptor is None:
        return True
    _unlock_file(descriptor)
    return False
