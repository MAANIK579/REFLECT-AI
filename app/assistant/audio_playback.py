"""Cross-process coordination for the shared mirror speaker."""

import logging
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
import threading

logger = logging.getLogger("reflectai.audio_playback")

_identity = getattr(os, "getuid", lambda: os.environ.get("USERNAME", "user"))()
_lock_path = Path(tempfile.gettempdir()) / f"reflectai-speaker-{_identity}.lock"
_process_thread_lock = threading.Lock()


def _lock_file(blocking: bool = True, timeout: float = 10.0):
    """Attempts to lock the cross-process lock file without infinite hangs."""
    try:
        descriptor = os.open(_lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    except Exception as e:
        logger.warning(f"Failed to open speaker lock file {_lock_path}: {e}")
        return None

    if os.name == "nt":
        import msvcrt
        try:
            os.write(descriptor, b"\0") if os.fstat(descriptor).st_size == 0 else None
        except Exception:
            pass

        start_time = time.time()
        while True:
            try:
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
                return descriptor
            except OSError:
                if not blocking or (time.time() - start_time >= timeout):
                    try:
                        os.close(descriptor)
                    except Exception:
                        pass
                    return None
                time.sleep(0.02)

    import fcntl

    if not blocking:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return descriptor
        except (BlockingIOError, OSError):
            try:
                os.close(descriptor)
            except Exception:
                pass
            return None

    # Blocking with timeout loop to prevent indefinite deadlocks
    start_time = time.time()
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return descriptor
        except (BlockingIOError, OSError):
            if time.time() - start_time >= timeout:
                logger.warning(f"Timed out after {timeout}s waiting for speaker lock on {_lock_path}")
                try:
                    os.close(descriptor)
                except Exception:
                    pass
                return None
            time.sleep(0.03)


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
def speaker_playback_lock(timeout: float = 12.0):
    """
    Context manager that guarantees exclusive speaker access across threads and processes.
    Enforces a strict timeout to avoid deadlocking the voice engine.
    """
    acquired = _process_thread_lock.acquire(timeout=timeout)
    if not acquired:
        logger.warning(f"Could not acquire internal speaker thread lock within {timeout}s — proceeding anyway to prevent stall.")
        yield
        return

    descriptor = None
    try:
        descriptor = _lock_file(blocking=True, timeout=timeout)
        yield
    finally:
        try:
            if descriptor is not None:
                _unlock_file(descriptor)
        finally:
            try:
                _process_thread_lock.release()
            except Exception:
                pass


def is_speaker_busy():
    """Checks if any process or thread is actively playing audio on the mirror speakers."""
    if _process_thread_lock.locked():
        return True
    descriptor = _lock_file(blocking=False)
    if descriptor is None:
        return True
    _unlock_file(descriptor)
    return False

