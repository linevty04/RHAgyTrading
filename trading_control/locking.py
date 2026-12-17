"""Cross-process lock. Persistent lock files are harmless after process exit."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
import time

LOG = logging.getLogger(__name__)


@contextmanager
def exclusive(path, timeout: float = 5.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout or 0.0))
    with open(path, 'a+b') as f:
        f.seek(0, 2)
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        while True:
            f.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, OSError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.025)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def _cuda_sync_quiet() -> None:
    """Flushes queued CUDA work before releasing cross-process GPU lock so WDDM never sees overlapping bursts."""
    try:
        import sys
        torch_mod = sys.modules.get('torch')
        if (
            torch_mod is not None
            and isinstance(getattr(torch_mod, '__version__', None), str)
            and hasattr(torch_mod, 'cuda')
            and torch_mod.cuda.is_available()
        ):
            torch_mod.cuda.synchronize()
    except Exception:
        pass


@contextmanager
def cuda_gpu_burst_lock(root, timeout: float = 90.0, stale_seconds: float = 180.0, caller: str = ''):
    """Cross-process CUDA compute burst serializer (`root / 'logs' / 'cuda_gpu.lock'`).

    Prevents Windows WDDM deadlocks when `options_worker`, `ci_proto`, and `quant_worker`
    submit simultaneous CUDA workloads on a shared RTX GPU. Uses OS-level advisory/byte-range
    locking (kernel auto-releases on crash) with bounded timeout & stale-metadata diagnostics.
    """
    lock_path = Path(root) / 'logs' / 'cuda_gpu.lock'
    meta_path = Path(root) / 'logs' / 'cuda_gpu.lock.meta'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    try:
        with exclusive(lock_path, timeout=max(0.0, float(timeout or 0.0))):
            acquired = True
            try:
                meta_path.write_text(
                    json.dumps(
                        {
                            'pid': os.getpid(),
                            'caller': str(caller or ''),
                            'acquired_at': datetime.now(timezone.utc).isoformat(),
                            'epoch': time.time(),
                        }
                    ),
                    encoding='utf-8',
                )
            except OSError:
                pass
            try:
                yield True
            finally:
                _cuda_sync_quiet()
                try:
                    meta_path.unlink(missing_ok=True)
                except OSError:
                    pass
    except (PermissionError, OSError):
        if acquired:
            raise
        stale_info = ''
        try:
            if meta_path.is_file():
                meta_obj = json.loads(meta_path.read_text(encoding='utf-8'))
                age_s = max(0.0, time.time() - float(meta_obj.get('epoch') or 0.0))
                stale_info = f" holder_pid={meta_obj.get('pid')} caller={meta_obj.get('caller')} age={age_s:.1f}s"
                if age_s >= float(stale_seconds or 180.0):
                    stale_info += ' (STALE)'
        except Exception:
            pass
        LOG.warning(
            'cuda_gpu_burst_lock timeout after %.1fs for caller=%s;%s skipping/deferring CUDA burst',
            float(timeout or 0.0),
            caller or 'unknown',
            stale_info,
        )
        yield False
