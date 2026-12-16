"""Cross-platform memory budgeting, execution width discipline, CPU ISA checks,
full-page raster guards, and a restartable heavy-processing subprocess pool."""

from __future__ import annotations

import ctypes
import gc
import multiprocessing
import os
import platform
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

_TRUE_ENV_VALUES = {"1", "true", "yes", "on"}
_FALSE_ENV_VALUES = {"0", "false", "no", "off"}

DEFAULT_WIDTH_BUCKETS: tuple[int, ...] = (
    128,
    192,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    1792,
    2048,
    2560,
    3072,
    3584,
    4096,
)


def _parse_bool_env(value: str | None) -> bool | None:
    if value is None:
        return None
    token = value.strip().lower()
    if token in _TRUE_ENV_VALUES:
        return True
    if token in _FALSE_ENV_VALUES:
        return False
    return None


@dataclass
class MemoryBudgetConfig:
    soft_budget_mb: int = 2200
    hard_budget_mb: int = 2500
    worker_rss_limit_mb: int = 900
    max_tasks_per_worker: int = 50
    giant_spread_mp: float = 20.0
    low_ram_threshold_gb: float = 10.0

    @classmethod
    def from_env(cls) -> "MemoryBudgetConfig":
        config = cls()
        hard_env_applied = False
        raw_budget = os.environ.get("TYPOLITH_MEMORY_BUDGET_MB")
        if raw_budget is not None:
            try:
                hard_budget = int(raw_budget.strip())
            except (TypeError, ValueError):
                hard_budget = None
            if hard_budget is not None and hard_budget > 0:
                config.hard_budget_mb = hard_budget
                config.soft_budget_mb = min(
                    config.soft_budget_mb, int(config.hard_budget_mb * 0.88)
                )
                hard_env_applied = True
        low_ram_flag = _parse_bool_env(os.environ.get("TYPOLITH_LOW_RAM"))
        if low_ram_flag is True and not hard_env_applied:
            config.hard_budget_mb = max(256, int(config.hard_budget_mb * 0.75))
            config.soft_budget_mb = min(
                config.soft_budget_mb, int(config.hard_budget_mb * 0.88)
            )
        return config


def _rusage_self_mb() -> float:
    try:
        import resource
    except Exception:
        return 0.0
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if not usage or usage <= 0:
            return 0.0
        if sys.platform == "darwin":
            return max(0.0, float(usage) / (1024.0 * 1024.0))
        return max(0.0, float(usage) / 1024.0)
    except Exception:
        return 0.0


def _read_rss_linux(pid: int, self_pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return max(0.0, float(parts[1]) / 1024.0)
    except Exception:
        pass
    if pid == self_pid:
        return _rusage_self_mb()
    return 0.0


def _read_rss_macos(pid: int, self_pid: int) -> float:
    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if completed.returncode == 0:
            parts = completed.stdout.strip().split()
            if parts:
                return max(0.0, float(parts[0]) / 1024.0)
    except Exception:
        pass
    if pid == self_pid:
        return _rusage_self_mb()
    return 0.0


def _read_rss_windows(pid: int) -> float:
    try:
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        process_query_limited = 0x1000
        process_query_information = 0x0400
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            handle = kernel32.OpenProcess(process_query_information, False, int(pid))
        if not handle:
            return 0.0
        try:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            ok = psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if not ok:
                return 0.0
            return max(0.0, float(counters.WorkingSetSize) / (1024.0 * 1024.0))
        finally:
            try:
                kernel32.CloseHandle(handle)
            except Exception:
                pass
    except Exception:
        return 0.0


def read_process_rss_mb(pid: int | None = None) -> float:
    """Return resident set size for the process in MiB, or 0.0 if unavailable."""
    self_pid = os.getpid()
    target = self_pid if pid is None else int(pid)
    try:
        if sys.platform.startswith("linux"):
            return _read_rss_linux(target, self_pid)
        if sys.platform == "darwin":
            return _read_rss_macos(target, self_pid)
        if sys.platform.startswith("win"):
            return _read_rss_windows(target)
        if target == self_pid:
            return _rusage_self_mb()
    except Exception:
        pass
    return 0.0


def detect_total_ram_gb() -> float | None:
    """Return total physical memory in GiB, or None when it cannot be determined."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            total = float(parts[1]) / (1024.0 * 1024.0)
                            return total if total > 0 else None
            return None
        if sys.platform == "darwin":
            completed = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if completed.returncode == 0:
                total = float(completed.stdout.strip()) / (1024.0 ** 3)
                return total if total > 0 else None
            return None
        if sys.platform.startswith("win"):
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = float(status.ullTotalPhys) / (1024.0 ** 3)
                return total if total > 0 else None
    except Exception:
        return None
    return None


def is_low_ram_host(threshold_gb: float = 10.0) -> bool:
    """Return True when the environment or detected physical memory is low."""
    override = _parse_bool_env(os.environ.get("TYPOLITH_LOW_RAM"))
    if override is not None:
        return override
    total_gb = detect_total_ram_gb()
    if total_gb is None:
        return False
    return float(total_gb) < float(threshold_gb)


def detect_cpu_isa_features() -> dict[str, Any]:
    """Return a best-effort description of relevant CPU instruction support."""
    arch = ""
    is_x86_64 = False
    is_arm64 = False
    has_avx2 = False
    has_vnni = False
    try:
        arch = platform.machine().lower()
        is_x86_64 = arch in {"x86_64", "amd64"}
        is_arm64 = arch in {"arm64", "aarch64"}
        if sys.platform.startswith("linux"):
            tokens: set[str] = set()
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        lowered = line.lower()
                        if lowered.startswith("flags") or lowered.startswith(
                            "features"
                        ):
                            _, _, rest = lowered.partition(":")
                            tokens.update(rest.split())
            except Exception:
                tokens = set()
            has_avx2 = "avx2" in tokens
            has_vnni = bool(
                {"avx512_vnni", "avx512vnni", "avx_vnni"} & tokens
            )
        elif sys.platform == "darwin":
            try:
                completed = subprocess.run(
                    ["sysctl", "-n", "hw.optional.avx2_0"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
                if completed.returncode == 0 and completed.stdout.strip() == "1":
                    has_avx2 = True
            except Exception:
                pass
            try:
                completed = subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.leaf7_features"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
                if completed.returncode == 0:
                    features = completed.stdout.upper()
                    if "AVX2" in features:
                        has_avx2 = True
                    if "VNNI" in features:
                        has_vnni = True
            except Exception:
                pass
        elif sys.platform.startswith("win"):
            try:
                has_avx2 = bool(
                    ctypes.windll.kernel32.IsProcessorFeaturePresent(40)
                )
            except Exception:
                has_avx2 = False
    except Exception:
        pass
    return {
        "arch": arch,
        "is_x86_64": bool(is_x86_64),
        "is_arm64": bool(is_arm64),
        "has_avx2": bool(has_avx2),
        "has_vnni": bool(has_vnni),
    }


def should_allow_dynamic_int8_on_cpu(
    isa: dict[str, Any] | None = None,
    *,
    static_s8s8_approved: bool = False,
) -> bool:
    """Decide whether dynamic 8-bit CPU scheduling is permitted on this host."""
    if static_s8s8_approved:
        return True
    features = detect_cpu_isa_features() if isa is None else isa
    if features.get("is_arm64"):
        return True
    if features.get("is_x86_64"):
        return bool(features.get("has_vnni"))
    return False


def bucket_line_width(
    width: int,
    *,
    width_multiple: int = 4,
    max_width: int = 4096,
    buckets: Sequence[int] = DEFAULT_WIDTH_BUCKETS,
) -> int:
    """Snap a width up to a stable bucket and alignment within max_width."""
    requested = max(1, int(width))
    max_w = max(1, int(max_width))
    multiple = max(1, int(width_multiple))
    if requested >= max_w:
        chosen = max_w
    else:
        ordered = sorted(int(value) for value in buckets if int(value) > 0)
        chosen = max_w
        for value in ordered:
            if value >= requested:
                chosen = value
                break
        if chosen > max_w:
            chosen = max_w
    aligned = ((chosen + multiple - 1) // multiple) * multiple
    if aligned <= max_w:
        return aligned
    floor_aligned = (max_w // multiple) * multiple
    if floor_aligned >= 1 and floor_aligned >= requested:
        return floor_aligned
    return max_w


def _safe_set_session_config_entry(
    sess_options: Any, key: str, value: str
) -> bool:
    try:
        sess_options.add_session_config_entry(key, value)
        return True
    except Exception:
        return False


def configure_low_ram_ort_options(
    sess_options: Any,
    *,
    low_ram: bool | None = None,
    dynamic_shape: bool = True,
) -> dict[str, Any]:
    """Apply conservative session options and report what was accepted."""
    resolved_low_ram = is_low_ram_host() if low_ram is None else bool(low_ram)
    applied: dict[str, Any] = {
        "low_ram": resolved_low_ram,
        "denormal_as_zero": False,
        "allow_spinning_disabled": False,
        "mem_pattern_disabled": False,
    }
    applied["denormal_as_zero"] = _safe_set_session_config_entry(
        sess_options, "session.set_denormal_as_zero", "1"
    )
    if resolved_low_ram:
        applied["allow_spinning_disabled"] = _safe_set_session_config_entry(
            sess_options, "session.intra_op.allow_spinning", "0"
        )
        if dynamic_shape:
            try:
                sess_options.enable_mem_pattern = False
                applied["mem_pattern_disabled"] = True
            except Exception:
                pass
    return applied


def make_ort_run_options(*, shrink_arena: bool = False, shrink_gpu: bool = False) -> Any:
    """Create runtime run options, optionally requesting arena shrinkage."""
    try:
        import onnxruntime as ort
    except Exception:
        class _FallbackRunOptions:
            def __init__(self) -> None:
                self.entries: dict[str, str] = {}

            def add_run_config_entry(self, key: str, value: str) -> None:
                self.entries[key] = value

        options: Any = _FallbackRunOptions()
    else:
        options = ort.RunOptions()
    if shrink_arena:
        try:
            arenas = "cpu:0;gpu:0" if shrink_gpu else "cpu:0"
            options.add_run_config_entry(
                "memory.enable_memory_arena_shrinkage", arenas
            )
        except Exception:
            pass
    return options


_CACHE_CLEARERS_LOCK = threading.Lock()
_CACHE_CLEARERS: list[Callable[[], int]] = []
_CACHE_CLEARER_IDS: set[int] = set()


def register_session_cache_clearer(fn: Callable[[], int]) -> None:
    """Register a callback that clears cached sessions and returns a count."""
    if not callable(fn):
        return
    with _CACHE_CLEARERS_LOCK:
        marker = id(fn)
        if marker in _CACHE_CLEARER_IDS:
            return
        _CACHE_CLEARER_IDS.add(marker)
        _CACHE_CLEARERS.append(fn)


def release_ort_session_caches() -> dict[str, Any]:
    """Run all registered session clearers, collect garbage, and report RSS."""
    rss_before_mb = float(read_process_rss_mb())
    with _CACHE_CLEARERS_LOCK:
        clearers = list(_CACHE_CLEARERS)
    cleared_sessions = 0
    for clearer in clearers:
        try:
            value = clearer()
            if value:
                cleared_sessions += int(value)
        except Exception:
            continue
    try:
        gc.collect()
    except Exception:
        pass
    rss_after_mb = float(read_process_rss_mb())
    return {
        "cleared_sessions": int(cleared_sessions),
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
    }


def is_giant_spread(
    width: int, height: int, *, megapixels_threshold: float = 20.0
) -> bool:
    """Return True when the raster area meets or exceeds the megapixel limit."""
    try:
        if width <= 0 or height <= 0:
            return False
        area_mp = (float(width) * float(height)) / 1_000_000.0
        return area_mp >= float(megapixels_threshold)
    except Exception:
        return False


def downsample_for_analysis(img: Image.Image, *, max_side: int = 2048) -> Image.Image:
    """Proportionally reduce an image so its longest side is at most max_side."""
    limit = max(1, int(max_side))
    width, height = img.size
    longest = max(width, height)
    if longest <= limit:
        return img
    if width >= height:
        new_w = limit
        new_h = max(1, int(round(height * (limit / float(width)))))
    else:
        new_h = limit
        new_w = max(1, int(round(width * (limit / float(height)))))
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def compute_downsampled_luma_p90(
    img: Image.Image, *, max_side: int = 1024
) -> float:
    """Compute the 90th percentile luminance after downsampling to a small raster."""
    small = downsample_for_analysis(img, max_side=max_side)
    try:
        if small.mode == "L":
            lum = np.asarray(small, dtype=np.float32)
        else:
            if small.mode != "RGB":
                small = small.convert("RGB")
            array = np.asarray(small, dtype=np.float32)
            if array.ndim == 2:
                lum = array
            else:
                lum = (
                    0.299 * array[..., 0]
                    + 0.587 * array[..., 1]
                    + 0.114 * array[..., 2]
                )
        if lum.size == 0:
            return 0.0
        return round(float(np.percentile(lum, 90.0)), 1)
    except Exception:
        return 0.0


def _worker_loop(conn: Any) -> None:
    """Serve (fn, args, kwargs) tasks over a pipe until a sentinel or EOF."""
    try:
        while True:
            try:
                task = conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                return
            if task is None:
                return
            fn, args, kwargs = task
            try:
                result = fn(*args, **kwargs)
                ok = True
                payload: Any = result
            except Exception:
                ok = False
                payload = traceback.format_exc()
            rss_mb = read_process_rss_mb()
            try:
                conn.send((ok, payload, rss_mb))
            except (EOFError, BrokenPipeError, OSError):
                return
            except Exception:
                try:
                    conn.send((False, "unserializable worker result", rss_mb))
                except Exception:
                    return
    finally:
        try:
            conn.close()
        except Exception:
            pass


class HeavyWorkerPool:
    """A restartable, lock-protected subprocess pool for heavy raster tasks."""

    def __init__(self, config: MemoryBudgetConfig | None = None) -> None:
        self.config = config if config is not None else MemoryBudgetConfig.from_env()
        self._lock = threading.Lock()
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: Any = None
        self._conn: Any = None
        self._worker_pid: int | None = None
        self.restarts = 0
        self.tasks_completed = 0
        self.tasks_since_restart = 0
        self.last_worker_rss_mb = 0.0

    def _shutdown_locked(self, *, count_restart: bool) -> int | None:
        proc = self._proc
        conn = self._conn
        pid = self._worker_pid
        if proc is None and conn is None:
            return None
        active = False
        if proc is not None:
            try:
                active = bool(proc.is_alive())
            except Exception:
                active = False
        if conn is not None:
            try:
                conn.send(None)
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.join(timeout=2.0)
            except Exception:
                pass
            try:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            except Exception:
                pass
            try:
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)
            except Exception:
                pass
        self._proc = None
        self._conn = None
        self._worker_pid = None
        self.tasks_since_restart = 0
        if count_restart and active:
            self.restarts += 1
        return pid if active else None

    def _ensure_worker_locked(self) -> None:
        proc = self._proc
        if proc is not None and self._conn is not None:
            try:
                if proc.is_alive():
                    return
            except Exception:
                pass
        if proc is not None or self._conn is not None:
            self._shutdown_locked(count_restart=False)
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        new_proc = self._ctx.Process(
            target=_worker_loop, args=(child_conn,), daemon=True
        )
        try:
            new_proc.start()
        except Exception as exc:
            try:
                parent_conn.close()
            except Exception:
                pass
            try:
                child_conn.close()
            except Exception:
                pass
            raise RuntimeError("unable to start heavy worker") from exc
        try:
            child_conn.close()
        except Exception:
            pass
        self._proc = new_proc
        self._conn = parent_conn
        self._worker_pid = new_proc.pid

    def run(
        self,
        fn: Callable[..., Any],
        *args: Any,
        megapixels: float = 0.0,
        **kwargs: Any,
    ) -> Any:
        with self._lock:
            self._ensure_worker_locked()
            conn = self._conn
            if conn is None:
                raise RuntimeError("heavy worker unavailable")
            try:
                conn.send((fn, args, kwargs))
                response = conn.recv()
            except (EOFError, BrokenPipeError, OSError) as exc:
                self._shutdown_locked(count_restart=False)
                raise RuntimeError("heavy worker terminated unexpectedly") from exc
            if not isinstance(response, tuple) or len(response) != 3:
                self._shutdown_locked(count_restart=False)
                raise RuntimeError("heavy worker returned an invalid response")
            ok, payload, rss_mb = response
            try:
                rss_value = max(0.0, float(rss_mb))
            except (TypeError, ValueError):
                rss_value = 0.0
            self.last_worker_rss_mb = rss_value
            if not ok:
                raise RuntimeError(str(payload))
            self.tasks_completed += 1
            self.tasks_since_restart += 1
            should_recycle = (
                self.tasks_since_restart >= int(self.config.max_tasks_per_worker)
                or self.last_worker_rss_mb
                >= float(self.config.worker_rss_limit_mb)
                or float(megapixels) >= float(self.config.giant_spread_mp)
            )
            if should_recycle:
                self._shutdown_locked(count_restart=True)
            return payload

    def recycle(self) -> int | None:
        with self._lock:
            return self._shutdown_locked(count_restart=True)

    def close(self) -> None:
        with self._lock:
            self._shutdown_locked(count_restart=False)
            self.tasks_since_restart = 0

    def __enter__(self) -> "HeavyWorkerPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "restarts": int(self.restarts),
                "tasks_completed": int(self.tasks_completed),
                "tasks_since_restart": int(self.tasks_since_restart),
                "last_worker_rss_mb": float(self.last_worker_rss_mb),
                "worker_pid": self._worker_pid,
            }
