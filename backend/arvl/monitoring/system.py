"""Hardware readings.

DGX Spark has *unified* memory: CPU and GPU share the same physical 128 GB. NVML therefore reports
no GPU memory total ("Not Supported"). PyTorch's allocation is shown as a part of system memory,
never as a second pool.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path

import psutil

try:
    import pynvml

    pynvml.nvmlInit()
    _GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    pynvml = _GPU = None


def _nv(fn, *args):
    try:
        return fn(_GPU, *args)
    except Exception:
        return None  # shown as "not available", never guessed


def snapshot(data_dir: Path) -> dict:
    vm = psutil.virtual_memory()
    out = {
        "cpu_percent": psutil.cpu_percent(None), "cpu_count": psutil.cpu_count(),
        "memory_total": vm.total, "memory_used": vm.total - vm.available,
        "process_memory": psutil.Process().memory_info().rss,
        "disk_free": shutil.disk_usage(data_dir).free, "gpu": None,
    }
    if _GPU is not None:
        util = _nv(pynvml.nvmlDeviceGetUtilizationRates)
        power = _nv(pynvml.nvmlDeviceGetPowerUsage)
        out["gpu"] = {
            "name": _nv(pynvml.nvmlDeviceGetName), "util_percent": util.gpu if util else None,
            "temperature_c": _nv(pynvml.nvmlDeviceGetTemperature, pynvml.NVML_TEMPERATURE_GPU),
            "power_w": round(power / 1000, 1) if power else None,
            "unified_memory": _nv(pynvml.nvmlDeviceGetMemoryInfo) is None,
        }
    try:
        import torch

        if torch.cuda.is_available():
            out["torch_allocated"] = torch.cuda.memory_allocated()
            out["torch_reserved"] = torch.cuda.memory_reserved()
    except ImportError:
        pass
    return out


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def environment() -> dict:
    """Goes into the manifest of every experiment."""
    import os

    versions = {}
    for name in ("torch", "torchvision", "transformers", "diffusers", "numpy", "cv2", "skimage", "faiss", "fastapi"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = None
    commit = os.environ.get("GIT_COMMIT", "unknown")
    if commit == "unknown":
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3).stdout.strip() or commit
        except Exception:
            pass
    info = {"git_commit": commit, "python": platform.python_version(), "os": platform.platform(),
            "machine": platform.machine(), "packages": versions}
    if _GPU is not None:
        info["gpu"] = _nv(pynvml.nvmlDeviceGetName)
        try:
            info["driver"] = pynvml.nvmlSystemGetDriverVersion()
        except Exception:
            pass
    return info
