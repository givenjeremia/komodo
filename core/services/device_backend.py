"""Optional PyTorch device selection for the GPU training worker."""

import os


def torch_device(preferred="auto"):
    """Return an available PyTorch device name, or None if PyTorch is absent."""
    try:
        import torch
    except ImportError:
        return None

    if preferred not in (None, "auto"):
        try:
            return preferred if torch.device(preferred).type == "cpu" or _available(torch, preferred) else None
        except (RuntimeError, ValueError):
            return None

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _available(torch, name):
    device_type = torch.device(name).type
    if device_type == "cuda":
        return torch.cuda.is_available()
    if device_type == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return device_type == "cpu"


def worker_device():
    """Detect the active accelerator for the opt-in GPU worker."""
    if os.environ.get("KMA_USE_GPU") != "1":
        return "cpu"
    try:
        from cupy.cuda.runtime import getDeviceCount
        if getDeviceCount() > 0:
            return "cuda"
    except (ImportError, OSError, RuntimeError):
        pass
    return torch_device() or "cpu"
