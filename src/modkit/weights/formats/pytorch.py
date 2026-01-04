"""PyTorch weight file loader."""

import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from modkit.weights.formats.base import (
    TensorInfo,
    WeightInfo,
    WeightLoader,
    get_dtype_size,
)


class PyTorchLoader(WeightLoader):
    """Loader for PyTorch weight files (.pt, .pth, .bin)."""

    extensions = [".pt", ".pth", ".bin", ".ckpt"]

    def __init__(self):
        self._torch = None

    @property
    def torch(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def load_info(self, path: Path) -> WeightInfo:
        """Load metadata about the weight file."""
        file_size = os.path.getsize(path)

        # Load with weights_only for security if supported
        try:
            data = self.torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            # Older PyTorch versions don't support weights_only
            data = self.torch.load(path, map_location="cpu")
        except Exception:
            # Fall back to unsafe load for complex checkpoints
            data = self.torch.load(path, map_location="cpu", weights_only=False)

        # Determine the structure of the loaded data
        state_dict, metadata = self._extract_state_dict(data)

        tensors = {}
        for name, tensor in state_dict.items():
            if self.torch.is_tensor(tensor):
                dtype_str = str(tensor.dtype)
                numel = tensor.numel()
                dtype_size = get_dtype_size(dtype_str)
                tensors[name] = TensorInfo(
                    name=name,
                    shape=tuple(tensor.shape),
                    dtype=dtype_str,
                    numel=numel,
                    size_bytes=numel * dtype_size,
                )

        return WeightInfo(
            path=path,
            format="pytorch",
            file_size=file_size,
            tensors=tensors,
            metadata=metadata,
        )

    def _extract_state_dict(
        self, data: Any
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Extract state_dict and metadata from loaded data."""
        metadata = {}

        if isinstance(data, dict):
            # Check for common checkpoint structures
            if "state_dict" in data:
                # Lightning or custom checkpoint format
                state_dict = data["state_dict"]
                metadata = {k: v for k, v in data.items() if k != "state_dict"}
                # Try to serialize metadata values to strings for display
                metadata = self._clean_metadata(metadata)
            elif "model_state_dict" in data:
                state_dict = data["model_state_dict"]
                metadata = {k: v for k, v in data.items() if k != "model_state_dict"}
                metadata = self._clean_metadata(metadata)
            elif "model" in data and isinstance(data["model"], dict):
                state_dict = data["model"]
                metadata = {k: v for k, v in data.items() if k != "model"}
                metadata = self._clean_metadata(metadata)
            else:
                # Assume it's a raw state_dict
                # Check if all values are tensors
                all_tensors = all(
                    self.torch.is_tensor(v) or not isinstance(v, dict)
                    for v in data.values()
                )
                if all_tensors:
                    state_dict = {
                        k: v for k, v in data.items() if self.torch.is_tensor(v)
                    }
                    metadata = {
                        k: v for k, v in data.items() if not self.torch.is_tensor(v)
                    }
                    metadata = self._clean_metadata(metadata)
                else:
                    state_dict = data
        else:
            # Not a dict, might be a model directly
            if hasattr(data, "state_dict"):
                state_dict = data.state_dict()
            else:
                state_dict = {}

        return state_dict, metadata

    def _clean_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Clean metadata for display, converting complex objects to strings."""
        cleaned = {}
        for key, value in metadata.items():
            if self.torch.is_tensor(value):
                cleaned[key] = f"<Tensor: {value.shape}, {value.dtype}>"
            elif isinstance(value, dict):
                # Check if it's a state dict (all tensors)
                if value and all(self.torch.is_tensor(v) for v in value.values()):
                    cleaned[key] = f"<state_dict: {len(value)} tensors>"
                else:
                    cleaned[key] = self._clean_metadata(value)
            elif isinstance(value, (list, tuple)) and len(value) > 10:
                cleaned[key] = f"<{type(value).__name__}: {len(value)} items>"
            elif isinstance(value, (int, float, str, bool, type(None))):
                cleaned[key] = value
            else:
                cleaned[key] = f"<{type(value).__name__}>"
        return cleaned

    def load_tensors(
        self, path: Path, keys: Optional[List[str]] = None, device: str = "cpu"
    ) -> Dict[str, Any]:
        """Load tensor data from the weight file."""
        try:
            data = self.torch.load(path, map_location=device, weights_only=True)
        except (TypeError, Exception):
            data = self.torch.load(path, map_location=device, weights_only=False)

        state_dict, _ = self._extract_state_dict(data)

        if keys is not None:
            return {k: v for k, v in state_dict.items() if k in keys}
        return state_dict

    def iter_tensors(
        self, path: Path, device: str = "cpu"
    ) -> Iterator[Tuple[str, Any]]:
        """Iterate over tensors in the file."""
        # For PyTorch files, we need to load everything first
        # This is a limitation of the format
        tensors = self.load_tensors(path, device=device)
        yield from tensors.items()


def detect_pytorch_format(path: Path) -> Optional[str]:
    """Detect the specific format of a PyTorch file.

    Returns:
        - "state_dict": Pure state dict
        - "checkpoint": Checkpoint with state_dict and metadata
        - "lightning": PyTorch Lightning checkpoint
        - "model": Pickled model object
        - None: Unable to detect
    """
    try:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=False)

        if not isinstance(data, dict):
            if hasattr(data, "state_dict"):
                return "model"
            return None

        if "state_dict" in data:
            # Check for Lightning-specific keys
            if any(
                k in data
                for k in ["pytorch-lightning_version", "callbacks", "lr_schedulers"]
            ):
                return "lightning"
            return "checkpoint"

        if "model_state_dict" in data:
            return "checkpoint"

        # Check if all values are tensors
        if all(torch.is_tensor(v) for v in data.values()):
            return "state_dict"

        return "checkpoint"
    except Exception:
        return None
