"""Base classes for weight file loaders."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass
class TensorInfo:
    """Information about a single tensor in a weight file."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    numel: int
    size_bytes: int

    @property
    def shape_str(self) -> str:
        return str(list(self.shape))

    @property
    def size_human(self) -> str:
        """Human-readable size."""
        size = self.size_bytes
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} PB"


@dataclass
class WeightInfo:
    """Metadata about a weight file."""

    path: Path
    format: str
    file_size: int
    tensors: Dict[str, TensorInfo] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def file_size_human(self) -> str:
        """Human-readable file size."""
        size = self.file_size
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size < 1024:
                return f"{size:.2f} {unit}"
            size /= 1024
        return f"{size:.2f} PB"

    @property
    def total_params(self) -> int:
        """Total number of parameters."""
        return sum(t.numel for t in self.tensors.values())

    @property
    def total_params_human(self) -> str:
        """Human-readable parameter count."""
        params = self.total_params
        if params >= 1e12:
            return f"{params / 1e12:.2f}T"
        elif params >= 1e9:
            return f"{params / 1e9:.2f}B"
        elif params >= 1e6:
            return f"{params / 1e6:.2f}M"
        elif params >= 1e3:
            return f"{params / 1e3:.2f}K"
        return str(params)

    @property
    def num_tensors(self) -> int:
        return len(self.tensors)


class WeightLoader(ABC):
    """Abstract base class for weight file loaders."""

    # File extensions this loader supports
    extensions: List[str] = []

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Check if this loader supports the given file."""
        return path.suffix.lower() in cls.extensions

    @abstractmethod
    def load_info(self, path: Path) -> WeightInfo:
        """Load metadata about the weight file without loading tensor data."""
        pass

    @abstractmethod
    def load_tensors(
        self, path: Path, keys: Optional[List[str]] = None, device: str = "cpu"
    ) -> Dict[str, Any]:
        """Load tensor data from the weight file.

        Args:
            path: Path to the weight file
            keys: Optional list of keys to load. If None, load all.
            device: Device to load tensors to

        Returns:
            Dictionary mapping tensor names to tensor data
        """
        pass

    @abstractmethod
    def iter_tensors(
        self, path: Path, device: str = "cpu"
    ) -> Iterator[Tuple[str, Any]]:
        """Iterate over tensors in the file one at a time.

        This is memory-efficient for large files.

        Args:
            path: Path to the weight file
            device: Device to load tensors to

        Yields:
            Tuples of (name, tensor)
        """
        pass


def get_dtype_size(dtype: str) -> int:
    """Get the size in bytes of a dtype."""
    dtype_sizes = {
        "float64": 8,
        "float32": 4,
        "float16": 2,
        "bfloat16": 2,
        "int64": 8,
        "int32": 4,
        "int16": 2,
        "int8": 1,
        "uint8": 1,
        "bool": 1,
        # PyTorch dtype names
        "torch.float64": 8,
        "torch.float32": 4,
        "torch.float16": 2,
        "torch.bfloat16": 2,
        "torch.int64": 8,
        "torch.int32": 4,
        "torch.int16": 2,
        "torch.int8": 1,
        "torch.uint8": 1,
        "torch.bool": 1,
        # NumPy dtype names
        "float64": 8,
        "float32": 4,
        "float16": 2,
        "<f8": 8,
        "<f4": 4,
        "<f2": 2,
        # Safetensors dtype names
        "F64": 8,
        "F32": 4,
        "F16": 2,
        "BF16": 2,
        "I64": 8,
        "I32": 4,
        "I16": 2,
        "I8": 1,
        "U8": 1,
        "BOOL": 1,
    }
    # Normalize dtype string
    dtype_str = str(dtype).lower().replace("torch.", "")
    for key, size in dtype_sizes.items():
        if key.lower() == dtype_str:
            return size
    # Default to 4 bytes (float32)
    return 4


def dtype_to_numpy(dtype: str) -> np.dtype:
    """Convert dtype string to numpy dtype."""
    dtype_map = {
        "float64": np.float64,
        "float32": np.float32,
        "float16": np.float16,
        "int64": np.int64,
        "int32": np.int32,
        "int16": np.int16,
        "int8": np.int8,
        "uint8": np.uint8,
        "bool": np.bool_,
        "torch.float64": np.float64,
        "torch.float32": np.float32,
        "torch.float16": np.float16,
        "torch.int64": np.int64,
        "torch.int32": np.int32,
        "torch.int16": np.int16,
        "torch.int8": np.int8,
        "torch.uint8": np.uint8,
        "torch.bool": np.bool_,
        "F64": np.float64,
        "F32": np.float32,
        "F16": np.float16,
        "I64": np.int64,
        "I32": np.int32,
        "I16": np.int16,
        "I8": np.int8,
        "U8": np.uint8,
        "BOOL": np.bool_,
    }
    dtype_str = str(dtype)
    if dtype_str in dtype_map:
        return dtype_map[dtype_str]
    dtype_lower = dtype_str.lower().replace("torch.", "")
    for key, np_dtype in dtype_map.items():
        if key.lower() == dtype_lower:
            return np_dtype
    return np.float32
