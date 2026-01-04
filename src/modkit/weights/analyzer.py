"""Core weight file analyzer."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Type, Union

from modkit.weights.formats.base import TensorInfo, WeightInfo, WeightLoader
from modkit.weights.formats.pytorch import PyTorchLoader
from modkit.weights.formats.safetensors import (
    SafeTensorsLoader,
    is_safetensors_sharded,
    load_sharded_info,
)
from modkit.weights.stats import (
    TensorStats,
    compare_tensors,
    compute_layer_stats,
    compute_tensor_stats,
    find_anomalies,
)


# Registry of available loaders
LOADERS: List[Type[WeightLoader]] = [
    SafeTensorsLoader,
    PyTorchLoader,
]


def get_loader(path: Path) -> Optional[WeightLoader]:
    """Get the appropriate loader for a file."""
    for loader_cls in LOADERS:
        if loader_cls.supports(path):
            return loader_cls()
    return None


def detect_format(path: Path) -> Optional[str]:
    """Detect the format of a weight file.

    Returns:
        Format string or None if not recognized
    """
    path = Path(path)

    if path.is_dir():
        if is_safetensors_sharded(path):
            return "safetensors_sharded"
        # Check for HuggingFace model directory
        if (path / "config.json").exists():
            if list(path.glob("*.safetensors")):
                return "huggingface_safetensors"
            if list(path.glob("*.bin")) or list(path.glob("pytorch_model*.bin")):
                return "huggingface_pytorch"
        return None

    suffix = path.suffix.lower()
    format_map = {
        ".safetensors": "safetensors",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".bin": "pytorch",
        ".ckpt": "pytorch_checkpoint",
    }

    return format_map.get(suffix)


class WeightAnalyzer:
    """Main class for analyzing weight files."""

    def __init__(self, path: Union[str, Path]):
        """Initialize analyzer with a weight file or directory.

        Args:
            path: Path to weight file or directory containing weight files
        """
        self.path = Path(path)
        self._info: Optional[WeightInfo] = None
        self._loader: Optional[WeightLoader] = None
        self._stats: Optional[List[TensorStats]] = None

    @property
    def info(self) -> WeightInfo:
        """Get weight file information (lazy loaded)."""
        if self._info is None:
            self._info = self._load_info()
        return self._info

    @property
    def loader(self) -> WeightLoader:
        """Get the loader for this file."""
        if self._loader is None:
            self._loader = get_loader(self.path)
            if self._loader is None:
                raise ValueError(f"No loader found for {self.path}")
        return self._loader

    def _load_info(self) -> WeightInfo:
        """Load weight file information."""
        if self.path.is_dir():
            if is_safetensors_sharded(self.path):
                return load_sharded_info(self.path)
            raise ValueError(f"Directory {self.path} is not a recognized weight format")

        return self.loader.load_info(self.path)

    def get_tensor_names(self) -> List[str]:
        """Get list of all tensor names."""
        return list(self.info.tensors.keys())

    def get_tensor_info(self, name: str) -> Optional[TensorInfo]:
        """Get info for a specific tensor."""
        return self.info.tensors.get(name)

    def search_tensors(self, pattern: str) -> List[str]:
        """Search for tensors matching a regex pattern."""
        import re

        regex = re.compile(pattern, re.IGNORECASE)
        return [name for name in self.info.tensors if regex.search(name)]

    def load_tensor(self, name: str, device: str = "cpu") -> Any:
        """Load a single tensor by name."""
        tensors = self.loader.load_tensors(self.path, keys=[name], device=device)
        return tensors.get(name)

    def load_tensors(
        self, names: Optional[List[str]] = None, device: str = "cpu"
    ) -> Dict[str, Any]:
        """Load multiple tensors."""
        return self.loader.load_tensors(self.path, keys=names, device=device)

    def iter_tensors(self, device: str = "cpu") -> Iterator[Tuple[str, Any]]:
        """Iterate over tensors one at a time (memory efficient)."""
        yield from self.loader.iter_tensors(self.path, device=device)

    def compute_stats(
        self,
        compute_median: bool = False,
        progress_callback: Optional[callable] = None,
    ) -> List[TensorStats]:
        """Compute statistics for all tensors.

        Args:
            compute_median: Whether to compute median (slower)
            progress_callback: Optional callback(current, total)

        Returns:
            List of TensorStats objects
        """
        if self._stats is not None:
            return self._stats

        # Load tensors
        tensors = self.load_tensors()
        self._stats = compute_layer_stats(tensors, compute_median, progress_callback)
        return self._stats

    def compute_tensor_stats(
        self, name: str, compute_median: bool = False
    ) -> TensorStats:
        """Compute statistics for a single tensor."""
        tensor = self.load_tensor(name)
        return compute_tensor_stats(name, tensor, compute_median)

    def find_anomalies(self) -> Dict[str, List[TensorStats]]:
        """Find tensors with potential issues."""
        stats = self.compute_stats()
        return find_anomalies(stats)

    def compare_with(self, other: "WeightAnalyzer") -> Dict[str, Any]:
        """Compare this weight file with another."""
        stats1 = self.compute_stats()
        stats2 = other.compute_stats()
        return compare_tensors(stats1, stats2)

    def to_dict(self) -> Dict[str, Any]:
        """Convert analysis results to dictionary (for JSON export)."""
        info = self.info
        return {
            "path": str(info.path),
            "format": info.format,
            "file_size": info.file_size,
            "file_size_human": info.file_size_human,
            "num_tensors": info.num_tensors,
            "total_params": info.total_params,
            "total_params_human": info.total_params_human,
            "metadata": info.metadata,
            "tensors": {
                name: {
                    "shape": list(t.shape),
                    "dtype": t.dtype,
                    "numel": t.numel,
                    "size_bytes": t.size_bytes,
                }
                for name, t in info.tensors.items()
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Export analysis results as JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def save_json(self, output_path: Union[str, Path]) -> None:
        """Save analysis results to a JSON file."""
        with open(output_path, "w") as f:
            f.write(self.to_json())

    def get_layer_groups(self, delimiter: str = ".") -> Dict[str, List[TensorInfo]]:
        """Group tensors by their top-level layer name."""
        from collections import defaultdict

        groups: Dict[str, List[TensorInfo]] = defaultdict(list)

        for name, tensor_info in self.info.tensors.items():
            parts = name.split(delimiter)
            layer = parts[0] if len(parts) > 1 else "(root)"
            groups[layer].append(tensor_info)

        return dict(groups)

    def get_dtype_distribution(self) -> Dict[str, int]:
        """Get count of tensors by dtype."""
        from collections import Counter

        return dict(Counter(t.dtype for t in self.info.tensors.values()))

    def get_shape_distribution(self) -> Dict[int, int]:
        """Get count of tensors by number of dimensions."""
        from collections import Counter

        return dict(Counter(len(t.shape) for t in self.info.tensors.values()))


def analyze_file(path: Union[str, Path]) -> WeightAnalyzer:
    """Convenience function to create an analyzer for a file."""
    return WeightAnalyzer(path)


def compare_files(
    path1: Union[str, Path], path2: Union[str, Path]
) -> Dict[str, Any]:
    """Compare two weight files."""
    analyzer1 = WeightAnalyzer(path1)
    analyzer2 = WeightAnalyzer(path2)
    return analyzer1.compare_with(analyzer2)
