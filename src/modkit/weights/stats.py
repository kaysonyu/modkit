"""Statistics utilities for tensor analysis."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TensorStats:
    """Statistical information about a tensor."""

    name: str
    shape: Tuple[int, ...]
    dtype: str
    numel: int
    size_bytes: int

    # Value statistics
    min_val: float
    max_val: float
    mean_val: float
    std_val: float
    median_val: Optional[float] = None

    # Special value counts
    nan_count: int = 0
    inf_count: int = 0
    zero_count: int = 0
    negative_count: int = 0

    @property
    def nan_ratio(self) -> float:
        return self.nan_count / self.numel if self.numel > 0 else 0

    @property
    def inf_ratio(self) -> float:
        return self.inf_count / self.numel if self.numel > 0 else 0

    @property
    def zero_ratio(self) -> float:
        return self.zero_count / self.numel if self.numel > 0 else 0

    @property
    def sparsity(self) -> float:
        """Ratio of zero values (sparsity)."""
        return self.zero_ratio

    @property
    def has_issues(self) -> bool:
        """Check if tensor has NaN or Inf values."""
        return self.nan_count > 0 or self.inf_count > 0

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


def compute_tensor_stats(
    name: str,
    tensor: Any,
    compute_median: bool = False,
) -> TensorStats:
    """Compute statistics for a tensor.

    Args:
        name: Name of the tensor
        tensor: PyTorch tensor or numpy array
        compute_median: Whether to compute median (can be slow for large tensors)

    Returns:
        TensorStats object with computed statistics
    """
    # Convert to numpy for consistent handling
    if hasattr(tensor, "detach"):
        # PyTorch tensor
        arr = tensor.detach().cpu().float().numpy()
        dtype_str = str(tensor.dtype)
        shape = tuple(tensor.shape)
        numel = tensor.numel()

        # Get size from original dtype
        from modkit.weights.formats.base import get_dtype_size

        dtype_size = get_dtype_size(dtype_str)
        size_bytes = numel * dtype_size
    else:
        # Assume numpy array
        arr = np.asarray(tensor, dtype=np.float32)
        dtype_str = str(tensor.dtype)
        shape = tensor.shape
        numel = tensor.size
        size_bytes = tensor.nbytes

    # Flatten for easier computation
    flat = arr.flatten()

    # Count special values
    nan_mask = np.isnan(flat)
    inf_mask = np.isinf(flat)
    nan_count = int(np.sum(nan_mask))
    inf_count = int(np.sum(inf_mask))

    # Mask out NaN and Inf for statistics
    valid_mask = ~(nan_mask | inf_mask)
    valid_values = flat[valid_mask]

    if len(valid_values) > 0:
        min_val = float(np.min(valid_values))
        max_val = float(np.max(valid_values))
        mean_val = float(np.mean(valid_values))
        std_val = float(np.std(valid_values))
        zero_count = int(np.sum(valid_values == 0))
        negative_count = int(np.sum(valid_values < 0))

        if compute_median:
            median_val = float(np.median(valid_values))
        else:
            median_val = None
    else:
        min_val = float("nan")
        max_val = float("nan")
        mean_val = float("nan")
        std_val = float("nan")
        zero_count = 0
        negative_count = 0
        median_val = None

    return TensorStats(
        name=name,
        shape=shape,
        dtype=dtype_str,
        numel=numel,
        size_bytes=size_bytes,
        min_val=min_val,
        max_val=max_val,
        mean_val=mean_val,
        std_val=std_val,
        median_val=median_val,
        nan_count=nan_count,
        inf_count=inf_count,
        zero_count=zero_count,
        negative_count=negative_count,
    )


def compute_layer_stats(
    tensors: Dict[str, Any],
    compute_median: bool = False,
    progress_callback: Optional[callable] = None,
) -> List[TensorStats]:
    """Compute statistics for all tensors.

    Args:
        tensors: Dictionary of tensor name to tensor
        compute_median: Whether to compute median
        progress_callback: Optional callback(current, total) for progress

    Returns:
        List of TensorStats objects
    """
    stats = []
    total = len(tensors)

    for i, (name, tensor) in enumerate(tensors.items()):
        stats.append(compute_tensor_stats(name, tensor, compute_median))
        if progress_callback:
            progress_callback(i + 1, total)

    return stats


def find_anomalies(stats_list: List[TensorStats]) -> Dict[str, List[TensorStats]]:
    """Find tensors with potential issues.

    Returns:
        Dictionary with categories of anomalies:
        - "nan": Tensors with NaN values
        - "inf": Tensors with Inf values
        - "all_zero": Tensors that are all zeros
        - "high_sparsity": Tensors with >90% zeros
        - "extreme_values": Tensors with extreme min/max
    """
    anomalies = {
        "nan": [],
        "inf": [],
        "all_zero": [],
        "high_sparsity": [],
        "extreme_values": [],
    }

    for stats in stats_list:
        if stats.nan_count > 0:
            anomalies["nan"].append(stats)
        if stats.inf_count > 0:
            anomalies["inf"].append(stats)
        if stats.zero_count == stats.numel and stats.numel > 0:
            anomalies["all_zero"].append(stats)
        elif stats.sparsity > 0.9:
            anomalies["high_sparsity"].append(stats)

        # Check for extreme values (> 1e6 or < -1e6)
        if not np.isnan(stats.max_val) and (
            abs(stats.max_val) > 1e6 or abs(stats.min_val) > 1e6
        ):
            anomalies["extreme_values"].append(stats)

    return anomalies


def compare_tensors(
    stats1: List[TensorStats],
    stats2: List[TensorStats],
) -> Dict[str, Any]:
    """Compare two sets of tensor statistics.

    Returns:
        Dictionary with comparison results:
        - "only_in_first": Keys only in first set
        - "only_in_second": Keys only in second set
        - "shape_mismatch": Keys with different shapes
        - "dtype_mismatch": Keys with different dtypes
        - "value_diff": Keys with different statistics
    """
    dict1 = {s.name: s for s in stats1}
    dict2 = {s.name: s for s in stats2}

    keys1 = set(dict1.keys())
    keys2 = set(dict2.keys())

    result = {
        "only_in_first": list(keys1 - keys2),
        "only_in_second": list(keys2 - keys1),
        "shape_mismatch": [],
        "dtype_mismatch": [],
        "value_diff": [],
    }

    # Compare common keys
    for key in keys1 & keys2:
        s1, s2 = dict1[key], dict2[key]

        if s1.shape != s2.shape:
            result["shape_mismatch"].append({
                "key": key,
                "shape1": s1.shape,
                "shape2": s2.shape,
            })
        elif s1.dtype != s2.dtype:
            result["dtype_mismatch"].append({
                "key": key,
                "dtype1": s1.dtype,
                "dtype2": s2.dtype,
            })
        else:
            # Compare values
            mean_diff = abs(s1.mean_val - s2.mean_val)
            std_diff = abs(s1.std_val - s2.std_val)

            if mean_diff > 1e-6 or std_diff > 1e-6:
                result["value_diff"].append({
                    "key": key,
                    "mean_diff": mean_diff,
                    "std_diff": std_diff,
                    "stats1": s1,
                    "stats2": s2,
                })

    return result
