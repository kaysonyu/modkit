"""SafeTensors weight file loader."""

import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from modkit.weights.formats.base import (
    TensorInfo,
    WeightInfo,
    WeightLoader,
    get_dtype_size,
)


class SafeTensorsLoader(WeightLoader):
    """Loader for SafeTensors weight files (.safetensors)."""

    extensions = [".safetensors"]

    def __init__(self):
        self._safetensors = None

    @property
    def safetensors(self):
        if self._safetensors is None:
            import safetensors.torch

            self._safetensors = safetensors.torch
        return self._safetensors

    def load_info(self, path: Path) -> WeightInfo:
        """Load metadata about the weight file without loading tensor data."""
        file_size = os.path.getsize(path)

        # Read header to get tensor metadata without loading data
        header, file_metadata = self._read_header(path)

        tensors = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype = info["dtype"]
            shape = tuple(info["shape"])
            numel = 1
            for dim in shape:
                numel *= dim
            dtype_size = get_dtype_size(dtype)

            tensors[name] = TensorInfo(
                name=name,
                shape=shape,
                dtype=dtype,
                numel=numel,
                size_bytes=numel * dtype_size,
            )

        return WeightInfo(
            path=path,
            format="safetensors",
            file_size=file_size,
            tensors=tensors,
            metadata=file_metadata,
        )

    def _read_header(self, path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Read only the header from a safetensors file.

        This is much faster than loading the entire file.
        """
        with open(path, "rb") as f:
            # First 8 bytes are the header size (little-endian uint64)
            header_size_bytes = f.read(8)
            header_size = struct.unpack("<Q", header_size_bytes)[0]

            # Read the header JSON
            header_bytes = f.read(header_size)
            header = json.loads(header_bytes.decode("utf-8"))

        # Extract file-level metadata
        file_metadata = header.pop("__metadata__", {})

        return header, file_metadata

    def load_tensors(
        self, path: Path, keys: Optional[List[str]] = None, device: str = "cpu"
    ) -> Dict[str, Any]:
        """Load tensor data from the weight file."""
        if keys is not None:
            # Load only specific keys
            tensors = {}
            with self.safetensors.safe_open(path, framework="pt", device=device) as f:
                for key in keys:
                    if key in f.keys():
                        tensors[key] = f.get_tensor(key)
            return tensors
        else:
            # Load all tensors
            return self.safetensors.load_file(path, device=device)

    def iter_tensors(
        self, path: Path, device: str = "cpu"
    ) -> Iterator[Tuple[str, Any]]:
        """Iterate over tensors in the file one at a time.

        Memory-efficient for large files.
        """
        with self.safetensors.safe_open(path, framework="pt", device=device) as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def is_safetensors_sharded(directory: Path) -> bool:
    """Check if a directory contains sharded safetensors files."""
    if not directory.is_dir():
        return False

    safetensor_files = list(directory.glob("*.safetensors"))
    if len(safetensor_files) <= 1:
        return False

    # Check for index file
    index_file = directory / "model.safetensors.index.json"
    return index_file.exists()


def load_sharded_info(directory: Path) -> WeightInfo:
    """Load info from sharded safetensors files."""
    index_file = directory / "model.safetensors.index.json"

    with open(index_file) as f:
        index = json.load(f)

    weight_map = index.get("weight_map", {})
    metadata = index.get("metadata", {})

    # Get unique shard files
    shard_files = set(weight_map.values())

    # Calculate total file size
    total_size = sum(
        os.path.getsize(directory / shard) for shard in shard_files if (directory / shard).exists()
    )

    # Load tensor info from each shard
    loader = SafeTensorsLoader()
    tensors = {}

    for shard in shard_files:
        shard_path = directory / shard
        if shard_path.exists():
            shard_info = loader.load_info(shard_path)
            tensors.update(shard_info.tensors)

    return WeightInfo(
        path=directory,
        format="safetensors_sharded",
        file_size=total_size,
        tensors=tensors,
        metadata={
            "num_shards": len(shard_files),
            "shards": list(shard_files),
            **metadata,
        },
    )
