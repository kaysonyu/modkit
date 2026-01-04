# ModKit

A collection of utilities for model training, inference, and analysis.

## Installation

```bash
uv sync
```

## Weight File Analyzer

Analyze and inspect weight files from PyTorch, SafeTensors, and other formats.

### Usage

```bash
# Basic info about a weight file
mkit-weights info model.pt

# Show tensor structure as tree
mkit-weights info model.safetensors --tree

# Show statistics and check for anomalies
mkit-weights info model.pt --stats --check

# Export analysis to JSON
mkit-weights info model.pt --json -o analysis.json

# Search for specific tensors
mkit-weights search model.pt "attention"

# Compare two weight files
mkit-weights compare model_v1.pt model_v2.pt

# Get info about a specific tensor
mkit-weights tensor model.pt "layer.0.weight" --stats
```

### Supported Formats

- PyTorch: `.pt`, `.pth`, `.bin`, `.ckpt`
- SafeTensors: `.safetensors`
- Sharded SafeTensors (HuggingFace models)

### Features

- File summary (size, parameter count, tensor count)
- Tensor list with shapes, dtypes, and sizes
- Tree view of model structure
- Layer-wise parameter summary
- Dtype distribution analysis
- Statistical analysis (min, max, mean, std, sparsity)
- Anomaly detection (NaN, Inf, all-zeros, extreme values)
- Weight file comparison
- JSON export

## Python API

```python
from modkit.weights import WeightAnalyzer

# Load and analyze
analyzer = WeightAnalyzer("model.pt")

# Get file info
print(f"Parameters: {analyzer.info.total_params_human}")
print(f"Tensors: {analyzer.info.num_tensors}")

# List tensor names
for name in analyzer.get_tensor_names():
    print(name)

# Get specific tensor info
info = analyzer.get_tensor_info("layer.0.weight")
print(f"Shape: {info.shape}, Dtype: {info.dtype}")

# Compute statistics
stats = analyzer.compute_stats()
for s in stats:
    print(f"{s.name}: mean={s.mean_val:.4f}, std={s.std_val:.4f}")

# Check for anomalies
anomalies = analyzer.find_anomalies()
if anomalies["nan"]:
    print("Found NaN values!")

# Compare two files
diff = analyzer.compare_with(WeightAnalyzer("model_v2.pt"))
print(f"Keys only in v1: {diff['only_in_first']}")

# Export to JSON
analyzer.save_json("analysis.json")
```
