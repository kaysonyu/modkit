"""Display utilities for weight analysis output."""

from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from modkit.weights.formats.base import TensorInfo, WeightInfo
from modkit.weights.stats import TensorStats


def create_console() -> Console:
    """Create a Rich console."""
    return Console()


def format_number(n: float, precision: int = 4) -> str:
    """Format a number for display."""
    if abs(n) == 0:
        return "0"
    elif abs(n) < 1e-4 or abs(n) >= 1e6:
        return f"{n:.{precision}e}"
    else:
        return f"{n:.{precision}f}"


def print_file_summary(console: Console, info: WeightInfo) -> None:
    """Print a summary of the weight file."""
    table = Table(title="Weight File Summary", show_header=False, box=None)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("File", str(info.path))
    table.add_row("Format", info.format)
    table.add_row("File Size", info.file_size_human)
    table.add_row("Num Tensors", str(info.num_tensors))
    table.add_row("Total Parameters", info.total_params_human)

    console.print(table)
    console.print()


def print_metadata(console: Console, metadata: Dict[str, Any]) -> None:
    """Print file metadata."""
    if not metadata:
        return

    console.print("[bold cyan]Metadata:[/bold cyan]")
    for key, value in metadata.items():
        if isinstance(value, dict):
            console.print(f"  {key}:")
            for k, v in value.items():
                console.print(f"    {k}: {v}")
        else:
            console.print(f"  {key}: {value}")
    console.print()


def print_tensor_list(
    console: Console,
    tensors: Dict[str, TensorInfo],
    sort_by: str = "name",
    limit: Optional[int] = None,
    filter_pattern: Optional[str] = None,
) -> None:
    """Print a list of tensors.

    Args:
        console: Rich console
        tensors: Dictionary of tensor info
        sort_by: Sort by "name", "size", or "params"
        limit: Limit number of tensors to show
        filter_pattern: Filter tensors by name pattern
    """
    tensor_list = list(tensors.values())

    # Filter
    if filter_pattern:
        import re

        pattern = re.compile(filter_pattern, re.IGNORECASE)
        tensor_list = [t for t in tensor_list if pattern.search(t.name)]

    # Sort
    if sort_by == "size":
        tensor_list.sort(key=lambda t: t.size_bytes, reverse=True)
    elif sort_by == "params":
        tensor_list.sort(key=lambda t: t.numel, reverse=True)
    else:
        tensor_list.sort(key=lambda t: t.name)

    # Limit
    total_count = len(tensor_list)
    if limit and limit < len(tensor_list):
        tensor_list = tensor_list[:limit]

    # Create table
    table = Table(title=f"Tensors ({total_count} total)")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Shape", style="yellow")
    table.add_column("Dtype", style="magenta")
    table.add_column("Params", style="green", justify="right")
    table.add_column("Size", style="blue", justify="right")

    for t in tensor_list:
        table.add_row(
            t.name,
            t.shape_str,
            t.dtype.replace("torch.", ""),
            f"{t.numel:,}",
            t.size_human,
        )

    if limit and total_count > limit:
        table.add_row("...", f"({total_count - limit} more)", "", "", "")

    console.print(table)


def print_tensor_tree(
    console: Console,
    tensors: Dict[str, TensorInfo],
    delimiter: str = ".",
) -> None:
    """Print tensors in a tree structure based on their names."""
    # Build tree structure
    tree_dict: Dict[str, Any] = {}

    for name, info in tensors.items():
        parts = name.split(delimiter)
        current = tree_dict
        for i, part in enumerate(parts[:-1]):
            if part not in current:
                current[part] = {}
            current = current[part]
        # Store tensor info at leaf
        current[parts[-1]] = info

    # Create Rich tree
    tree = Tree("[bold cyan]Model Structure[/bold cyan]")

    def add_to_tree(node: Tree, data: Dict[str, Any], prefix: str = "") -> Tuple[int, int]:
        """Recursively add nodes to tree. Returns (param_count, tensor_count)."""
        total_params = 0
        total_tensors = 0

        for key, value in sorted(data.items()):
            if isinstance(value, TensorInfo):
                # Leaf node (tensor)
                node.add(
                    f"[green]{key}[/green] "
                    f"[yellow]{value.shape_str}[/yellow] "
                    f"[dim]{value.dtype.replace('torch.', '')}[/dim]"
                )
                total_params += value.numel
                total_tensors += 1
            else:
                # Branch node
                child_params, child_tensors = count_subtree(value)
                branch = node.add(
                    f"[cyan]{key}[/cyan] "
                    f"[dim]({child_tensors} tensors, {format_params(child_params)})[/dim]"
                )
                add_to_tree(branch, value, f"{prefix}{key}.")
                total_params += child_params
                total_tensors += child_tensors

        return total_params, total_tensors

    def count_subtree(data: Dict[str, Any]) -> Tuple[int, int]:
        """Count params and tensors in subtree."""
        params = 0
        tensors = 0
        for value in data.values():
            if isinstance(value, TensorInfo):
                params += value.numel
                tensors += 1
            else:
                p, t = count_subtree(value)
                params += p
                tensors += t
        return params, tensors

    add_to_tree(tree, tree_dict)
    console.print(tree)


def format_params(params: int) -> str:
    """Format parameter count."""
    if params >= 1e9:
        return f"{params / 1e9:.2f}B"
    elif params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    return str(params)


def print_stats_table(
    console: Console,
    stats_list: List[TensorStats],
    sort_by: str = "name",
    limit: Optional[int] = None,
    show_issues_only: bool = False,
) -> None:
    """Print tensor statistics as a table."""
    # Filter if needed
    if show_issues_only:
        stats_list = [s for s in stats_list if s.has_issues]

    # Sort
    if sort_by == "size":
        stats_list.sort(key=lambda s: s.size_bytes, reverse=True)
    elif sort_by == "mean":
        stats_list.sort(key=lambda s: abs(s.mean_val) if not np.isnan(s.mean_val) else 0, reverse=True)
    elif sort_by == "std":
        stats_list.sort(key=lambda s: s.std_val if not np.isnan(s.std_val) else 0, reverse=True)
    elif sort_by == "sparsity":
        stats_list.sort(key=lambda s: s.sparsity, reverse=True)
    else:
        stats_list.sort(key=lambda s: s.name)

    # Limit
    total_count = len(stats_list)
    if limit and limit < len(stats_list):
        stats_list = stats_list[:limit]

    # Create table
    table = Table(title=f"Tensor Statistics ({total_count} total)")
    table.add_column("Name", style="cyan", no_wrap=True, max_width=50)
    table.add_column("Shape", style="yellow")
    table.add_column("Min", justify="right")
    table.add_column("Max", justify="right")
    table.add_column("Mean", justify="right")
    table.add_column("Std", justify="right")
    table.add_column("Zeros%", justify="right")
    table.add_column("Issues", justify="center")

    import numpy as np

    for s in stats_list:
        # Format issues
        issues = []
        if s.nan_count > 0:
            issues.append(f"[red]NaN:{s.nan_count}[/red]")
        if s.inf_count > 0:
            issues.append(f"[red]Inf:{s.inf_count}[/red]")

        issues_str = " ".join(issues) if issues else "[green]OK[/green]"

        table.add_row(
            s.name if len(s.name) <= 50 else "..." + s.name[-47:],
            s.shape_str,
            format_number(s.min_val) if not np.isnan(s.min_val) else "N/A",
            format_number(s.max_val) if not np.isnan(s.max_val) else "N/A",
            format_number(s.mean_val) if not np.isnan(s.mean_val) else "N/A",
            format_number(s.std_val) if not np.isnan(s.std_val) else "N/A",
            f"{s.sparsity * 100:.1f}%",
            issues_str,
        )

    if limit and total_count > limit:
        table.add_row("...", f"({total_count - limit} more)", "", "", "", "", "", "")

    console.print(table)


def print_dtype_summary(console: Console, tensors: Dict[str, TensorInfo]) -> None:
    """Print summary of dtypes used."""
    from collections import Counter

    dtype_counts: Counter = Counter()
    dtype_params: Dict[str, int] = {}
    dtype_size: Dict[str, int] = {}

    for t in tensors.values():
        dtype = t.dtype.replace("torch.", "")
        dtype_counts[dtype] += 1
        dtype_params[dtype] = dtype_params.get(dtype, 0) + t.numel
        dtype_size[dtype] = dtype_size.get(dtype, 0) + t.size_bytes

    table = Table(title="Data Types Summary")
    table.add_column("Dtype", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Parameters", justify="right")
    table.add_column("Size", justify="right")

    for dtype, count in dtype_counts.most_common():
        size = dtype_size[dtype]
        size_str = f"{size / 1024 / 1024:.2f} MB" if size > 1024 * 1024 else f"{size / 1024:.2f} KB"
        table.add_row(dtype, str(count), f"{dtype_params[dtype]:,}", size_str)

    console.print(table)


def print_layer_summary(
    console: Console,
    tensors: Dict[str, TensorInfo],
    delimiter: str = ".",
) -> None:
    """Print summary grouped by top-level layer."""
    from collections import defaultdict

    layer_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"count": 0, "params": 0, "size": 0}
    )

    for t in tensors.values():
        parts = t.name.split(delimiter)
        layer = parts[0] if len(parts) > 1 else "(root)"

        layer_stats[layer]["count"] += 1
        layer_stats[layer]["params"] += t.numel
        layer_stats[layer]["size"] += t.size_bytes

    table = Table(title="Layer Summary")
    table.add_column("Layer", style="cyan")
    table.add_column("Tensors", justify="right")
    table.add_column("Parameters", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("% Params", justify="right")

    total_params = sum(s["params"] for s in layer_stats.values())

    # Sort by params
    sorted_layers = sorted(
        layer_stats.items(), key=lambda x: x[1]["params"], reverse=True
    )

    for layer, stats in sorted_layers:
        size = stats["size"]
        size_str = f"{size / 1024 / 1024:.2f} MB" if size > 1024 * 1024 else f"{size / 1024:.2f} KB"
        pct = stats["params"] / total_params * 100 if total_params > 0 else 0
        table.add_row(
            layer,
            str(stats["count"]),
            format_params(stats["params"]),
            size_str,
            f"{pct:.1f}%",
        )

    console.print(table)


def print_anomalies(console: Console, anomalies: Dict[str, List[TensorStats]]) -> None:
    """Print detected anomalies."""
    has_anomalies = any(len(v) > 0 for v in anomalies.values())

    if not has_anomalies:
        console.print("[green]No anomalies detected![/green]")
        return

    console.print("[bold red]Anomalies Detected:[/bold red]")

    if anomalies["nan"]:
        console.print(f"\n[red]Tensors with NaN values ({len(anomalies['nan'])}):[/red]")
        for s in anomalies["nan"][:10]:
            console.print(f"  - {s.name}: {s.nan_count} NaN values ({s.nan_ratio * 100:.1f}%)")

    if anomalies["inf"]:
        console.print(f"\n[red]Tensors with Inf values ({len(anomalies['inf'])}):[/red]")
        for s in anomalies["inf"][:10]:
            console.print(f"  - {s.name}: {s.inf_count} Inf values ({s.inf_ratio * 100:.1f}%)")

    if anomalies["all_zero"]:
        console.print(f"\n[yellow]Tensors that are all zeros ({len(anomalies['all_zero'])}):[/yellow]")
        for s in anomalies["all_zero"][:10]:
            console.print(f"  - {s.name}: {s.shape_str}")

    if anomalies["high_sparsity"]:
        console.print(f"\n[yellow]Tensors with high sparsity >90% ({len(anomalies['high_sparsity'])}):[/yellow]")
        for s in anomalies["high_sparsity"][:10]:
            console.print(f"  - {s.name}: {s.sparsity * 100:.1f}% zeros")

    if anomalies["extreme_values"]:
        console.print(f"\n[yellow]Tensors with extreme values ({len(anomalies['extreme_values'])}):[/yellow]")
        for s in anomalies["extreme_values"][:10]:
            console.print(f"  - {s.name}: min={format_number(s.min_val)}, max={format_number(s.max_val)}")
