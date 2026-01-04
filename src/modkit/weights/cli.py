"""CLI for weight file analysis."""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from modkit.weights.analyzer import WeightAnalyzer, detect_format
from modkit.weights.display import (
    create_console,
    print_anomalies,
    print_dtype_summary,
    print_file_summary,
    print_layer_summary,
    print_metadata,
    print_stats_table,
    print_tensor_list,
    print_tensor_tree,
)
from modkit.weights.stats import find_anomalies


@click.group()
@click.version_option(version="0.1.0")
def main():
    """Weight file analysis tools."""
    pass


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--json", "-j", "output_json", is_flag=True, help="Output as JSON")
@click.option("--output", "-o", type=click.Path(), help="Output file path")
@click.option("--tree", "-t", is_flag=True, help="Show tensor structure as tree")
@click.option("--stats", "-s", is_flag=True, help="Compute and show tensor statistics")
@click.option("--sort", type=click.Choice(["name", "size", "params"]), default="name", help="Sort tensors by")
@click.option("--limit", "-n", type=int, help="Limit number of tensors shown")
@click.option("--filter", "-f", "filter_pattern", help="Filter tensors by regex pattern")
@click.option("--layers", "-l", is_flag=True, help="Show layer summary")
@click.option("--dtypes", "-d", is_flag=True, help="Show dtype summary")
@click.option("--check", "-c", is_flag=True, help="Check for anomalies (NaN, Inf, etc.)")
@click.option("--all", "-a", "show_all", is_flag=True, help="Show all information")
def info(
    path: str,
    output_json: bool,
    output: Optional[str],
    tree: bool,
    stats: bool,
    sort: str,
    limit: Optional[int],
    filter_pattern: Optional[str],
    layers: bool,
    dtypes: bool,
    check: bool,
    show_all: bool,
):
    """Analyze a weight file and display information.

    PATH can be a weight file (.pt, .pth, .bin, .safetensors) or a directory
    containing sharded weight files.

    Examples:

        # Basic info
        weight-analyzer info model.pt

        # Show as tree structure
        weight-analyzer info model.safetensors --tree

        # Show statistics with anomaly check
        weight-analyzer info model.pt --stats --check

        # Export to JSON
        weight-analyzer info model.pt --json -o analysis.json

        # Filter specific layers
        weight-analyzer info model.pt -f "attention"
    """
    console = create_console()

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Loading weight file...", total=None)
            analyzer = WeightAnalyzer(path)
            info = analyzer.info

        # JSON output
        if output_json:
            json_str = analyzer.to_json()
            if output:
                with open(output, "w") as f:
                    f.write(json_str)
                console.print(f"[green]Saved to {output}[/green]")
            else:
                console.print(json_str)
            return

        # Show all if requested
        if show_all:
            tree = True
            stats = True
            layers = True
            dtypes = True
            check = True

        # File summary
        print_file_summary(console, info)

        # Metadata
        if info.metadata:
            print_metadata(console, info.metadata)

        # Dtype summary
        if dtypes:
            print_dtype_summary(console, info.tensors)
            console.print()

        # Layer summary
        if layers:
            print_layer_summary(console, info.tensors)
            console.print()

        # Tensor tree or list
        if tree:
            print_tensor_tree(console, info.tensors)
        else:
            print_tensor_list(
                console, info.tensors, sort_by=sort, limit=limit, filter_pattern=filter_pattern
            )

        # Statistics
        if stats:
            console.print()
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task("Computing statistics...", total=None)
                stats_list = analyzer.compute_stats()

            print_stats_table(console, stats_list, sort_by=sort, limit=limit)

        # Anomaly check
        if check:
            console.print()
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                progress.add_task("Checking for anomalies...", total=None)
                if not stats:
                    stats_list = analyzer.compute_stats()
                anomalies = find_anomalies(stats_list)

            print_anomalies(console, anomalies)

        # Save output if requested
        if output and not output_json:
            analyzer.save_json(output)
            console.print(f"\n[green]Analysis saved to {output}[/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.argument("tensor_name")
@click.option("--stats", "-s", is_flag=True, help="Show detailed statistics")
def tensor(path: str, tensor_name: str, stats: bool):
    """Show information about a specific tensor.

    Examples:

        weight-analyzer tensor model.pt "layer.0.weight"
        weight-analyzer tensor model.pt "*.attention.*" --stats
    """
    console = create_console()

    try:
        analyzer = WeightAnalyzer(path)

        # Check if it's a pattern
        if "*" in tensor_name or "?" in tensor_name:
            import fnmatch

            matches = [
                name
                for name in analyzer.get_tensor_names()
                if fnmatch.fnmatch(name, tensor_name)
            ]
            if not matches:
                console.print(f"[yellow]No tensors matching '{tensor_name}'[/yellow]")
                return

            console.print(f"[cyan]Found {len(matches)} matching tensors:[/cyan]\n")
            for name in matches[:20]:
                tensor_info = analyzer.get_tensor_info(name)
                if tensor_info:
                    console.print(
                        f"  [green]{name}[/green]: {tensor_info.shape_str} "
                        f"[dim]{tensor_info.dtype}[/dim]"
                    )
            if len(matches) > 20:
                console.print(f"  ... and {len(matches) - 20} more")
            return

        # Single tensor
        tensor_info = analyzer.get_tensor_info(tensor_name)
        if tensor_info is None:
            console.print(f"[red]Tensor '{tensor_name}' not found[/red]")

            # Suggest similar names
            similar = [
                name
                for name in analyzer.get_tensor_names()
                if tensor_name.lower() in name.lower()
            ][:5]
            if similar:
                console.print("\n[yellow]Similar tensors:[/yellow]")
                for name in similar:
                    console.print(f"  - {name}")
            return

        console.print(f"[bold cyan]Tensor: {tensor_name}[/bold cyan]\n")
        console.print(f"  Shape: {tensor_info.shape_str}")
        console.print(f"  Dtype: {tensor_info.dtype}")
        console.print(f"  Parameters: {tensor_info.numel:,}")
        console.print(f"  Size: {tensor_info.size_human}")

        if stats:
            console.print("\n[bold cyan]Statistics:[/bold cyan]")
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=True,
            ) as progress:
                progress.add_task("Computing statistics...", total=None)
                tensor_stats = analyzer.compute_tensor_stats(tensor_name, compute_median=True)

            console.print(f"  Min: {tensor_stats.min_val:.6g}")
            console.print(f"  Max: {tensor_stats.max_val:.6g}")
            console.print(f"  Mean: {tensor_stats.mean_val:.6g}")
            console.print(f"  Std: {tensor_stats.std_val:.6g}")
            if tensor_stats.median_val is not None:
                console.print(f"  Median: {tensor_stats.median_val:.6g}")
            console.print(f"  Zeros: {tensor_stats.zero_count:,} ({tensor_stats.sparsity * 100:.1f}%)")

            if tensor_stats.has_issues:
                console.print(f"\n  [red]Issues:[/red]")
                if tensor_stats.nan_count > 0:
                    console.print(f"    - NaN values: {tensor_stats.nan_count}")
                if tensor_stats.inf_count > 0:
                    console.print(f"    - Inf values: {tensor_stats.inf_count}")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@main.command()
@click.argument("path1", type=click.Path(exists=True))
@click.argument("path2", type=click.Path(exists=True))
@click.option("--json", "-j", "output_json", is_flag=True, help="Output as JSON")
def compare(path1: str, path2: str, output_json: bool):
    """Compare two weight files.

    Shows differences in tensor names, shapes, dtypes, and values.

    Examples:

        weight-analyzer compare model_v1.pt model_v2.pt
        weight-analyzer compare base.safetensors finetuned.safetensors --json
    """
    console = create_console()

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Loading and comparing files...", total=None)
            analyzer1 = WeightAnalyzer(path1)
            analyzer2 = WeightAnalyzer(path2)
            diff = analyzer1.compare_with(analyzer2)

        if output_json:
            import json

            # Convert TensorStats to dict for JSON serialization
            serializable_diff = {
                "only_in_first": diff["only_in_first"],
                "only_in_second": diff["only_in_second"],
                "shape_mismatch": diff["shape_mismatch"],
                "dtype_mismatch": diff["dtype_mismatch"],
                "value_diff": [
                    {
                        "key": d["key"],
                        "mean_diff": d["mean_diff"],
                        "std_diff": d["std_diff"],
                    }
                    for d in diff["value_diff"]
                ],
            }
            console.print(json.dumps(serializable_diff, indent=2))
            return

        console.print("[bold cyan]Comparison Results[/bold cyan]\n")

        console.print(f"File 1: {path1}")
        console.print(f"  Tensors: {analyzer1.info.num_tensors}")
        console.print(f"  Parameters: {analyzer1.info.total_params_human}")

        console.print(f"\nFile 2: {path2}")
        console.print(f"  Tensors: {analyzer2.info.num_tensors}")
        console.print(f"  Parameters: {analyzer2.info.total_params_human}")

        # Only in first
        if diff["only_in_first"]:
            console.print(f"\n[yellow]Only in {Path(path1).name} ({len(diff['only_in_first'])}):[/yellow]")
            for name in diff["only_in_first"][:10]:
                console.print(f"  - {name}")
            if len(diff["only_in_first"]) > 10:
                console.print(f"  ... and {len(diff['only_in_first']) - 10} more")

        # Only in second
        if diff["only_in_second"]:
            console.print(f"\n[yellow]Only in {Path(path2).name} ({len(diff['only_in_second'])}):[/yellow]")
            for name in diff["only_in_second"][:10]:
                console.print(f"  - {name}")
            if len(diff["only_in_second"]) > 10:
                console.print(f"  ... and {len(diff['only_in_second']) - 10} more")

        # Shape mismatches
        if diff["shape_mismatch"]:
            console.print(f"\n[red]Shape mismatches ({len(diff['shape_mismatch'])}):[/red]")
            for m in diff["shape_mismatch"][:10]:
                console.print(f"  - {m['key']}: {list(m['shape1'])} vs {list(m['shape2'])}")

        # Dtype mismatches
        if diff["dtype_mismatch"]:
            console.print(f"\n[yellow]Dtype mismatches ({len(diff['dtype_mismatch'])}):[/yellow]")
            for m in diff["dtype_mismatch"][:10]:
                console.print(f"  - {m['key']}: {m['dtype1']} vs {m['dtype2']}")

        # Value differences
        if diff["value_diff"]:
            console.print(f"\n[cyan]Value differences ({len(diff['value_diff'])}):[/cyan]")
            # Sort by mean diff
            sorted_diffs = sorted(diff["value_diff"], key=lambda x: x["mean_diff"], reverse=True)
            for d in sorted_diffs[:10]:
                console.print(
                    f"  - {d['key']}: mean_diff={d['mean_diff']:.6g}, std_diff={d['std_diff']:.6g}"
                )
            if len(sorted_diffs) > 10:
                console.print(f"  ... and {len(sorted_diffs) - 10} more")

        if not any([
            diff["only_in_first"],
            diff["only_in_second"],
            diff["shape_mismatch"],
            diff["dtype_mismatch"],
            diff["value_diff"],
        ]):
            console.print("\n[green]Files are identical in structure and values![/green]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@main.command()
@click.argument("path", type=click.Path(exists=True))
@click.argument("pattern")
def search(path: str, pattern: str):
    """Search for tensors by name pattern.

    Uses regex pattern matching.

    Examples:

        weight-analyzer search model.pt "attention"
        weight-analyzer search model.pt "layer\\.\\d+\\.weight"
    """
    console = create_console()

    try:
        analyzer = WeightAnalyzer(path)
        matches = analyzer.search_tensors(pattern)

        if not matches:
            console.print(f"[yellow]No tensors matching '{pattern}'[/yellow]")
            return

        console.print(f"[cyan]Found {len(matches)} matching tensors:[/cyan]\n")

        for name in matches:
            tensor_info = analyzer.get_tensor_info(name)
            if tensor_info:
                console.print(
                    f"  [green]{name}[/green]\n"
                    f"    Shape: {tensor_info.shape_str}  "
                    f"Dtype: {tensor_info.dtype}  "
                    f"Params: {tensor_info.numel:,}"
                )

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@main.command()
@click.argument("path", type=click.Path(exists=True))
def detect(path: str):
    """Detect the format of a weight file.

    Examples:

        weight-analyzer detect model.bin
        weight-analyzer detect ./my_model/
    """
    console = create_console()

    try:
        fmt = detect_format(Path(path))
        if fmt:
            console.print(f"[green]Detected format: {fmt}[/green]")
        else:
            console.print("[yellow]Could not detect format[/yellow]")

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
