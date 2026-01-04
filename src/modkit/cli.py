"""Main CLI entry point for modkit."""

import click

from modkit.weights.cli import main as weights_main


@click.group()
@click.version_option(version="0.1.0")
def main():
    """ModKit - Utilities for model training, inference, and analysis."""
    pass


# Add weights subcommand
main.add_command(weights_main, name="weights")


if __name__ == "__main__":
    main()
