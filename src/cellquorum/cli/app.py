"""Command-line interface for CellQuorum."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Import Annotated for Typer-compatible option metadata without B008 violations,
# and TYPE_CHECKING so engine types can be annotated without importing the engine.
from typing import TYPE_CHECKING, Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

# Import the package version. This is a plain string constant, so it is the one
# engine import cheap enough to do at module scope.
from cellquorum.version import __version__

# umap-learn (used by scanpy's neighbour graph) imports TensorFlow whenever it is installed, and
# TensorFlow prints a multi-line C++ startup banner on first load. That is noise in front of
# every analysis for someone who never asked for TensorFlow. Set the level before anything can
# import it, and only if the user has not chosen one. The log level alone does not silence the
# oneDNN notice (measured), so that is switched off too; it only affects TensorFlow's own
# numerics, which CellQuorum does not use.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# The engine imports (run_pipeline, the config loader, the planner, the exception
# base) are deliberately NOT at module scope: each reaches
# cellquorum.config.models, which aggregates all 30 stage config modules and costs
# ~1.6s. Paying that to print `--version` or `--help` made the CLI feel broken.
# Each command imports what it needs in its own body instead, so startup cost is
# proportional to the work actually requested.
if TYPE_CHECKING:
    from cellquorum.core.planner import PipelinePlan

# Store the default configuration path as a module-level constant.
DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


app = typer.Typer(
    name="cellquorum",
    help="CellQuorum: publication-grade scRNA-seq workflow engine.",
    no_args_is_help=False,
    invoke_without_command=True,
)

# Create a Rich console for formatted CLI output.
console = Console()


def _print_stage_table(plan: PipelinePlan) -> None:
    """
    Print the planned CellQuorum stage table.

    The stage table gives users a direct preview of which major workflow layers
    are enabled by configuration. Later planner versions will add method-level
    gates, but this already prevents hidden behavior by showing the configured
    stage-level plan.

    Args:
        plan: PipelinePlan object produced by the planner.
    """

    table = Table(title="CellQuorum stage plan")

    table.add_column("Stage", style="cyan", no_wrap=True)

    table.add_column("Status", style="bold")

    table.add_column("Methods, inputs and required outputs")
    table.add_column("Reason")

    # Iterate over each planned stage.
    for stage in plan.stages:
        # Choose a readable status label.
        status_label = "enabled" if stage.enabled else "disabled"

        # Choose a display style based on stage status.
        status_style = "green" if stage.enabled else "red"

        table.add_row(
            stage.name,
            f"[{status_style}]{status_label}[/{status_style}]",
            "\n".join(
                [
                    ", ".join(stage.methods),
                    *stage.required_inputs,
                    *stage.required_data,
                    *(f"{entry} (optional)" for entry in stage.optional_data),
                    *stage.expected_outputs,
                ]
            ).strip(),
            stage.reason,
        )

    console.print(table)


def _print_backend_table(plan: PipelinePlan) -> None:
    """
    Print the backend availability table.

    Backend visibility is central to CellQuorum's design because R, Rscript, GPU,
    and RAPIDS support are optional but first-class. The CLI should show which
    backends are registered and whether they are currently available.

    Args:
        plan: PipelinePlan object produced by the planner.
    """

    table = Table(title="CellQuorum backend status")

    table.add_column("Backend", style="cyan", no_wrap=True)

    table.add_column("Kind", no_wrap=True)

    table.add_column("Available", style="bold", no_wrap=True)

    table.add_column("Missing")

    table.add_column("Warnings")

    for row in plan.backend_status_table:
        # A backend no enabled stage reaches is reported without being probed,
        # and shows as unknown rather than as missing: calling it "no" would read
        # as a broken install when nothing was ever checked.
        raw_available = row["available"]

        if raw_available is None:
            available_label = "-"
            available_style = "yellow"
        else:
            available = bool(raw_available)
            available_label = "yes" if available else "no"
            available_style = "green" if available else "red"

        # Build a readable missing requirements string.
        missing = ", ".join(str(item) for item in row["missing"]) or "-"

        # Build a readable warning string.
        warnings = "; ".join(str(item) for item in row["warnings"]) or "-"

        table.add_row(
            str(row["name"]),
            str(row["kind"]),
            f"[{available_style}]{available_label}[/{available_style}]",
            missing,
            warnings,
        )

    console.print(table)


def _print_planner_warnings(plan: PipelinePlan) -> None:
    """
    Print planner-level warnings.

    Planner warnings are not necessarily fatal. They tell the user when a desired
    backend or capability is enabled in config but unavailable in the current
    environment.

    Args:
        plan: PipelinePlan object produced by the planner.
    """

    # Return early when no planner warnings exist.
    if not plan.warnings:
        return

    console.print("\n[bold yellow]Planner warnings[/bold yellow]")

    # Iterate over planner warnings.
    for warning in plan.warnings:
        console.print(f"[yellow]- {warning}[/yellow]")


@app.callback()
def callback(
    context: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the CellQuorum version and exit.",
            is_eager=True,
        ),
    ] = False,
) -> None:
    """
    Handle global CellQuorum CLI options.

    Args:
        context: Typer command context.
        version: Whether to print the package version and exit.
    """

    # Print the package version when requested.
    if version:
        console.print(f"cellquorum {__version__}")

        # Exit after printing the version.
        raise typer.Exit()

    # Show help when no subcommand is provided.
    if context.invoked_subcommand is None:
        console.print(context.get_help())

        # Exit successfully after printing help.
        raise typer.Exit()


@app.command("demo")
def demo_command(
    directory: Annotated[
        Path,
        typer.Argument(help="Folder to write the demo data and config into."),
    ] = Path("cellquorum_demo"),
) -> None:
    """
    Write a tiny synthetic dataset and a ready-to-run config, to try CellQuorum.

    The data is random and means nothing biologically; it exists so a first run needs
    nothing but this command. The printed next steps run it in about a minute on a laptop.

    Args:
        directory: Folder to write ``input.h5ad`` and ``config.yaml`` into.
    """

    if directory.exists() and any(directory.iterdir()):
        console.print(
            f"[bold red]Cannot write the demo:[/bold red] {directory} already exists and is "
            "not empty. Choose another folder, for example `cellquorum demo my_demo`."
        )
        raise typer.Exit(code=1)

    from cellquorum.datasets.demo import write_demo_project

    _, config_path = write_demo_project(directory)
    console.print(f"Wrote a demo dataset and config to {directory}.")
    console.print("\nTry it:")
    console.print(f"  cellquorum plan --config {config_path}")
    console.print(f"  cellquorum run --config {config_path} --output-dir {directory / 'run'}")
    console.print(f"Then open {directory / 'run' / 'reports' / 'report.html'} in a browser.")


@app.command("import-counts")
def import_counts_command(source: Path, output: Path) -> None:
    """Convert a 10x matrix or library sheet to count-bearing AnnData."""
    import os
    import tempfile

    from cellquorum.io.study_inputs import import_libraries

    if output.suffix.lower() != ".h5ad" or output.exists():
        raise typer.BadParameter("Choose a new output file ending in .h5ad.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        prepared = Path(tmp) / "counts.h5ad"
        sheet = import_libraries(source, prepared)
        os.link(prepared, output)
    typer.echo(f"Wrote {len(sheet)} libraries to {output}.")


@app.command("publication")
def publication_command(
    directory: Path,
    question: Annotated[
        list[str] | None,
        typer.Option("--question", help="Study question to render. Repeat for multiple questions."),
    ] = None,
) -> None:
    """Regenerate manuscript figures from a completed run's recorded artifacts."""
    from cellquorum.cli.study import _metadata
    from cellquorum.config.models import CellQuorumConfig
    from cellquorum.core.artifacts import ArtifactManager
    from cellquorum.core.context import PipelinePaths
    from cellquorum.core.publication import write_publication_bundle
    from cellquorum.core.stage import StageExecutionRecord

    root = directory.resolve()
    if not (root / "provenance/stage_execution_records.json").is_file():
        raise typer.BadParameter("Choose a completed CellQuorum run directory.")
    with PipelinePaths.from_output_dir(root).exclusive_run():
        raw = json.loads((root / "provenance/resolved_config.json").read_text())
        if question:
            raw["run"]["study_questions"] = question
        config = CellQuorumConfig.model_validate(raw)
        records = [
            StageExecutionRecord.from_dict(row)
            for row in json.loads((root / "provenance/stage_execution_records.json").read_text())
        ]
        obj = root / "objects" / config.run.final_object_name
        obs = _metadata(obj)[0] if obj.is_file() else None
        import pandas as pd

        from cellquorum.core.reports import render_html

        manager = ArtifactManager.from_root(root)
        panels = write_publication_bundle(config, records, manager, obs)
        if config.report.html:
            manager.write_text(
                render_html(config=config, records=records, run_root=root, panels=panels),
                name="run_report_html",
                relative_path="reports/report.html",
                kind="html",
                description="Study report with manuscript panels.",
            )
        manifest = root / "provenance/artifact_manifest.csv"
        if manifest.is_file():
            previous = pd.read_csv(manifest)
            updated = manager.to_manifest_dataframe()
            kept = previous.loc[~previous.path.isin(updated.path)]
            manager.write_dataframe(
                pd.concat([kept, updated], ignore_index=True),
                name="artifact_manifest",
                relative_path="provenance/artifact_manifest.csv",
                index=False,
                description="Updated artifact index including regenerated manuscript panels.",
            )
    typer.echo(f"{len(panels)} manuscript panels. Open {root / 'reports/publication/index.html'}")


@app.command("init")
def init_command(
    directory: Annotated[Path, typer.Argument(help="Study folder for config.yaml and the run.")],
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            exists=True,
            readable=True,
            help="AnnData, a 10x matrix, Cell Ranger outs, or a CSV/TSV sample sheet",
        ),
    ],
) -> None:
    """Set up a CPU study interactively using the counts and metadata in your own .h5ad."""
    from cellquorum.cli.study import init_study
    from cellquorum.core.exceptions import CellQuorumError

    try:
        init_study(directory, input_path)
    except (CellQuorumError, OSError, ValueError, KeyError) as error:
        typer.echo(f"Cannot set up the study. {error}", err=True)
        raise typer.Exit(code=1) from error


@app.command("plan")
def plan_command(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to a CellQuorum YAML configuration file.",
        ),
    ] = DEFAULT_CONFIG_PATH,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print the pipeline plan as JSON instead of Rich tables.",
        ),
    ] = False,
) -> None:
    """
    Build and display a CellQuorum execution plan.

    This command validates the configuration, checks registered backend
    availability, and prints the configured stage plan before any heavy analysis
    is run.

    Args:
        config: Path to the CellQuorum YAML configuration file.
        json_output: Whether to print machine-readable JSON.
    """

    # Import the engine only now that real work is being asked for (see the note
    # beside the module imports).
    from cellquorum.config.loader import load_config
    from cellquorum.core.exceptions import CellQuorumConfigError
    from cellquorum.core.planner import build_pipeline_plan

    # Try to load and validate the configuration.
    try:
        # Load the resolved CellQuorum configuration.
        loaded_config = load_config(config)

        pipeline_plan = build_pipeline_plan(loaded_config)

    # Convert configuration errors into CLI-friendly failures.
    except CellQuorumConfigError as error:
        console.print(f"[bold red]Configuration error:[/bold red] {error}")

        # Exit with a non-zero status code.
        raise typer.Exit(code=1) from error

    if json_output:
        # Serialize the plan dictionary as formatted JSON without Rich wrapping.
        typer.echo(json.dumps(pipeline_plan.to_dict(), indent=2))
        if pipeline_plan.blockers:
            raise typer.Exit(code=1)
        return

    # Print a concise plan header.
    console.print("[bold]CellQuorum plan[/bold]")

    console.print(f"Profile: [cyan]{pipeline_plan.profile}[/cyan]\n")

    _print_stage_table(pipeline_plan)

    _print_backend_table(pipeline_plan)

    _print_planner_warnings(pipeline_plan)
    if pipeline_plan.blockers:
        typer.echo("\n".join(pipeline_plan.blockers), err=True)
        raise typer.Exit(code=1)


@app.command("run")
def run_command(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to a CellQuorum YAML configuration file.",
        ),
    ] = DEFAULT_CONFIG_PATH,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            "-o",
            help="Output directory for the CellQuorum run.",
        ),
    ] = None,
    bootstrap_only: Annotated[
        bool,
        typer.Option(
            "--bootstrap-only",
            help="Initialize directory structure without executing stages.",
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print the initialized run summary as JSON.",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            "-q",
            help="Suppress progress output and run silently.",
        ),
    ] = False,
    from_stage: Annotated[
        str | None,
        typer.Option(
            "--from-stage",
            help=(
                "Start at this stage, loading the newest checkpoint written before "
                "it. Requires a prior run with run.checkpoint enabled."
            ),
        ),
    ] = None,
    until_stage: Annotated[
        str | None,
        typer.Option(
            "--until-stage",
            help=(
                "Stop after this stage, so the pipeline can be advanced one stage "
                "at a time and inspected between steps."
            ),
        ),
    ] = None,
) -> None:
    """
    Execute a CellQuorum pipeline run.

    This command validates configuration, creates the standardized run directory
    layout, builds the backend-aware execution plan, and executes enabled
    pipeline stages. When --bootstrap-only is specified, it only initializes
    the run structure without executing stages.

    Args:
        config: Path to the CellQuorum YAML configuration file.
        output_dir: Optional output directory override.
        bootstrap_only: Whether to skip stage execution and only bootstrap.
        json_output: Whether to print machine-readable JSON.
        quiet: Whether to suppress progress output.
    """

    # Import the engine only now that real work is being asked for (see the note
    # beside the module imports).
    from cellquorum.api import run_pipeline
    from cellquorum.config.loader import ConfigLoadError
    from cellquorum.core.exceptions import CellQuorumError

    # Try to initialize and optionally execute the CellQuorum pipeline run.
    try:
        # Run the public pipeline API from the supplied config path.
        import sys
        from contextlib import nullcontext, redirect_stdout

        # Analysis libraries may print progress from inside the Python process.
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            result = run_pipeline(
                config,
                output_dir=output_dir,
                execute=not bootstrap_only,
                quiet=quiet or json_output,
                from_stage=from_stage,
                until_stage=until_stage,
            )

    # Convert configuration failures into CLI-friendly errors.
    except ConfigLoadError as error:
        console.print(f"[bold red]Configuration error:[/bold red] {error}")

        # Exit with a non-zero status code.
        raise typer.Exit(code=1) from error

    # Convert CellQuorum runtime failures into CLI-friendly errors.
    except CellQuorumError as error:
        console.print(f"[bold red]Run error:[/bold red] {error}")

        # Exit with a non-zero status code.
        raise typer.Exit(code=1) from error

    # Convert unexpected bootstrap failures into CLI-friendly errors.
    except (TypeError, ValueError, RuntimeError) as error:
        console.print(f"[bold red]Run error:[/bold red] {error}")

        # Exit with a non-zero status code.
        raise typer.Exit(code=1) from error

    execution_result = result.execution_result
    executed = execution_result is not None
    successful_stages = execution_result.succeeded_stage_names() if execution_result else []
    skipped_stages = execution_result.skipped_stage_names() if execution_result else []
    disabled_stages = execution_result.disabled_stage_names() if execution_result else []
    unable_stages = execution_result.unable_to_run_stage_names() if execution_result else []
    failed_stages = execution_result.failed_stage_names() if execution_result else []

    recorded = (
        {r.stage_name for r in execution_result.stage_execution_records}
        if execution_result
        else set()
    )
    unreached = (
        [s for s in result.plan.enabled_stage_names() if s not in recorded] if executed else []
    )
    summary: dict[str, Any] = {
        "not_reached_stages": unreached,
        "run_id": result.context.run_id,
        "profile": result.plan.profile,
        "output_dir": str(result.context.paths.root),
        "provenance_dir": str(result.context.paths.provenance),
        "artifact_manifest": str(result.context.paths.provenance / "artifact_manifest.csv"),
        "pipeline_plan": str(result.context.paths.provenance / "pipeline_plan.json"),
        "backend_status": str(result.context.paths.provenance / "backend_status.json"),
        "enabled_stages": result.plan.enabled_stage_names(),
        "warnings": list(result.plan.warnings),
        "executed": executed,
        "successful_stages": successful_stages,
        "skipped_stages": skipped_stages,
        "disabled_stages": disabled_stages,
        "unable_to_run_stages": unable_stages,
        "not_applicable_stages": [
            r.stage_name for r in execution_result.stage_execution_records if r.not_applicable
        ]
        if execution_result
        else [],
        "reused_stages": (
            [
                r.stage_name
                for r in execution_result.stage_execution_records
                if r.reused_from_checkpoint
            ]
            if execution_result
            else []
        ),
        "failed_stages": failed_stages,
    }
    report = next((a.path for a in result.artifacts.artifacts if a.name == "run_report_html"), None)
    if report is not None:
        summary["report_html"] = str(report)

    if json_output:
        # Serialize the run summary without Rich wrapping.
        typer.echo(json.dumps(summary, indent=2))

        # Exit with non-zero status when stages failed.
        if failed_stages:
            raise typer.Exit(code=1)

        return

    # Print the run header.
    if failed_stages:
        console.print("[bold red]CellQuorum run failed[/bold red]")
    elif executed:
        console.print("[bold]CellQuorum run complete[/bold]")
    else:
        console.print("[bold]CellQuorum run initialized[/bold]")

    console.print(f"Run ID: [cyan]{summary['run_id']}[/cyan]")

    console.print(f"Profile: [cyan]{summary['profile']}[/cyan]")

    console.print(f"Output directory: [cyan]{summary['output_dir']}[/cyan]")
    if report is not None:
        console.print("Open the run report:", str(report), markup=False, soft_wrap=True)

    console.print(f"Provenance: [cyan]{summary['provenance_dir']}[/cyan]")

    console.print(f"Artifact manifest: [cyan]{summary['artifact_manifest']}[/cyan]")

    console.print(f"Pipeline plan: [cyan]{summary['pipeline_plan']}[/cyan]")

    console.print(f"Backend status: [cyan]{summary['backend_status']}[/cyan]")

    # Print execution summary when stages were executed.
    if executed:
        console.print("\n[bold]Stage execution summary[/bold]")

        if successful_stages:
            console.print(f"[green]Successful: {', '.join(successful_stages)}[/green]")

        # Only stages that were wanted but could not run are worth a colour. The many that the
        # configuration simply left off are counted, not listed: a long yellow list of them
        # buried the one stage that mattered.
        if unreached:
            console.print(f"Selected but not reached: {', '.join(unreached)}", markup=False)
        if unable_stages:
            console.print(f"[yellow]Skipped (could not run): {', '.join(unable_stages)}[/yellow]")
        if disabled_stages:
            console.print(
                f"Not enabled in this configuration: {len(disabled_stages)} stages "
                "(listed in provenance/stage_plan.csv)"
            )

        if failed_stages:
            console.print(f"[red]Failed: {', '.join(failed_stages)}[/red]")

    # Print planner warnings when present.
    if summary["warnings"]:
        console.print("\n[bold yellow]Planner warnings[/bold yellow]")

        for warning in summary["warnings"]:
            console.print(f"[yellow]- {warning}[/yellow]")

    # Exit with non-zero status when stages failed.
    if failed_stages:
        raise typer.Exit(code=1)


def main() -> None:
    """
    Run the CellQuorum command-line interface.

    This function exists so pyproject console scripts can point to a stable
    callable while tests can still import the Typer app directly.
    """

    # Execute the Typer application.
    app()


# Allow `python -m cellquorum.cli.app` to work. Without this guard the module
# imports cleanly and exits silently, which looks indistinguishable from a CLI
# that ran and printed nothing.
if __name__ == "__main__":
    main()
