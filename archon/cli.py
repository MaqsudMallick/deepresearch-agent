"""Command-line interface for Archon agent."""

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .core.agent import create_agent
from .evaluation.harness import EvaluationHarness, DEFAULT_BENCHMARKS

app = typer.Typer(
    name="archon",
    help="Archon: Autonomous Deep Research Agent",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    objective: str = typer.Argument(..., help="Research objective"),
    thread_id: Optional[str] = typer.Option(None, "--thread", "-t", help="Thread ID for persistence"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
) -> None:
    """Run the research agent on an objective."""
    console.print(
        Panel(
            f"[bold blue]Research Objective:[/bold blue]\n{objective}",
            title="Archon Research Agent",
        )
    )

    agent = create_agent()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Researching...", total=None)

        async def _run() -> dict:
            return await agent.run(objective, thread_id)

        result = asyncio.run(_run())

        progress.update(task, completed=True, description="Complete!")

    # Display results
    findings = result.get("findings", [])
    tool_calls = result.get("tool_calls", 0)
    messages = result.get("messages", [])

    console.print(f"\n[green]Research complete![/green]")
    console.print(f"Tool calls: {tool_calls}")
    console.print(f"Findings: {len(findings)}")

    # Show final AI response
    if messages:
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content and not hasattr(msg, "tool_call_id"):
                console.print("\n[bold]Research Summary:[/bold]")
                console.print(Panel(msg.content, border_style="blue"))
                break

    if findings:
        console.print("\n[bold]Key Findings:[/bold]")
        for i, finding in enumerate(findings[:5], 1):
            content = finding.content if hasattr(finding, "content") else str(finding)
            console.print(f"  {i}. {content[:200]}...")


@app.command()
def describe() -> None:
    """Describe the agent's capabilities."""
    agent = create_agent()
    console.print(Panel(agent.describe(), title="Archon Capabilities"))


@app.command()
def tools() -> None:
    """List all available tools."""
    agent = create_agent()

    table = Table(title="Available Tools")
    table.add_column("Namespace", style="cyan")
    table.add_column("Tool", style="green")
    table.add_column("Description")

    for namespace in sorted(agent.registry.get_namespaces()):
        tools = agent.registry.get_by_namespace(namespace)
        for tool in tools:
            table.add_row(
                namespace,
                tool.name,
                tool.description[:60] + "..." if len(tool.description) > 60 else tool.description,
            )

    console.print(table)
    console.print(f"\n[bold]Total:[/bold] {len(agent.registry)} tools across {len(agent.registry.get_namespaces())} namespaces")


@app.command()
def evaluate(
    benchmark_id: Optional[str] = typer.Option(None, "--benchmark", "-b", help="Specific benchmark to run"),
) -> None:
    """Run evaluation benchmarks."""
    harness = EvaluationHarness()

    if benchmark_id:
        benchmarks = [b for b in DEFAULT_BENCHMARKS if b.id == benchmark_id]
        if not benchmarks:
            console.print(f"[red]Benchmark '{benchmark_id}' not found[/red]")
            raise typer.Exit(1)
    else:
        benchmarks = DEFAULT_BENCHMARKS

    console.print(f"Running {len(benchmarks)} benchmark(s)...\n")

    async def _evaluate():
        return await harness.run_all(benchmarks)

    report = asyncio.run(_evaluate())

    # Display report
    table = Table(title="Evaluation Results")
    table.add_column("Benchmark")
    table.add_column("Status")
    table.add_column("Duration")
    table.add_column("Tool Calls")
    table.add_column("Coherence")
    table.add_column("Coverage")

    for result in report.results:
        status_color = "green" if result.status == "completed" else "red"
        table.add_row(
            result.benchmark_name,
            f"[{status_color}]{result.status}[/{status_color}]",
            f"{result.duration_seconds:.1f}s",
            str(result.tool_calls),
            f"{result.plan_coherence_score:.2f}",
            f"{result.topic_coverage_score:.2f}",
        )

    console.print(table)

    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Completed: {report.completed}/{report.total_benchmarks}")
    console.print(f"  Avg Duration: {report.average_duration:.1f}s")
    console.print(f"  Avg Tool Calls: {report.average_tool_calls:.1f}")
    console.print(f"  Avg Coherence: {report.average_plan_coherence:.2f}")
    console.print(f"  Avg Coverage: {report.average_topic_coverage:.2f}")


@app.command()
def benchmarks() -> None:
    """List available benchmarks."""
    table = Table(title="Available Benchmarks")
    table.add_column("ID", style="cyan")
    table.add_column("Name")
    table.add_column("Query")
    table.add_column("Timeout")

    for b in DEFAULT_BENCHMARKS:
        table.add_row(
            b.id,
            b.name,
            b.query[:50] + "..." if len(b.query) > 50 else b.query,
            f"{b.timeout_seconds}s",
        )

    console.print(table)


if __name__ == "__main__":
    app()
