#!/usr/bin/env python3
"""DeepFact Researcher - Zero-Config 60-Second Demo Runner.

Demonstrates the 4-agent consensus verification pipeline:
- PlannerAgent: Query decomposition into atomic sub-questions
- SearcherAgent: Multi-source evidence ingestion with credibility weighting
- FactCheckerAgent: N x M Cross-Verification Matrix and mathematical truth scoring
- SynthesizerAgent: Cited Markdown research brief and multi-tier Citation DAG export

Executes in <5 seconds without external API keys.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure package is discoverable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich import box

from deepfact.pipeline import DeepFactPipeline
from deepfact.graph import CitationDAGBuilder
from deepfact.models import AlignmentVerdict
from deepfact.models import SourceDocument


def load_sources(path: str) -> list[SourceDocument]:
    """Load a JSON array of SourceDocument-compatible evidence records."""
    source_path = Path(path).expanduser().resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("Evidence file must contain a JSON array")
    try:
        return [SourceDocument.model_validate(item) for item in payload]
    except Exception as exc:
        raise ValueError(f"Invalid evidence record: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(
        description="DeepFact Researcher: Multi-Agent Consensus Verification Demo"
    )
    parser.add_argument(
        "--scenario",
        choices=["llm", "battery"],
        default="llm",
        help="Research scenario to evaluate: 'llm' (Nexus-100B) or 'battery' (VoltSolid-Gen3)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print serialized Citation DAG in JSON format",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT),
        help="Directory to save exported citation_graph.json and citation_graph.mmd",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip simulated progress delays for instantaneous execution",
    )
    parser.add_argument("--query", help="Research query used with the built-in or supplied evidence")
    parser.add_argument(
        "--sources",
        help="JSON file containing a SourceDocument array; enables real evidence ingestion without a web crawler",
    )
    args = parser.parse_args()

    console = Console()

    # If --json requested, run silently and dump JSON
    custom_sources = load_sources(args.sources) if args.sources else None
    if args.json:
        pipeline = DeepFactPipeline(scenario_hint=args.scenario, custom_sources=custom_sources)
        report = pipeline.run(query=args.query)
        print(report.dag.to_json(indent=2))
        sys.exit(0)

    # 1. Header Banner
    scenario_label = (
        "Frontier LLM Benchmarks & Compute Audit"
        if args.scenario == "llm"
        else "Solid-State Battery Fast-Charging Claims"
    )

    console.print()
    if custom_sources is not None:
        scenario_label = "Supplied evidence"
    console.print(
        Panel(
            f"[bold cyan]DEEPFACT RESEARCHER[/bold cyan] :mag: [bold white]| Multi-Agent Fact Verification System[/bold white]\n"
            f"[dim]Mathematical Consensus Scoring • Cross-Verification Matrix • Citation DAG Generator[/dim]\n"
            f"[yellow]Scenario[/yellow]: [bold white]{scenario_label}[/bold white]",
            box=box.DOUBLE_EDGE,
            style="cyan",
            expand=False,
        )
    )

    # 2. Pipeline Execution with Progress Indicators
    step_delay = 0.0 if args.fast else 0.15
    pipeline = DeepFactPipeline(scenario_hint=args.scenario, custom_sources=custom_sources)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30),
        console=console,
        transient=True,
    ) as progress:
        t1 = progress.add_task("[cyan]PlannerAgent: Decomposing research query...", total=100)
        time.sleep(step_delay)
        progress.update(t1, completed=100)

        t2 = progress.add_task("[yellow]SearcherAgent: Ingesting multi-source evidence corpus...", total=100)
        time.sleep(step_delay)
        progress.update(t2, completed=100)

        t3 = progress.add_task("[green]FactCheckerAgent: Constructing N x M cross-verification matrix...", total=100)
        time.sleep(step_delay)
        progress.update(t3, completed=100)

        t4 = progress.add_task("[magenta]SynthesizerAgent: Generating cited dossier & Citation DAG...", total=100)
        time.sleep(step_delay)
        progress.update(t4, completed=100)

    # Execute actual pipeline logic
    start_time = time.time()
    report = pipeline.run(query=args.query)
    elapsed = time.time() - start_time

    # 3. Stage 1 Summary: Planning & Sources
    console.print(f"[bold green]✔[/bold green] [bold white]Research Query[/bold white]: [italic]{report.topic}[/italic]")
    console.print(f"[bold green]✔[/bold green] [dim]Ingested {len(report.verification_result.sources)} authoritative sources | Evaluated {len(report.verification_result.claims)} atomic claims in {elapsed:.2f}s[/dim]\n")

    # 4. Stage 2 Display: N x M Cross-Verification Matrix
    sources = report.verification_result.sources
    claims = report.verification_result.claims
    matrix = report.verification_result

    matrix_table = Table(
        title="[bold cyan]Phase 1: N × M Cross-Verification Alignment Matrix[/bold cyan]",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    matrix_table.add_column("Claim ID", style="bold white", width=10)
    matrix_table.add_column("Statement Summary", style="dim", width=42)

    for s in sources:
        # Header with source_id and credibility
        matrix_table.add_column(
            f"{s.source_id}\n(w={s.credibility_weight:.2f})",
            justify="center",
            width=14,
        )

    for c in claims:
        short_stmt = c.statement if len(c.statement) <= 40 else c.statement[:37] + "..."
        row_cells = [c.claim_id, short_stmt]
        for s in sources:
            cell = matrix.get_cell(c.claim_id, s.source_id)
            if not cell or cell.verdict == AlignmentVerdict.NEUTRAL:
                row_cells.append("[dim]--[/dim]")
            elif cell.verdict == AlignmentVerdict.SUPPORT:
                row_cells.append(f"[bold green]SUP[/bold green] [dim]({cell.relevance_score:.2f})[/dim]")
            elif cell.verdict == AlignmentVerdict.CONTRADICT:
                row_cells.append(f"[bold red]CON[/bold red] [dim]({cell.relevance_score:.2f})[/dim]")
        matrix_table.add_row(*row_cells)

    console.print(matrix_table)
    console.print()

    # 5. Stage 3 Display: Mathematical Consensus Scorecard
    score_table = Table(
        title="[bold green]Phase 2: Mathematical Consensus & Truth Confidence Ranking[/bold green]",
        box=box.HEAVY_EDGE,
        header_style="bold cyan",
    )
    score_table.add_column("Claim ID", style="bold white", width=10)
    score_table.add_column("Status", justify="center", width=14)
    score_table.add_column("Confidence Score (Tk)", justify="right", width=22)
    score_table.add_column("Evidence Mass (M+ / M-)", justify="center", width=24)
    score_table.add_column("Corroboration Breakdown", width=28)

    for c in claims:
        if c.status.value == "VERIFIED":
            status_str = "[bold black on green] VERIFIED [/bold black on green]"
            score_style = "bold green"
        elif c.status.value == "DISPUTED":
            status_str = "[bold black on yellow] DISPUTED [/bold black on yellow]"
            score_style = "bold yellow"
        else:
            status_str = "[bold white on red] UNVERIFIED [/bold white on red]"
            score_style = "bold red"

        m = c.metrics
        mass_str = f"M+={m.supporting_mass:.2f} | M-={m.contradicting_mass:.2f}" if m else "N/A"
        sup_str = f"[green]SUP[/green]: {','.join(c.supporting_sources)}" if c.supporting_sources else "[dim]No SUP[/dim]"
        con_str = f" [red]CON[/red]: {','.join(c.contradicting_sources)}" if c.contradicting_sources else ""
        corrob_str = f"{sup_str}{con_str}"

        score_table.add_row(
            c.claim_id,
            status_str,
            f"[{score_style}]{c.confidence_score * 100:.1f}% ({c.confidence_score:.3f})[/{score_style}]",
            mass_str,
            corrob_str,
        )

    console.print(score_table)
    console.print()

    # 6. Stage 4 Display: Synthesized Dossier Excerpt
    verified_count = sum(1 for c in claims if c.status.value == "VERIFIED")
    disputed_count = sum(1 for c in claims if c.status.value == "DISPUTED")
    unverified_count = sum(1 for c in claims if c.status.value == "UNVERIFIED")

    console.print(
        Panel(
            f"[bold white]Executive Dossier Brief[/bold white]\n\n"
            f"[dim]{report.summary}[/dim]\n\n"
            f"[bold cyan]Consensus Breakdown[/bold cyan]: "
            f"[green]{verified_count} Verified[/green] • "
            f"[yellow]{disputed_count} Disputed[/yellow] • "
            f"[red]{unverified_count} Unverified[/red]\n"
            f"[bold cyan]Synthesized Sections[/bold cyan]: {len(report.sections)} thematic sections generated with strict inline citations.",
            title="[bold magenta]Phase 3: Synthesized Research Brief[/bold magenta]",
            box=box.ROUNDED,
            style="white",
        )
    )
    console.print()

    # 7. Stage 5: Export Citation DAG
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "citation_graph.json"
    mmd_path = out_dir / "citation_graph.mmd"

    CitationDAGBuilder.export_json(report.dag, json_path)
    CitationDAGBuilder.export_mermaid(report.dag, mmd_path)

    console.print(
        Panel(
            f"[bold green]✔ DAG Artifacts Exported Successfully![/bold green]\n\n"
            f"[white]1. JSON Citation Graph[/white]: [cyan]{json_path}[/cyan] ({len(report.dag.nodes)} nodes, {len(report.dag.edges)} edges)\n"
            f"[white]2. Mermaid Topology[/white]:    [cyan]{mmd_path}[/cyan] (3-tier interactive graph)\n\n"
            f"[dim]Run with [bold]--scenario battery[/bold] to test solid-state battery claims.[/dim]\n"
            f"[dim]Run with [bold]--json[/bold] for programmatic DAG pipe consumption.[/dim]",
            title="[bold green]Phase 4: Artifact Generation[/bold green]",
            box=box.ROUNDED,
            style="green",
        )
    )


if __name__ == "__main__":
    main()
