"""CLI entry point for Sentinel Agent with subcommands: monitor, alert, report, watchlist, history."""

import asyncio
import logging
import os
import sys
import time
from datetime import datetime, timezone

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

from .config import Config
from .agent import SentinelAgent
from .database import Database

console = Console()

BANNER = r"""
 ____            _   _            _             _
/ ___|  ___  ___| |_(_)_ __   ___| |_ ___  _ __(_)_ __   __ _
\___ \ / _ \/ __| __| | '_ \ / __| __/ _ \| '__| | '_ \ / _` |
 ___) |  __/ (__| |_| | | | | (__| || (_) | |  | | | | | (_| |
|____/ \___|\___|\__|_|_| |_|\___|\__\___/|_|  |_|_| |_|\__, |
                                                         |___/
"""


def setup_logging(level: str = "INFO"):
    """Configure logging format and level."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


@click.group()
@click.option("--config", "-c", "config_path", default="config.yaml", help="Path to config YAML file.")
@click.option("--env", "-e", "env_path", default=".env", help="Path to .env file.")
@click.pass_context
def cli(ctx, config_path, env_path):
    """Sentinel Agent - Autonomous social media monitoring and crisis detection."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path
    ctx.obj["env_path"] = env_path


@cli.command()
@click.option("--interval", "-i", type=int, default=None, help="Scan interval in seconds (overrides config).")
@click.option("--once", is_flag=True, help="Run a single cycle and exit.")
@click.pass_context
def monitor(ctx, interval, once):
    """Start the autonomous monitoring loop.

    Continuously scans feeds, analyzes sentiment, detects anomalies,
    and triggers actions on a configurable interval.
    """
    console.print(BANNER, style="bold cyan")
    console.print("[bold]Starting Sentinel Agent Monitor[/bold]\n")

    config = Config(ctx.obj["config_path"], ctx.obj["env_path"])
    if interval:
        config._data.setdefault("agent", {})["scan_interval"] = interval

    setup_logging(config.get("agent", "log_level", default="INFO"))

    console.print(f"Config: {ctx.obj['config_path']}")
    console.print(f"Database: {config.db_path}")
    console.print(f"Scan interval: {config.scan_interval}s")
    console.print(f"Watchlists: {len(config.watchlists)}")
    console.print(f"Competitors: {len(config.competitors)}")
    console.print(f"LLM model: {config.llm_model}")
    console.print(f"Mode: {'single cycle' if once else 'continuous'}\n")

    agent = SentinelAgent(config)
    asyncio.run(agent.start(single_cycle=once))


@cli.command()
@click.option("--watchlist", "-w", default=None, help="Filter by watchlist name.")
@click.pass_context
def alert(ctx, watchlist):
    """Run a single anomaly/crisis detection check.

    Analyzes recent data for anomalies and crisis signals
    without running a full scan cycle.
    """
    console.print(BANNER, style="bold cyan")
    console.print("[bold]Running Alert Check[/bold]\n")

    config = Config(ctx.obj["config_path"], ctx.obj["env_path"])
    setup_logging("WARNING")

    agent = SentinelAgent(config)
    anomalies = asyncio.run(agent.run_alert_check())

    if not anomalies:
        console.print("[green]No anomalies or crisis signals detected.[/green]")
        return

    console.print(f"[yellow]Detected {len(anomalies)} signal(s):[/yellow]\n")

    for i, anomaly in enumerate(anomalies, 1):
        severity = anomaly.get("severity", "unknown")
        a_type = anomaly.get("type", "unknown")

        # Color by severity
        color_map = {"low": "blue", "medium": "yellow", "high": "red", "critical": "bold red"}
        color = color_map.get(severity, "white")

        panel_content = f"Type: {a_type}\n{anomaly.get('description', 'No details')}"
        if anomaly.get("crisis_keywords"):
            panel_content += f"\nKeywords: {', '.join(anomaly['crisis_keywords'])}"
        if anomaly.get("recommended_actions"):
            panel_content += "\n\nRecommended Actions:"
            for j, action in enumerate(anomaly["recommended_actions"], 1):
                panel_content += f"\n  {j}. {action}"

        title = f"Alert {i}: [{severity.upper()}] {a_type}"
        console.print(Panel(panel_content, title=title, border_style=color))


@cli.command()
@click.option("--hours", "-h", "hours", type=int, default=None, help="Report period in hours (default: from config).")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON instead of formatted text.")
@click.pass_context
def report(ctx, hours, as_json):
    """Generate a monitoring report.

    Produces a comprehensive report covering sentiment trends,
    top mentions, crisis timeline, and competitor comparison.
    """
    config = Config(ctx.obj["config_path"], ctx.obj["env_path"])

    agent = SentinelAgent(config)

    if as_json:
        import json
        from .reporter import Reporter
        reporter = Reporter(config=config.data)
        db = Database(db_path=config.db_path)

        async def _run():
            await db.connect()
            try:
                data = await reporter.generate_json_report(db, hours=hours)
                return data
            finally:
                await db.close()

        data = asyncio.run(_run())
        console.print(json.dumps(data, indent=2, default=str))
    else:
        report_text = asyncio.run(agent.run_report(hours=hours))
        console.print(report_text)


@cli.command("watchlist")
@click.option("--action", "-a", type=click.Choice(["list", "add", "remove"]), required=True,
              help="Action: list, add, or remove a watchlist entry.")
@click.option("--name", "-n", default=None, help="Watchlist name (required for add/remove).")
@click.option("--keywords", "-k", default="", help="Comma-separated keywords (for add).")
@click.option("--patterns", "-p", default="", help="Comma-separated regex patterns (for add).")
@click.option("--category", default="custom", help="Category for the watchlist entry (for add).")
@click.option("--priority", default="medium", type=click.Choice(["low", "medium", "high"]),
              help="Priority level (for add).")
@click.pass_context
def watchlist_cmd(ctx, action, name, keywords, patterns, category, priority):
    """Manage watchlists: list, add, or remove entries."""
    config = Config(ctx.obj["config_path"], ctx.obj["env_path"])

    if action == "list":
        _display_watchlists(config)
    elif action == "add":
        if not name:
            console.print("[red]Error: --name is required for 'add' action[/red]")
            sys.exit(1)
        kw_list = [k.strip() for k in keywords.split(",") if k.strip()]
        pat_list = [p.strip() for p in patterns.split(",") if p.strip()]
        config.add_watchlist(name, kw_list, pat_list, category, priority)
        config.save(ctx.obj["config_path"])
        console.print(f"[green]Added watchlist '{name}' with {len(kw_list)} keywords, {len(pat_list)} patterns[/green]")
    elif action == "remove":
        if not name:
            console.print("[red]Error: --name is required for 'remove' action[/red]")
            sys.exit(1)
        if config.remove_watchlist(name):
            config.save(ctx.obj["config_path"])
            console.print(f"[green]Removed watchlist '{name}'[/green]")
        else:
            console.print(f"[red]Watchlist '{name}' not found[/red]")


def _display_watchlists(config: Config):
    """Display all watchlists in a formatted table."""
    watchlists = config.watchlists
    if not watchlists:
        console.print("[yellow]No watchlists configured.[/yellow]")
        return

    table = Table(title="Watchlists", show_lines=True)
    table.add_column("Name", style="cyan")
    table.add_column("Category", style="green")
    table.add_column("Priority", style="yellow")
    table.add_column("Keywords", style="white")
    table.add_column("Patterns", style="dim")

    for wl in watchlists:
        name = wl.get("name", "")
        category = wl.get("category", "")
        priority = wl.get("priority", "medium")
        kw = ", ".join(wl.get("keywords", []))
        pat = ", ".join(wl.get("patterns", []))
        table.add_row(name, category, priority, kw or "-", pat or "-")

    console.print(table)

    # Also show competitors
    competitors = config.competitors
    if competitors:
        console.print()
        comp_table = Table(title="Competitors", show_lines=True)
        comp_table.add_column("Name", style="cyan")
        comp_table.add_column("Keywords", style="white")
        comp_table.add_column("Patterns", style="dim")

        for comp in competitors:
            comp_table.add_row(
                comp.get("name", ""),
                ", ".join(comp.get("keywords", [])),
                ", ".join(comp.get("patterns", [])) or "-",
            )
        console.print(comp_table)


@cli.command()
@click.option("--type", "-t", "log_type", type=click.Choice(["alerts", "actions", "all"]),
              default="all", help="Type of history to display.")
@click.option("--limit", "-l", type=int, default=20, help="Number of entries to show.")
@click.option("--severity", "-s", default=None, help="Filter alerts by severity.")
@click.pass_context
def history(ctx, log_type, limit, severity):
    """View alert and action history from the database."""
    config = Config(ctx.obj["config_path"], ctx.obj["env_path"])

    async def _show_history():
        db = Database(db_path=config.db_path)
        await db.connect()
        try:
            if log_type in ("alerts", "all"):
                await _display_alerts(db, limit, severity)
            if log_type in ("actions", "all"):
                if log_type == "all":
                    console.print()
                await _display_actions(db, limit)
        finally:
            await db.close()

    asyncio.run(_show_history())


async def _display_alerts(db: Database, limit: int, severity: str | None):
    """Display alerts in a formatted table."""
    alerts = await db.get_alerts(severity=severity, limit=limit)
    if not alerts:
        console.print("[yellow]No alerts found.[/yellow]")
        return

    table = Table(title="Alert History", show_lines=True)
    table.add_column("ID", style="dim")
    table.add_column("Time", style="cyan")
    table.add_column("Severity", style="bold")
    table.add_column("Type", style="green")
    table.add_column("Title", style="white")
    table.add_column("Status", style="yellow")

    severity_styles = {
        "low": "blue", "medium": "yellow", "high": "red", "critical": "bold red"
    }

    for alert in alerts:
        ts = alert.get("created_at", 0)
        time_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%m-%d %H:%M") if ts else "?"
        severity = alert.get("severity", "?")
        sev_style = severity_styles.get(severity, "white")

        if alert.get("resolved"):
            status = "[green]Resolved[/green]"
        elif alert.get("acknowledged"):
            status = "[yellow]Acknowledged[/yellow]"
        else:
            status = "[red]Open[/red]"

        title = (alert.get("title", "") or "")[:60]
        table.add_row(
            str(alert.get("id", "")),
            time_str,
            f"[{sev_style}]{severity.upper()}[/{sev_style}]",
            alert.get("alert_type", "?"),
            title,
            status,
        )

    console.print(table)


async def _display_actions(db: Database, limit: int):
    """Display action log in a formatted table."""
    actions = await db.get_action_logs(limit=limit)
    if not actions:
        console.print("[yellow]No action logs found.[/yellow]")
        return

    table = Table(title="Action History", show_lines=True)
    table.add_column("ID", style="dim")
    table.add_column("Time", style="cyan")
    table.add_column("Alert ID", style="dim")
    table.add_column("Action", style="green")
    table.add_column("Status", style="yellow")
    table.add_column("Result", style="white")

    for action in actions:
        ts = action.get("executed_at", 0)
        time_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%m-%d %H:%M") if ts else "?"
        status = action.get("status", "?")
        status_style = {"success": "green", "error": "red", "pending": "yellow"}.get(status, "white")
        result = (action.get("result", "") or "")[:50]

        table.add_row(
            str(action.get("id", "")),
            time_str,
            str(action.get("alert_id", "-")),
            action.get("action_type", "?"),
            f"[{status_style}]{status}[/{status_style}]",
            result,
        )

    console.print(table)


if __name__ == "__main__":
    cli()
