"""Generate monitoring reports: sentiment trends, top mentions, crisis timeline, competitor comparison."""

import logging
import time
from datetime import datetime, timezone

logger = logging.getLogger("sentinel.reporter")


class Reporter:
    """Generates comprehensive monitoring reports from database records."""

    def __init__(self, config: dict):
        self.report_config = config.get("reporting", {})
        self.default_period = self.report_config.get("default_period_hours", 24)
        self.top_mentions_count = self.report_config.get("top_mentions_count", 10)
        self.include_competitors = self.report_config.get("include_competitors", True)
        self.include_crisis_timeline = self.report_config.get("include_crisis_timeline", True)
        self.format = self.report_config.get("format", "markdown")

    async def generate_report(self, db, hours: int | None = None, brand_name: str = "") -> str:
        """Generate a full monitoring report.

        Args:
            db: Database instance for querying data.
            hours: Report period in hours (default from config).
            brand_name: Brand name for report title.

        Returns:
            Formatted report string.
        """
        hours = hours or self.default_period
        since = time.time() - (hours * 3600)

        # Gather data
        mentions = await db.get_mentions(since=since, limit=1000)
        sentiment_history = await db.get_sentiment_history(since=since, limit=1000)
        alerts = await db.get_alerts(since=since, limit=100)
        token_usage = await db.get_token_usage_summary(since=since)

        sections = []

        # Header
        sections.append(self._format_header(brand_name, hours))

        # Executive Summary
        sections.append(self._format_executive_summary(mentions, sentiment_history, alerts))

        # Sentiment Trends
        sections.append(self._format_sentiment_trends(sentiment_history))

        # Top Mentions
        sections.append(self._format_top_mentions(mentions))

        # Alert / Crisis Timeline
        if self.include_crisis_timeline and alerts:
            sections.append(self._format_crisis_timeline(alerts))

        # Platform Breakdown
        sections.append(self._format_platform_breakdown(mentions))

        # Competitor Comparison
        if self.include_competitors:
            comp_mentions = await db.get_competitor_mentions(since=since, limit=500)
            comp_summary = await db.get_competitor_sentiment_summary(since=since)
            sections.append(self._format_competitor_comparison(comp_mentions, comp_summary))

        # Token Usage
        sections.append(self._format_token_usage(token_usage))

        # Footer
        sections.append(self._format_footer())

        return "\n\n".join(sections)

    def _format_header(self, brand_name: str, hours: int) -> str:
        """Format report header."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        title = f"Sentinel Monitoring Report"
        if brand_name:
            title += f" - {brand_name}"
        lines = [
            "=" * 60,
            title.center(60),
            "=" * 60,
            f"Period: Last {hours} hours",
            f"Generated: {now}",
            "",
        ]
        return "\n".join(lines)

    def _format_executive_summary(self, mentions: list, sentiment: list, alerts: list) -> str:
        """Format the executive summary section."""
        total_mentions = len(mentions)
        avg_sentiment = 0.0
        if sentiment:
            scores = [s.get("overall_score", 0.0) for s in sentiment]
            avg_sentiment = sum(scores) / len(scores) if scores else 0.0

        # Count by severity
        severity_counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
        for alert in alerts:
            sev = alert.get("severity", "low")
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        # Sentiment label
        if avg_sentiment >= 0.3:
            sentiment_label = "Positive"
        elif avg_sentiment <= -0.3:
            sentiment_label = "Negative"
        else:
            sentiment_label = "Neutral"

        # Platform distribution
        platform_counts: dict[str, int] = {}
        for m in mentions:
            p = m.get("platform", "unknown")
            platform_counts[p] = platform_counts.get(p, 0) + 1

        lines = [
            "EXECUTIVE SUMMARY",
            "-" * 40,
            f"Total Mentions: {total_mentions}",
            f"Average Sentiment: {avg_sentiment:.3f} ({sentiment_label})",
            f"Total Alerts: {len(alerts)}",
            f"  Critical: {severity_counts['critical']}",
            f"  High: {severity_counts['high']}",
            f"  Medium: {severity_counts['medium']}",
            f"  Low: {severity_counts['low']}",
            "",
            "Platform Distribution:",
        ]
        for platform, count in sorted(platform_counts.items(), key=lambda x: -x[1]):
            pct = (count / total_mentions * 100) if total_mentions else 0
            lines.append(f"  {platform}: {count} ({pct:.1f}%)")

        return "\n".join(lines)

    def _format_sentiment_trends(self, sentiment: list) -> str:
        """Format sentiment trend analysis."""
        if not sentiment:
            return "SENTIMENT TRENDS\n" + "-" * 40 + "\nNo sentiment data available."

        scores = [s.get("overall_score", 0.0) for s in sentiment]
        avg = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)

        # Aspect aggregation
        aspect_totals: dict[str, list[float]] = {}
        for s in sentiment:
            aspects = s.get("aspect_scores", {})
            if isinstance(aspects, str):
                import json
                try:
                    aspects = json.loads(aspects)
                except (json.JSONDecodeError, TypeError):
                    aspects = {}
            for aspect, score in aspects.items():
                aspect_totals.setdefault(aspect, []).append(float(score))

        lines = [
            "SENTIMENT TRENDS",
            "-" * 40,
            f"Average: {avg:.3f}",
            f"Range: [{min_score:.3f}, {max_score:.3f}]",
            f"Data points: {len(scores)}",
        ]

        if aspect_totals:
            lines.append("")
            lines.append("Aspect Breakdown:")
            for aspect, scores_list in sorted(aspect_totals.items()):
                aspect_avg = sum(scores_list) / len(scores_list)
                lines.append(f"  {aspect}: {aspect_avg:.3f} ({len(scores_list)} mentions)")

        # Simple ASCII sparkline of sentiment trend
        lines.append("")
        lines.append("Trend (oldest -> newest):")
        lines.append(self._sparkline(scores, width=50))

        return "\n".join(lines)

    def _format_top_mentions(self, mentions: list) -> str:
        """Format the top mentions by engagement."""
        if not mentions:
            return "TOP MENTIONS\n" + "-" * 40 + "\nNo mentions recorded."

        # Sort by engagement score
        sorted_mentions = sorted(mentions, key=lambda m: m.get("engagement_score", 0), reverse=True)
        top = sorted_mentions[:self.top_mentions_count]

        lines = [
            f"TOP {len(top)} MENTIONS (by engagement)",
            "-" * 40,
        ]
        for i, m in enumerate(top, 1):
            content = (m.get("content", "") or "")[:120].replace("\n", " ")
            platform = m.get("platform", "?")
            engagement = m.get("engagement_score", 0)
            author = m.get("author", "unknown")
            lines.append(f"  {i}. [{platform}] @{author} (engagement: {engagement:.0f})")
            lines.append(f"     {content}")
            lines.append("")

        return "\n".join(lines)

    def _format_crisis_timeline(self, alerts: list) -> str:
        """Format alert/crisis timeline."""
        if not alerts:
            return "CRISIS TIMELINE\n" + "-" * 40 + "\nNo alerts recorded."

        lines = [
            "CRISIS TIMELINE",
            "-" * 40,
        ]
        for alert in alerts:
            ts = alert.get("created_at", 0)
            time_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if ts else "?"
            severity = alert.get("severity", "?").upper()
            title = alert.get("title", "Untitled")[:80]
            resolved = " [RESOLVED]" if alert.get("resolved") else ""
            lines.append(f"  [{time_str}] [{severity}]{resolved} {title}")

        return "\n".join(lines)

    def _format_platform_breakdown(self, mentions: list) -> str:
        """Format per-platform mention breakdown."""
        if not mentions:
            return "PLATFORM BREAKDOWN\n" + "-" * 40 + "\nNo data."

        by_platform: dict[str, list] = {}
        for m in mentions:
            p = m.get("platform", "unknown")
            by_platform.setdefault(p, []).append(m)

        lines = [
            "PLATFORM BREAKDOWN",
            "-" * 40,
        ]
        for platform, m_list in sorted(by_platform.items(), key=lambda x: -len(x[1])):
            avg_engagement = sum(m.get("engagement_score", 0) for m in m_list) / len(m_list)
            lines.append(f"  {platform}:")
            lines.append(f"    Mentions: {len(m_list)}")
            lines.append(f"    Avg Engagement: {avg_engagement:.1f}")
            lines.append("")

        return "\n".join(lines)

    def _format_competitor_comparison(self, mentions: list, summary: list) -> str:
        """Format competitor comparison section."""
        lines = [
            "COMPETITOR COMPARISON",
            "-" * 40,
        ]

        if not summary and not mentions:
            lines.append("No competitor data available.")
            return "\n".join(lines)

        if summary:
            for comp in summary:
                name = comp.get("competitor_name", "?")
                count = comp.get("mention_count", 0)
                avg_sent = comp.get("avg_sentiment")
                avg_eng = comp.get("avg_engagement", 0)
                sent_str = f"{avg_sent:.3f}" if avg_sent is not None else "N/A"
                lines.append(f"  {name}:")
                lines.append(f"    Mentions: {count}")
                lines.append(f"    Avg Sentiment: {sent_str}")
                lines.append(f"    Avg Engagement: {avg_eng:.1f}")
                lines.append("")
        elif mentions:
            # Fallback: group from raw mentions
            by_comp: dict[str, list] = {}
            for m in mentions:
                name = m.get("competitor_name", "unknown")
                by_comp.setdefault(name, []).append(m)
            for name, m_list in sorted(by_comp.items(), key=lambda x: -len(x[1])):
                scores = [m.get("sentiment_score", 0) for m in m_list if m.get("sentiment_score") is not None]
                avg_sent = sum(scores) / len(scores) if scores else 0
                lines.append(f"  {name}: {len(m_list)} mentions, avg sentiment: {avg_sent:.3f}")

        return "\n".join(lines)

    def _format_token_usage(self, usage: dict) -> str:
        """Format token usage section."""
        lines = [
            "TOKEN USAGE",
            "-" * 40,
        ]
        if usage and any(v is not None for v in usage.values()):
            lines.append(f"  Total Prompt Tokens: {usage.get('total_prompt') or 0}")
            lines.append(f"  Total Completion Tokens: {usage.get('total_completion') or 0}")
            lines.append(f"  Grand Total: {usage.get('grand_total') or 0}")
            lines.append(f"  API Operations: {usage.get('operations') or 0}")
        else:
            lines.append("  No token usage recorded.")
        return "\n".join(lines)

    def _format_footer(self) -> str:
        """Format report footer."""
        return "---\nEnd of Report\nGenerated by Sentinel Agent v1.0.0"

    def _sparkline(self, values: list[float], width: int = 50) -> str:
        """Generate a simple ASCII sparkline."""
        if not values:
            return "  (no data)"

        # Downsample to width
        if len(values) > width:
            step = len(values) / width
            sampled = [values[int(i * step)] for i in range(width)]
        else:
            sampled = values

        chars = " .:-=+*#%@"
        min_v = min(sampled)
        max_v = max(sampled)
        range_v = max_v - min_v if max_v != min_v else 1.0

        line = "  "
        for v in sampled:
            idx = int((v - min_v) / range_v * (len(chars) - 1))
            line += chars[idx]

        return line + f"  [{min_v:.2f} .. {max_v:.2f}]"

    async def generate_json_report(self, db, hours: int | None = None) -> dict:
        """Generate a report as a JSON-serializable dict.

        Args:
            db: Database instance.
            hours: Report period in hours.

        Returns:
            Dict with all report data.
        """
        import json

        hours = hours or self.default_period
        since = time.time() - (hours * 3600)

        mentions = await db.get_mentions(since=since, limit=1000)
        sentiment = await db.get_sentiment_history(since=since, limit=1000)
        alerts = await db.get_alerts(since=since, limit=100)
        token_usage = await db.get_token_usage_summary(since=since)

        scores = [s.get("overall_score", 0.0) for s in sentiment]
        avg_sentiment = sum(scores) / len(scores) if scores else 0.0

        return {
            "period_hours": hours,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "total_mentions": len(mentions),
                "total_sentiment_analyses": len(sentiment),
                "total_alerts": len(alerts),
                "average_sentiment": round(avg_sentiment, 4),
            },
            "token_usage": token_usage,
            "alerts": alerts[:50],
            "top_mentions": sorted(mentions, key=lambda m: m.get("engagement_score", 0), reverse=True)[:self.top_mentions_count],
        }
