"""Anomaly detection engine for identifying unusual patterns in social media data."""

import logging
import math
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger("sentinel.anomaly")


class AnomalyType(str, Enum):
    """Types of anomalies that can be detected."""
    SENTIMENT_SHIFT = "sentiment_shift"
    VOLUME_SPIKE = "volume_spike"
    VIRAL_CONTENT = "viral_content"
    COMPETITOR_SURGE = "competitor_surge"


@dataclass
class Anomaly:
    """A detected anomaly in monitoring data."""
    anomaly_type: AnomalyType
    severity: str  # low, medium, high, critical
    description: str
    current_value: float
    baseline_value: float
    deviation: float
    metadata: dict


class AnomalyDetector:
    """Detects anomalies in mention volume, sentiment, and engagement patterns."""

    def __init__(self, config: dict):
        self.window_size = config.get("window_size", 20)
        self.std_multiplier = config.get("std_multiplier", 2.5)
        self.min_data_points = config.get("min_data_points", 5)
        self.viral_velocity_threshold = config.get("viral_velocity_threshold", 100)
        self.viral_time_window = config.get("viral_time_window", 3600)

    def detect_sentiment_shift(self, sentiment_history: list[dict]) -> Anomaly | None:
        """Detect sudden shifts in sentiment scores.

        Args:
            sentiment_history: List of dicts with 'overall_score' and 'analyzed_at' fields,
                               ordered by time (newest first).

        Returns:
            An Anomaly if a shift is detected, None otherwise.
        """
        if len(sentiment_history) < self.min_data_points:
            return None

        scores = [s.get("overall_score", 0.0) for s in sentiment_history]
        # Reverse to chronological order (oldest first)
        scores.reverse()

        if len(scores) < self.min_data_points:
            return None

        # Calculate rolling statistics from historical data
        window = scores[-self.window_size - 1:-1] if len(scores) > self.window_size else scores[:-1]
        if len(window) < self.min_data_points:
            return None

        mean = sum(window) / len(window)
        variance = sum((x - mean) ** 2 for x in window) / len(window)
        std = math.sqrt(variance) if variance > 0 else 0.1

        current = scores[-1]
        deviation = abs(current - mean) / std if std > 0 else 0

        if deviation >= self.std_multiplier:
            direction = "dropped" if current < mean else "risen"
            severity = self._severity_from_deviation(deviation)
            return Anomaly(
                anomaly_type=AnomalyType.SENTIMENT_SHIFT,
                severity=severity,
                description=f"Sentiment has {direction} significantly: current={current:.2f}, baseline={mean:.2f} ({deviation:.1f} std devs)",
                current_value=current,
                baseline_value=mean,
                deviation=deviation,
                metadata={"direction": direction, "std": std},
            )
        return None

    def detect_volume_spike(self, mention_counts: list[int]) -> Anomaly | None:
        """Detect sudden spikes in mention volume.

        Args:
            mention_counts: List of mention counts per time window,
                           ordered chronologically (oldest first).

        Returns:
            An Anomaly if a spike is detected, None otherwise.
        """
        if len(mention_counts) < self.min_data_points:
            return None

        # Use historical data (all but last) to compute baseline
        historical = mention_counts[:-1]
        if len(historical) < self.min_data_points:
            return None

        mean = sum(historical) / len(historical)
        variance = sum((x - mean) ** 2 for x in historical) / len(historical)
        std = math.sqrt(variance) if variance > 0 else max(mean * 0.1, 1.0)

        current = mention_counts[-1]
        deviation = (current - mean) / std if std > 0 else 0

        if deviation >= self.std_multiplier:
            severity = self._severity_from_deviation(deviation)
            ratio = current / mean if mean > 0 else float("inf")
            return Anomaly(
                anomaly_type=AnomalyType.VOLUME_SPIKE,
                severity=severity,
                description=f"Mention volume spike: {current} mentions (baseline: {mean:.0f}, {ratio:.1f}x increase)",
                current_value=float(current),
                baseline_value=mean,
                deviation=deviation,
                metadata={"ratio": ratio, "mean": mean, "std": std},
            )
        return None

    def detect_viral_content(self, mentions: list[dict]) -> list[Anomaly]:
        """Detect viral content based on engagement velocity.

        Args:
            mentions: List of mention dicts with 'engagement_score' and 'discovered_at' fields.

        Returns:
            List of Anomaly objects for viral content detected.
        """
        anomalies = []
        now = time.time()
        window_start = now - self.viral_time_window

        # Filter to recent mentions
        recent = [m for m in mentions if m.get("discovered_at", 0) >= window_start]
        if not recent:
            return anomalies

        for mention in recent:
            engagement = mention.get("engagement_score", 0)
            if engagement >= self.viral_velocity_threshold:
                # Determine severity based on how far above threshold
                ratio = engagement / self.viral_velocity_threshold
                if ratio >= 10:
                    severity = "critical"
                elif ratio >= 5:
                    severity = "high"
                elif ratio >= 2:
                    severity = "medium"
                else:
                    severity = "low"

                content_preview = (mention.get("content", "") or "")[:100]
                anomalies.append(Anomaly(
                    anomaly_type=AnomalyType.VIRAL_CONTENT,
                    severity=severity,
                    description=f"Viral content detected (engagement: {engagement:.0f}): {content_preview}",
                    current_value=engagement,
                    baseline_value=float(self.viral_velocity_threshold),
                    deviation=ratio,
                    metadata={
                        "platform": mention.get("platform", "unknown"),
                        "source_url": mention.get("source_url", ""),
                        "author": mention.get("author", ""),
                    },
                ))

        return anomalies

    def detect_competitor_surge(self, competitor_history: list[dict],
                                baseline_history: list[dict] | None = None) -> list[Anomaly]:
        """Detect unusual activity around competitors.

        Args:
            competitor_history: Recent competitor mention data.
            baseline_history: Historical data for baseline comparison.

        Returns:
            List of Anomaly objects for competitor surges.
        """
        anomalies = []
        if not competitor_history:
            return anomalies

        # Group by competitor
        by_competitor: dict[str, list[dict]] = {}
        for mention in competitor_history:
            name = mention.get("competitor_name", "unknown")
            by_competitor.setdefault(name, []).append(mention)

        # Group baseline by competitor
        baseline_by_comp: dict[str, list[dict]] = {}
        if baseline_history:
            for mention in baseline_history:
                name = mention.get("competitor_name", "unknown")
                baseline_by_comp.setdefault(name, []).append(mention)

        for comp_name, mentions in by_competitor.items():
            count = len(mentions)
            baseline = baseline_by_comp.get(comp_name, [])
            baseline_count = len(baseline) if baseline else 1

            # Simple ratio-based detection
            if baseline_count > 0:
                ratio = count / baseline_count
                avg_engagement = sum(m.get("engagement_score", 0) for m in mentions) / max(count, 1)

                if ratio >= self.std_multiplier:
                    severity = self._severity_from_ratio(ratio)
                    anomalies.append(Anomaly(
                        anomaly_type=AnomalyType.COMPETITOR_SURGE,
                        severity=severity,
                        description=f"Competitor '{comp_name}' surge: {count} mentions ({ratio:.1f}x baseline)",
                        current_value=float(count),
                        baseline_value=float(baseline_count),
                        deviation=ratio,
                        metadata={
                            "competitor": comp_name,
                            "avg_engagement": avg_engagement,
                        },
                    ))

        return anomalies

    def _severity_from_deviation(self, deviation: float) -> str:
        """Map a standard deviation score to a severity level."""
        if deviation >= 5.0:
            return "critical"
        elif deviation >= 4.0:
            return "high"
        elif deviation >= 3.0:
            return "medium"
        else:
            return "low"

    def _severity_from_ratio(self, ratio: float) -> str:
        """Map a ratio to a severity level."""
        if ratio >= 10.0:
            return "critical"
        elif ratio >= 5.0:
            return "high"
        elif ratio >= 3.0:
            return "medium"
        else:
            return "low"
