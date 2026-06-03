"""Multi-signal crisis detection combining sentiment, volume, and keyword signals."""

import logging
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger("sentinel.crisis")


class CrisisSeverity(str, Enum):
    """Crisis severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class CrisisAlert:
    """A detected crisis event."""
    severity: CrisisSeverity
    title: str
    description: str
    signals: dict  # Individual signal scores that contributed
    related_mention_ids: list[int]
    crisis_keywords_found: list[str]
    avg_sentiment: float
    mention_count: int
    recommended_actions: list[str]


# Severity thresholds - thresholds use the tuple (min_mentions, sentiment_range)
SEVERITY_THRESHOLDS = {
    CrisisSeverity.LOW: {"min_mentions": 1, "sentiment_range": (-0.3, -0.1)},
    CrisisSeverity.MEDIUM: {"min_mentions": 5, "sentiment_range": (-0.6, -0.3)},
    CrisisSeverity.HIGH: {"min_mentions": 15, "sentiment_range": (-0.9, -0.6)},
    CrisisSeverity.CRITICAL: {"min_mentions": 30, "sentiment_range": (-1.0, -0.9)},
}


class CrisisDetector:
    """Detects brand crises by combining multiple signals:

    1. Negative sentiment score
    2. Mention volume spike
    3. Crisis keyword presence
    4. Engagement velocity
    """

    def __init__(self, config: dict):
        self.negative_threshold = config.get("negative_threshold", -0.3)
        self.volume_spike_multiplier = config.get("volume_spike_multiplier", 3.0)
        self.crisis_keywords = config.get("crisis_keywords", [])
        # Allow config to override severity thresholds
        config_severity = config.get("severity", {})
        if config_severity:
            for level_name, level_config in config_severity.items():
                try:
                    level = CrisisSeverity(level_name)
                    thresholds = SEVERITY_THRESHOLDS[level]
                    if "min_mentions" in level_config:
                        thresholds["min_mentions"] = level_config["min_mentions"]
                    if "sentinel_range" in level_config:
                        thresholds["sentiment_range"] = tuple(level_config["sentinel_range"])
                except (ValueError, KeyError):
                    pass

    def evaluate(self, mentions: list[dict], sentiment_scores: list[float],
                 mention_ids: list[int] | None = None,
                 volume_baseline: float | None = None) -> CrisisAlert | None:
        """Evaluate current data for crisis conditions.

        A crisis is detected when multiple negative signals converge:
        - Negative average sentiment below threshold
        - Elevated mention volume
        - Presence of crisis keywords

        Args:
            mentions: Recent mention dicts with 'content' field.
            sentiment_scores: Corresponding sentiment scores (-1.0 to 1.0).
            mention_ids: Optional list of mention database IDs.
            volume_baseline: Rolling average mention count for spike detection.

        Returns:
            CrisisAlert if a crisis is detected, None otherwise.
        """
        if not mentions or not sentiment_scores:
            return None

        mention_ids = mention_ids or []
        signal_scores = {}

        # Signal 1: Average sentiment
        avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
        sentiment_signal = self._score_sentiment_signal(avg_sentiment)
        signal_scores["sentiment"] = {"score": sentiment_signal, "value": avg_sentiment}

        # Signal 2: Volume spike
        mention_count = len(mentions)
        volume_signal = self._score_volume_signal(mention_count, volume_baseline)
        signal_scores["volume"] = {"score": volume_signal, "count": mention_count, "baseline": volume_baseline}

        # Signal 3: Crisis keywords
        crisis_kw_found = self._find_crisis_keywords(mentions)
        keyword_signal = self._score_keyword_signal(len(crisis_kw_found), len(mentions))
        signal_scores["keywords"] = {"score": keyword_signal, "found": crisis_kw_found}

        # Calculate composite crisis score (weighted)
        composite = (
            sentiment_signal * 0.4
            + volume_signal * 0.3
            + keyword_signal * 0.3
        )

        # Determine severity
        severity = self._determine_severity(composite, mention_count, avg_sentiment)

        if severity is None:
            logger.debug("No crisis detected (composite=%.2f, sentiment=%.2f, volume=%d, keywords=%d)",
                         composite, avg_sentiment, mention_count, len(crisis_kw_found))
            return None

        # Generate crisis alert
        title = self._generate_title(severity, crisis_kw_found, avg_sentiment)
        description = self._generate_description(severity, signal_scores, mention_count, avg_sentiment)
        actions = self._recommend_actions(severity)

        alert = CrisisAlert(
            severity=severity,
            title=title,
            description=description,
            signals=signal_scores,
            related_mention_ids=mention_ids[:50],  # Cap at 50
            crisis_keywords_found=crisis_kw_found,
            avg_sentiment=round(avg_sentiment, 3),
            mention_count=mention_count,
            recommended_actions=actions,
        )

        logger.warning("CRISIS DETECTED [%s]: %s", severity.value.upper(), title)
        return alert

    def _score_sentiment_signal(self, avg_sentiment: float) -> float:
        """Score how negative the sentiment is (0.0 to 1.0)."""
        if avg_sentiment >= 0:
            return 0.0
        # Map from [0, -1.0] to [0.0, 1.0]
        return min(1.0, abs(avg_sentiment))

    def _score_volume_signal(self, count: int, baseline: float | None) -> float:
        """Score how elevated the volume is (0.0 to 1.0)."""
        if baseline is None or baseline <= 0:
            # Without baseline, use absolute count thresholds
            if count >= 50:
                return 1.0
            elif count >= 20:
                return 0.7
            elif count >= 10:
                return 0.4
            elif count >= 3:
                return 0.2
            return 0.0

        ratio = count / baseline
        if ratio >= self.volume_spike_multiplier * 2:
            return 1.0
        elif ratio >= self.volume_spike_multiplier:
            return 0.7
        elif ratio >= self.volume_spike_multiplier * 0.5:
            return 0.4
        elif ratio >= 1.5:
            return 0.2
        return 0.0

    def _find_crisis_keywords(self, mentions: list[dict]) -> list[str]:
        """Find crisis keywords present in the mentions."""
        found = set()
        for mention in mentions:
            content = (mention.get("content", "") or "").lower()
            for kw in self.crisis_keywords:
                if kw.lower() in content:
                    found.add(kw)
        return list(found)

    def _score_keyword_signal(self, keyword_count: int, mention_count: int) -> float:
        """Score based on crisis keyword density (0.0 to 1.0)."""
        if keyword_count == 0:
            return 0.0
        if mention_count == 0:
            return 0.0

        # Score based on number of unique crisis keywords found
        kw_density = keyword_count / max(mention_count, 1)
        kw_count_score = min(1.0, keyword_count / 5.0)  # 5+ unique keywords = max score
        return min(1.0, (kw_count_score + kw_density) / 2)

    def _determine_severity(self, composite: float, mention_count: int,
                            avg_sentiment: float) -> CrisisSeverity | None:
        """Determine crisis severity from composite score and raw values.

        Returns None if conditions don't meet any crisis threshold.
        """
        # Check from highest to lowest severity
        for severity in [CrisisSeverity.CRITICAL, CrisisSeverity.HIGH,
                         CrisisSeverity.MEDIUM, CrisisSeverity.LOW]:
            thresholds = SEVERITY_THRESHOLDS[severity]
            min_mentions = thresholds["min_mentions"]
            sent_lo, sent_hi = thresholds["sentiment_range"]

            if mention_count >= min_mentions and sent_lo <= avg_sentiment <= sent_hi:
                # Verify composite score meets minimum for this severity
                min_composite = {"low": 0.2, "medium": 0.35, "high": 0.55, "critical": 0.75}
                if composite >= min_composite.get(severity.value, 0.2):
                    return severity

        return None

    def _generate_title(self, severity: CrisisSeverity, keywords: list[str],
                        avg_sentiment: float) -> str:
        """Generate a crisis alert title."""
        kw_str = ", ".join(keywords[:3]) if keywords else "negative trend"
        return f"[{severity.value.upper()}] Brand crisis detected: {kw_str} (sentiment: {avg_sentiment:.2f})"

    def _generate_description(self, severity: CrisisSeverity, signals: dict,
                              mention_count: int, avg_sentiment: float) -> str:
        """Generate a detailed crisis description."""
        parts = [
            f"Crisis level: {severity.value.upper()}",
            f"Mentions analyzed: {mention_count}",
            f"Average sentiment: {avg_sentiment:.3f}",
            "",
            "Signal breakdown:",
        ]

        sent_data = signals.get("sentiment", {})
        parts.append(f"  - Sentiment signal: {sent_data.get('score', 0):.2f} (avg={sent_data.get('value', 0):.3f})")

        vol_data = signals.get("volume", {})
        baseline_str = f"baseline={vol_data.get('baseline', 'N/A')}" if vol_data.get('baseline') else "no baseline"
        parts.append(f"  - Volume signal: {vol_data.get('score', 0):.2f} (count={vol_data.get('count', 0)}, {baseline_str})")

        kw_data = signals.get("keywords", {})
        found = kw_data.get("found", [])
        parts.append(f"  - Keyword signal: {kw_data.get('score', 0):.2f} (found: {', '.join(found) if found else 'none'})")

        return "\n".join(parts)

    def _recommend_actions(self, severity: CrisisSeverity) -> list[str]:
        """Generate recommended actions based on crisis severity."""
        actions = {
            CrisisSeverity.LOW: [
                "Monitor situation for escalation",
                "Log incident for trend analysis",
            ],
            CrisisSeverity.MEDIUM: [
                "Notify social media team",
                "Prepare holding statement",
                "Monitor for escalation",
                "Review and categorize affected mentions",
            ],
            CrisisSeverity.HIGH: [
                "Immediately notify communications team",
                "Draft official response",
                "Identify and prioritize high-visibility mentions",
                "Prepare FAQ for support team",
                "Monitor competitor responses",
            ],
            CrisisSeverity.CRITICAL: [
                "Activate crisis response protocol",
                "Escalate to senior management immediately",
                "Draft and publish official statement",
                "Pause all scheduled social media content",
                "Prepare press release",
                "Coordinate with legal and PR teams",
                "Set up dedicated response queue",
            ],
        }
        return actions.get(severity, ["Monitor situation"])
