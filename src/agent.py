"""Main autonomous monitoring loop: scan -> analyze -> detect -> act -> report on configurable interval."""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone

from .config import Config
from .database import Database
from .scanner import Scanner, RawMention
from .mention_extractor import MentionExtractor
from .sentiment_analyzer import SentimentAnalyzer
from .anomaly_detector import AnomalyDetector, AnomalyType
from .crisis_detector import CrisisDetector
from .response_generator import ResponseGenerator
from .action_executor import ActionExecutor
from .reporter import Reporter

logger = logging.getLogger("sentinel.agent")


class SentinelAgent:
    """Autonomous monitoring agent that runs the full pipeline continuously.

    Workflow: Scan feeds -> Extract mentions -> Score sentiment -> Detect anomalies
              -> Trigger actions -> Report
    """

    def __init__(self, config: Config):
        self.config = config
        self.running = False
        self.cycle_count = 0

        # Initialize components
        self.db = Database(db_path=config.db_path)
        self.mention_extractor = MentionExtractor(
            watchlists=config.watchlists,
            competitors=config.competitors,
        )
        self.sentiment_analyzer = SentimentAnalyzer(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.llm_model,
            temperature=config.get("sentiment", "temperature", default=0.1),
            aspects=config.get("sentiment", "aspects"),
            batch_size=config.get("sentiment", "batch_size", default=10),
            max_tokens_per_cycle=config.get("sentiment", "max_tokens_per_cycle", default=50000),
        )
        self.anomaly_detector = AnomalyDetector(config=config.anomaly_config)
        self.crisis_detector = CrisisDetector(config=config.crisis_config)
        self.response_generator = ResponseGenerator(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.llm_model,
            temperature=config.get("actions", "response", "temperature", default=0.7) or 0.7,
            default_tone=config.get("actions", "response", "tone", default="professional"),
            max_length=config.get("actions", "response", "max_length", default=500),
        )
        self.action_executor = ActionExecutor(
            config=config.data,
            env={
                "SLACK_WEBHOOK_URL": config.get_env("SLACK_WEBHOOK_URL"),
                "SMTP_HOST": config.get_env("SMTP_HOST"),
                "SMTP_PORT": config.get_env("SMTP_PORT"),
                "SMTP_USER": config.get_env("SMTP_USER"),
                "SMTP_PASS": config.get_env("SMTP_PASS"),
                "ALERT_EMAIL_TO": config.get_env("ALERT_EMAIL_TO"),
                "NEWS_API_KEY": config.get_env("NEWS_API_KEY"),
                "TWITTER_BEARER_TOKEN": config.get_env("TWITTER_BEARER_TOKEN"),
            },
        )
        self.reporter = Reporter(config=config.data)

        # Tracking
        self._mention_volume_history: list[int] = []
        self._sentiment_history: list[dict] = []

    async def start(self, single_cycle: bool = False):
        """Start the autonomous monitoring loop.

        Args:
            single_cycle: If True, run one cycle and exit. If False, loop continuously.
        """
        self.running = True
        await self.db.connect()
        logger.info("Sentinel Agent starting (single_cycle=%s)", single_cycle)

        try:
            if single_cycle:
                await self._run_cycle()
            else:
                while self.running:
                    await self._run_cycle()
                    interval = self.config.scan_interval
                    logger.info("Cycle %d complete. Next scan in %d seconds.", self.cycle_count, interval)
                    await asyncio.sleep(interval)
        except KeyboardInterrupt:
            logger.info("Agent interrupted by user")
        finally:
            self.running = False
            await self.db.close()
            logger.info("Sentinel Agent stopped after %d cycles", self.cycle_count)

    async def stop(self):
        """Signal the agent to stop after the current cycle."""
        self.running = False
        logger.info("Stop signal received")

    async def _run_cycle(self):
        """Execute one complete monitoring cycle."""
        cycle_id = str(uuid.uuid4())[:8]
        cycle_start = time.time()
        self.cycle_count += 1
        self.sentiment_analyzer.start_new_cycle()

        logger.info("=" * 60)
        logger.info("CYCLE %d STARTING (id=%s)", self.cycle_count, cycle_id)
        logger.info("=" * 60)

        try:
            # Step 1: Scan feeds
            logger.info("[1/6] Scanning feeds...")
            all_keywords = self.mention_extractor.get_all_keywords()
            if not all_keywords:
                logger.warning("No watchlist keywords configured - skipping scan")
                return

            async with Scanner(
                config=self.config.data,
                max_concurrent=self.config.get("agent", "max_concurrent_requests", default=10),
            ) as scanner:
                raw_mentions = await scanner.scan_all(all_keywords)
            logger.info("  Found %d raw mentions", len(raw_mentions))

            # Step 2: Extract mentions
            logger.info("[2/6] Extracting mentions...")
            processed = await self._process_mentions(raw_mentions)
            logger.info("  Processed %d mentions, %d matched watchlists", len(raw_mentions), processed["matched"])

            # Step 3: Score sentiment
            logger.info("[3/6] Scoring sentiment...")
            sentiment_count = await self._analyze_sentiment()
            logger.info("  Analyzed %d mentions for sentiment", sentiment_count)

            # Step 4: Detect anomalies and crises
            logger.info("[4/6] Detecting anomalies...")
            anomalies = await self._detect_anomalies()
            logger.info("  Detected %d anomalies", len(anomalies))

            # Step 5: Trigger actions
            logger.info("[5/6] Processing actions...")
            action_count = await self._execute_actions(anomalies)
            logger.info("  Executed %d actions", action_count)

            # Step 6: Report
            logger.info("[6/6] Cycle summary:")
            usage = self.sentiment_analyzer.get_cycle_usage()
            logger.info("  Token usage: %d / %d (%.1f%%)",
                        usage["tokens_used"], usage["token_budget"], usage["utilization"])

            # Record token usage to DB
            await self.db.insert_token_usage(
                cycle_id=cycle_id,
                operation="full_cycle",
                model=self.config.llm_model,
                prompt_tokens=0,  # Aggregate - we track total only
                completion_tokens=0,
                total_tokens=usage["tokens_used"],
            )

            cycle_duration = time.time() - cycle_start
            logger.info("  Cycle duration: %.1f seconds", cycle_duration)

        except Exception as e:
            logger.error("Cycle %d failed: %s", self.cycle_count, e, exc_info=True)

    async def _process_mentions(self, raw_mentions: list[RawMention]) -> dict:
        """Process raw mentions: extract matches, store in DB, track competitors.

        Returns:
            Dict with processing statistics.
        """
        matched = 0
        competitor_matched = 0
        max_per_cycle = self.config.get("agent", "max_mentions_per_cycle", default=100)

        for mention in raw_mentions[:max_per_cycle]:
            # Check against watchlists
            matches = self.mention_extractor.extract_mentions(mention.content)

            # Check against competitors
            comp_matches = self.mention_extractor.extract_competitor_mentions(mention.content)

            if matches:
                matched += 1
                # Store with the highest-priority watchlist match
                primary = max(matches, key=lambda m: m.relevance_score)
                await self.db.insert_mention(
                    platform=mention.platform,
                    content=mention.content,
                    author=mention.author,
                    source_url=mention.source_url,
                    raw_data=mention.raw_data,
                    engagement_score=mention.engagement_score,
                    created_at=mention.created_at,
                    matched_watchlist=primary.watchlist_name,
                    matched_keywords=primary.matched_keywords,
                )
            elif comp_matches:
                # Store as competitor mention
                for comp in comp_matches:
                    competitor_matched += 1
                    await self.db.insert_competitor_mention(
                        competitor_name=comp["competitor_name"],
                        platform=mention.platform,
                        content=mention.content,
                        source_url=mention.source_url,
                        engagement_score=mention.engagement_score,
                    )

        return {"matched": matched, "competitors": competitor_matched}

    async def _analyze_sentiment(self) -> int:
        """Analyze sentiment for newly added mentions that haven't been scored yet."""
        # Get recent mentions without sentiment scores
        recent_mentions = await self.db.get_mentions(
            since=time.time() - 3600,  # Last hour
            limit=self.config.get("sentiment", "batch_size", default=10),
        )

        # Filter out already-analyzed mentions
        recent_sentiment = await self.db.get_sentiment_history(since=time.time() - 3600, limit=200)
        analyzed_ids = {s.get("mention_id") for s in recent_sentiment}
        unanalyzed = [m for m in recent_mentions if m.get("id") not in analyzed_ids]

        if not unanalyzed:
            return 0

        # Batch analyze
        texts = [m.get("content", "") for m in unanalyzed]
        results = await self.sentiment_analyzer.analyze_batch(texts)

        for mention, result in zip(unanalyzed, results):
            await self.db.insert_sentiment(
                mention_id=mention["id"],
                overall_score=result.overall_score,
                aspect_scores=result.aspect_scores,
                confidence=result.confidence,
                model_used=self.config.llm_model,
                tokens_used=result.tokens_used,
            )

            # Track for anomaly detection
            self._sentiment_history.append({
                "overall_score": result.overall_score,
                "analyzed_at": time.time(),
            })

        return len(results)

    async def _detect_anomalies(self) -> list[dict]:
        """Run all anomaly and crisis detection."""
        detected = []

        # Get recent data for detection
        recent_mentions = await self.db.get_mentions(since=time.time() - 7200, limit=500)
        recent_sentiment = await self.db.get_sentiment_history(since=time.time() - 7200, limit=500)

        # Track mention volume
        current_count = len(recent_mentions)
        self._mention_volume_history.append(current_count)

        # Sentiment shift detection
        if len(recent_sentiment) >= 5:
            anomaly = self.anomaly_detector.detect_sentiment_shift(recent_sentiment)
            if anomaly:
                detected.append({
                    "type": anomaly.anomaly_type.value,
                    "severity": anomaly.severity,
                    "description": anomaly.description,
                    "metadata": anomaly.metadata,
                })

        # Volume spike detection
        if len(self._mention_volume_history) >= 5:
            anomaly = self.anomaly_detector.detect_volume_spike(self._mention_volume_history)
            if anomaly:
                detected.append({
                    "type": anomaly.anomaly_type.value,
                    "severity": anomaly.severity,
                    "description": anomaly.description,
                    "metadata": anomaly.metadata,
                })

        # Viral content detection
        viral = self.anomaly_detector.detect_viral_content(recent_mentions)
        for v in viral:
            detected.append({
                "type": v.anomaly_type.value,
                "severity": v.severity,
                "description": v.description,
                "metadata": v.metadata,
            })

        # Competitor surge detection
        comp_mentions = await self.db.get_competitor_mentions(since=time.time() - 7200, limit=500)
        comp_baseline = await self.db.get_competitor_mentions(
            since=time.time() - 86400 * 7, limit=2000
        )
        comp_anomalies = self.anomaly_detector.detect_competitor_surge(comp_mentions, comp_baseline)
        for ca in comp_anomalies:
            detected.append({
                "type": ca.anomaly_type.value,
                "severity": ca.severity,
                "description": ca.description,
                "metadata": ca.metadata,
            })

        # Crisis detection
        sentiment_scores = [s.get("overall_score", 0.0) for s in recent_sentiment]
        mention_dicts = [{"content": m.get("content", ""), "engagement_score": m.get("engagement_score", 0)}
                         for m in recent_mentions]
        mention_ids = [m.get("id", 0) for m in recent_mentions]

        # Calculate volume baseline
        vol_baseline = None
        if len(self._mention_volume_history) > 2:
            vol_baseline = sum(self._mention_volume_history[:-1]) / len(self._mention_volume_history[:-1])

        crisis = self.crisis_detector.evaluate(
            mentions=mention_dicts,
            sentiment_scores=sentiment_scores,
            mention_ids=mention_ids,
            volume_baseline=vol_baseline,
        )
        if crisis:
            detected.append({
                "type": "crisis",
                "severity": crisis.severity.value,
                "title": crisis.title,
                "description": crisis.description,
                "crisis_keywords": crisis.crisis_keywords_found,
                "mention_count": crisis.mention_count,
                "avg_sentiment": crisis.avg_sentiment,
                "recommended_actions": crisis.recommended_actions,
                "mention_ids": crisis.related_mention_ids,
            })

        return detected

    async def _execute_actions(self, anomalies: list[dict]) -> int:
        """Execute actions for all detected anomalies and crises."""
        action_count = 0

        async with ActionExecutor(
            config=self.config.data,
            env={
                "SLACK_WEBHOOK_URL": self.config.get_env("SLACK_WEBHOOK_URL"),
                "SMTP_HOST": self.config.get_env("SMTP_HOST"),
                "SMTP_PORT": self.config.get_env("SMTP_PORT"),
                "SMTP_USER": self.config.get_env("SMTP_USER"),
                "SMTP_PASS": self.config.get_env("SMTP_PASS"),
                "ALERT_EMAIL_TO": self.config.get_env("ALERT_EMAIL_TO"),
            },
        ) as executor:
            for anomaly in anomalies:
                severity = anomaly.get("severity", "low")
                anomaly_type = anomaly.get("type", "unknown")

                # Create alert in DB
                alert_id = await self.db.insert_alert(
                    severity=severity,
                    alert_type=anomaly_type,
                    title=anomaly.get("title", anomaly.get("description", "Anomaly detected")),
                    description=anomaly.get("description", ""),
                    related_mentions=anomaly.get("mention_ids", []),
                    sentiment_data={"avg_sentiment": anomaly.get("avg_sentiment")},
                )

                alert_data = {
                    "id": alert_id,
                    "severity": severity,
                    "alert_type": anomaly_type,
                    "title": anomaly.get("title", anomaly.get("description", "")),
                    "description": anomaly.get("description", ""),
                    "mention_count": anomaly.get("mention_count", 0),
                    "avg_sentiment": anomaly.get("avg_sentiment", 0),
                    "crisis_keywords_found": anomaly.get("crisis_keywords", []),
                    "recommended_actions": anomaly.get("recommended_actions", []),
                }

                # Execute configured actions
                results = await executor.execute_actions(alert_data, db=self.db)
                action_count += len(results)

                # If draft_response was requested, generate it
                for result in results:
                    if result.get("action_type") == "draft_response" and result.get("status") == "pending":
                        await self._generate_response_draft(anomaly, alert_id)

        return action_count

    async def _generate_response_draft(self, anomaly: dict, alert_id: int):
        """Generate a response draft for an alert."""
        description = anomaly.get("description", "")
        severity = anomaly.get("severity", "low")
        crisis_keywords = anomaly.get("crisis_keywords", [])

        # Determine scenario
        if anomaly.get("type") == "crisis" or severity in ("high", "critical"):
            scenario = "acknowledge_issue"
            if crisis_keywords:
                kw_str = ", ".join(crisis_keywords[:3])
                context = f"Crisis keywords detected: {kw_str}. Severity: {severity}"
            else:
                context = f"Crisis detected. Severity: {severity}"
        else:
            scenario = "general_response"
            context = f"Alert type: {anomaly.get('type', 'unknown')}"

        draft = await self.response_generator.generate_response(
            content=description,
            scenario=scenario,
            context=context,
            platform="multi",
        )

        await self.db.insert_response_draft(
            alert_id=alert_id,
            mention_id=None,
            response_text=draft.response_text,
            tone=draft.tone,
        )
        logger.info("Response draft generated for alert %d (tokens: %d)", alert_id, draft.tokens_used)

    async def run_report(self, hours: int | None = None) -> str:
        """Generate a monitoring report (for CLI report subcommand).

        Args:
            hours: Report period in hours.

        Returns:
            Formatted report string.
        """
        await self.db.connect()
        try:
            return await self.reporter.generate_report(self.db, hours=hours)
        finally:
            await self.db.close()

    async def run_alert_check(self) -> list[dict]:
        """Run a single anomaly/crisis detection pass (for CLI alert subcommand).

        Returns:
            List of detected anomalies.
        """
        await self.db.connect()
        try:
            return await self._detect_anomalies()
        finally:
            await self.db.close()
