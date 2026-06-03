"""SQLite persistence layer for mentions, sentiment, alerts, and action logs."""

import aiosqlite
import json
import os
import time
from pathlib import Path
from typing import Any


class Database:
    """Async SQLite database for storing monitoring data."""

    def __init__(self, db_path: str = "./data/sentinel.db"):
        self.db_path = db_path
        self.db: aiosqlite.Connection | None = None

    async def connect(self):
        """Connect to the database and create tables."""
        Path(os.path.dirname(self.db_path) or ".").mkdir(parents=True, exist_ok=True)
        self.db = await aiosqlite.connect(self.db_path)
        await self.db.execute("PRAGMA journal_mode=WAL")
        await self.db.execute("PRAGMA foreign_keys=ON")
        await self._create_tables()

    async def close(self):
        """Close the database connection."""
        if self.db:
            await self.db.close()
            self.db = None

    async def _create_tables(self):
        """Create all required tables if they don't exist."""
        await self.db.executescript("""
            CREATE TABLE IF NOT EXISTS mentions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                source_url TEXT,
                author TEXT,
                content TEXT NOT NULL,
                raw_data TEXT,
                engagement_score REAL DEFAULT 0.0,
                created_at REAL NOT NULL,
                discovered_at REAL NOT NULL,
                matched_watchlist TEXT,
                matched_keywords TEXT
            );

            CREATE TABLE IF NOT EXISTS sentiment_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mention_id INTEGER,
                overall_score REAL NOT NULL,
                aspect_scores TEXT,
                confidence REAL DEFAULT 0.0,
                model_used TEXT,
                tokens_used INTEGER DEFAULT 0,
                analyzed_at REAL NOT NULL,
                FOREIGN KEY (mention_id) REFERENCES mentions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                severity TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                related_mentions TEXT,
                sentiment_data TEXT,
                acknowledged INTEGER DEFAULT 0,
                resolved INTEGER DEFAULT 0,
                created_at REAL NOT NULL,
                resolved_at REAL
            );

            CREATE TABLE IF NOT EXISTS action_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER,
                action_type TEXT NOT NULL,
                action_config TEXT,
                status TEXT DEFAULT 'pending',
                result TEXT,
                executed_at REAL NOT NULL,
                completed_at REAL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS response_drafts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER,
                mention_id INTEGER,
                response_text TEXT NOT NULL,
                tone TEXT,
                approved INTEGER DEFAULT 0,
                posted INTEGER DEFAULT 0,
                reviewed_by TEXT,
                created_at REAL NOT NULL,
                posted_at REAL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE SET NULL,
                FOREIGN KEY (mention_id) REFERENCES mentions(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS competitor_mentions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                competitor_name TEXT NOT NULL,
                platform TEXT NOT NULL,
                source_url TEXT,
                content TEXT NOT NULL,
                sentiment_score REAL,
                engagement_score REAL DEFAULT 0.0,
                discovered_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS token_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cycle_id TEXT,
                operation TEXT NOT NULL,
                model TEXT,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0,
                recorded_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_mentions_platform ON mentions(platform);
            CREATE INDEX IF NOT EXISTS idx_mentions_created ON mentions(created_at);
            CREATE INDEX IF NOT EXISTS idx_mentions_discovered ON mentions(discovered_at);
            CREATE INDEX IF NOT EXISTS idx_sentiment_mention ON sentiment_history(mention_id);
            CREATE INDEX IF NOT EXISTS idx_sentiment_analyzed ON sentiment_history(analyzed_at);
            CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
            CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at);
            CREATE INDEX IF NOT EXISTS idx_action_logs_alert ON action_logs(alert_id);
            CREATE INDEX IF NOT EXISTS idx_competitor_mentions ON competitor_mentions(competitor_name, discovered_at);
            CREATE INDEX IF NOT EXISTS idx_token_usage_cycle ON token_usage(cycle_id);
        """)
        await self.db.commit()

    # --- Mentions ---

    async def insert_mention(self, platform: str, content: str, author: str = "",
                             source_url: str = "", raw_data: dict | None = None,
                             engagement_score: float = 0.0, created_at: float | None = None,
                             matched_watchlist: str = "", matched_keywords: list[str] | None = None) -> int:
        """Insert a new mention and return its ID."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO mentions
               (platform, source_url, author, content, raw_data, engagement_score,
                created_at, discovered_at, matched_watchlist, matched_keywords)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (platform, source_url, author, content,
             json.dumps(raw_data) if raw_data else None,
             engagement_score, created_at or now, now,
             matched_watchlist, json.dumps(matched_keywords or []))
        )
        await self.db.commit()
        return cursor.lastrowid

    async def get_mentions(self, since: float | None = None, platform: str | None = None,
                           watchlist: str | None = None, limit: int = 100) -> list[dict]:
        """Query mentions with optional filters."""
        query = "SELECT * FROM mentions WHERE 1=1"
        params: list[Any] = []
        if since:
            query += " AND discovered_at >= ?"
            params.append(since)
        if platform:
            query += " AND platform = ?"
            params.append(platform)
        if watchlist:
            query += " AND matched_watchlist = ?"
            params.append(watchlist)
        query += " ORDER BY discovered_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    async def get_mention_count(self, since: float | None = None, platform: str | None = None) -> int:
        """Get count of mentions matching filters."""
        query = "SELECT COUNT(*) FROM mentions WHERE 1=1"
        params: list[Any] = []
        if since:
            query += " AND discovered_at >= ?"
            params.append(since)
        if platform:
            query += " AND platform = ?"
            params.append(platform)
        cursor = await self.db.execute(query, params)
        row = await cursor.fetchone()
        return row[0]

    # --- Sentiment ---

    async def insert_sentiment(self, mention_id: int, overall_score: float,
                               aspect_scores: dict | None = None, confidence: float = 0.0,
                               model_used: str = "", tokens_used: int = 0) -> int:
        """Insert a sentiment analysis result."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO sentiment_history
               (mention_id, overall_score, aspect_scores, confidence, model_used, tokens_used, analyzed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (mention_id, overall_score, json.dumps(aspect_scores or {}),
             confidence, model_used, tokens_used, now)
        )
        await self.db.commit()
        return cursor.lastrowid

    async def get_sentiment_history(self, since: float | None = None, limit: int = 100) -> list[dict]:
        """Get sentiment history with optional time filter."""
        query = """SELECT s.*, m.platform, m.content, m.author
                   FROM sentiment_history s
                   LEFT JOIN mentions m ON s.mention_id = m.id
                   WHERE 1=1"""
        params: list[Any] = []
        if since:
            query += " AND s.analyzed_at >= ?"
            params.append(since)
        query += " ORDER BY s.analyzed_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    async def get_average_sentiment(self, since: float | None = None, watchlist: str | None = None) -> float | None:
        """Get average sentiment score since a given time."""
        query = """SELECT AVG(s.overall_score)
                   FROM sentiment_history s
                   JOIN mentions m ON s.mention_id = m.id
                   WHERE 1=1"""
        params: list[Any] = []
        if since:
            query += " AND s.analyzed_at >= ?"
            params.append(since)
        if watchlist:
            query += " AND m.matched_watchlist = ?"
            params.append(watchlist)
        cursor = await self.db.execute(query, params)
        row = await cursor.fetchone()
        return row[0] if row and row[0] is not None else None

    # --- Alerts ---

    async def insert_alert(self, severity: str, alert_type: str, title: str,
                           description: str = "", related_mentions: list[int] | None = None,
                           sentiment_data: dict | None = None) -> int:
        """Insert a new alert."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO alerts
               (severity, alert_type, title, description, related_mentions, sentiment_data, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (severity, alert_type, title, description,
             json.dumps(related_mentions or []),
             json.dumps(sentiment_data or {}), now)
        )
        await self.db.commit()
        return cursor.lastrowid

    async def get_alerts(self, since: float | None = None, severity: str | None = None,
                         resolved: bool | None = None, limit: int = 50) -> list[dict]:
        """Query alerts with optional filters."""
        query = "SELECT * FROM alerts WHERE 1=1"
        params: list[Any] = []
        if since:
            query += " AND created_at >= ?"
            params.append(since)
        if severity:
            query += " AND severity = ?"
            params.append(severity)
        if resolved is not None:
            query += " AND resolved = ?"
            params.append(1 if resolved else 0)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    async def acknowledge_alert(self, alert_id: int):
        """Mark an alert as acknowledged."""
        await self.db.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
        await self.db.commit()

    async def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved."""
        now = time.time()
        await self.db.execute(
            "UPDATE alerts SET resolved = 1, resolved_at = ? WHERE id = ?", (now, alert_id)
        )
        await self.db.commit()

    # --- Action Logs ---

    async def insert_action_log(self, action_type: str, alert_id: int | None = None,
                                action_config: dict | None = None, status: str = "pending") -> int:
        """Log an executed action."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO action_logs (alert_id, action_type, action_config, status, executed_at)
               VALUES (?, ?, ?, ?, ?)""",
            (alert_id, action_type, json.dumps(action_config or {}), status, now)
        )
        await self.db.commit()
        return cursor.lastrowid

    async def update_action_log(self, log_id: int, status: str, result: str = ""):
        """Update action log status and result."""
        now = time.time()
        await self.db.execute(
            "UPDATE action_logs SET status = ?, result = ?, completed_at = ? WHERE id = ?",
            (status, result, now, log_id)
        )
        await self.db.commit()

    async def get_action_logs(self, alert_id: int | None = None, limit: int = 50) -> list[dict]:
        """Get action log history."""
        query = "SELECT * FROM action_logs WHERE 1=1"
        params: list[Any] = []
        if alert_id:
            query += " AND alert_id = ?"
            params.append(alert_id)
        query += " ORDER BY executed_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    # --- Response Drafts ---

    async def insert_response_draft(self, alert_id: int | None, mention_id: int | None,
                                    response_text: str, tone: str = "professional") -> int:
        """Insert a response draft for human review."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO response_drafts (alert_id, mention_id, response_text, tone, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (alert_id, mention_id, response_text, tone, now)
        )
        await self.db.commit()
        return cursor.lastrowid

    async def get_pending_drafts(self, limit: int = 20) -> list[dict]:
        """Get response drafts awaiting human approval."""
        cursor = await self.db.execute(
            "SELECT * FROM response_drafts WHERE approved = 0 AND posted = 0 ORDER BY created_at DESC LIMIT ?",
            (limit,)
        )
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    async def approve_draft(self, draft_id: int, reviewed_by: str = "manual"):
        """Approve a response draft."""
        await self.db.execute(
            "UPDATE response_drafts SET approved = 1, reviewed_by = ? WHERE id = ?",
            (reviewed_by, draft_id)
        )
        await self.db.commit()

    # --- Competitor Mentions ---

    async def insert_competitor_mention(self, competitor_name: str, platform: str,
                                        content: str, source_url: str = "",
                                        sentiment_score: float | None = None,
                                        engagement_score: float = 0.0) -> int:
        """Insert a competitor mention."""
        now = time.time()
        cursor = await self.db.execute(
            """INSERT INTO competitor_mentions
               (competitor_name, platform, source_url, content, sentiment_score, engagement_score, discovered_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (competitor_name, platform, source_url, content, sentiment_score, engagement_score, now)
        )
        await self.db.commit()
        return cursor.lastrowid

    async def get_competitor_mentions(self, competitor_name: str | None = None,
                                      since: float | None = None, limit: int = 50) -> list[dict]:
        """Get competitor mentions with optional filters."""
        query = "SELECT * FROM competitor_mentions WHERE 1=1"
        params: list[Any] = []
        if competitor_name:
            query += " AND competitor_name = ?"
            params.append(competitor_name)
        if since:
            query += " AND discovered_at >= ?"
            params.append(since)
        query += " ORDER BY discovered_at DESC LIMIT ?"
        params.append(limit)
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    async def get_competitor_sentiment_summary(self, since: float | None = None) -> list[dict]:
        """Get per-competitor sentiment summary."""
        query = """SELECT competitor_name,
                          COUNT(*) as mention_count,
                          AVG(sentiment_score) as avg_sentiment,
                          AVG(engagement_score) as avg_engagement
                   FROM competitor_mentions WHERE 1=1"""
        params: list[Any] = []
        if since:
            query += " AND discovered_at >= ?"
            params.append(since)
        query += " GROUP BY competitor_name ORDER BY mention_count DESC"
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        columns = [d[0] for d in cursor.description]
        return [self._row_to_dict(row, columns) for row in rows]

    # --- Token Usage ---

    async def insert_token_usage(self, cycle_id: str, operation: str, model: str,
                                 prompt_tokens: int, completion_tokens: int, total_tokens: int):
        """Record token usage for an analysis operation."""
        now = time.time()
        await self.db.execute(
            """INSERT INTO token_usage
               (cycle_id, operation, model, prompt_tokens, completion_tokens, total_tokens, recorded_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (cycle_id, operation, model, prompt_tokens, completion_tokens, total_tokens, now)
        )
        await self.db.commit()

    async def get_token_usage_summary(self, cycle_id: str | None = None,
                                      since: float | None = None) -> dict:
        """Get token usage summary."""
        query = """SELECT SUM(prompt_tokens) as total_prompt,
                          SUM(completion_tokens) as total_completion,
                          SUM(total_tokens) as grand_total,
                          COUNT(*) as operations
                   FROM token_usage WHERE 1=1"""
        params: list[Any] = []
        if cycle_id:
            query += " AND cycle_id = ?"
            params.append(cycle_id)
        if since:
            query += " AND recorded_at >= ?"
            params.append(since)
        cursor = await self.db.execute(query, params)
        row = await cursor.fetchone()
        columns = [d[0] for d in cursor.description]
        return self._row_to_dict(row, columns) if row else {}

    # --- Maintenance ---

    async def prune_old_data(self, retention_days: int = 90):
        """Delete data older than retention period."""
        cutoff = time.time() - (retention_days * 86400)
        await self.db.execute("DELETE FROM mentions WHERE discovered_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM sentiment_history WHERE analyzed_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM alerts WHERE created_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM action_logs WHERE executed_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM competitor_mentions WHERE discovered_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM token_usage WHERE recorded_at < ?", (cutoff,))
        await self.db.commit()

    @staticmethod
    def _row_to_dict(row, columns: list[str]) -> dict:
        """Convert a database row tuple to a dictionary."""
        if row is None:
            return {}
        return {columns[i]: row[i] for i in range(len(columns))}
