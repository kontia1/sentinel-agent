"""Execute automated actions based on configurable rules: alerts, webhooks, responses, tickets."""

import json
import logging
import smtplib
import time
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import aiohttp

logger = logging.getLogger("sentinel.actions")


class ActionExecutor:
    """Executes actions based on alert severity and configured rules.

    Supported action types:
    - log: Log to application logger
    - slack: Send to Slack webhook
    - webhook: POST to generic webhook URL
    - email: Send email alert via SMTP
    - draft_response: Generate response draft for human review
    - incident_ticket: Create incident ticket (logs to DB)
    - escalate: Flag for human escalation
    """

    def __init__(self, config: dict, env: dict | None = None):
        self.action_rules = config.get("actions", {}).get("rules", [])
        self.default_actions = config.get("actions", {}).get("default", [{"type": "log", "enabled": True}])
        self.response_config = config.get("actions", {}).get("response", {})
        self.env = env or {}
        self.session: aiohttp.ClientSession | None = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15)
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def execute_actions(self, alert: dict, db=None) -> list[dict]:
        """Execute all configured actions for an alert based on its severity.

        Args:
            alert: Alert dict with severity, title, description, etc.
            db: Database instance for logging actions.

        Returns:
            List of action result dicts.
        """
        severity = alert.get("severity", "low")
        matched_rules = self._match_rules(severity)
        actions_to_run = matched_rules if matched_rules else self.default_actions

        results = []
        for action_config in actions_to_run:
            if not action_config.get("enabled", True):
                continue

            action_type = action_config.get("type", "log")
            action_cfg = action_config.get("config", {})

            # Log the action attempt
            log_id = None
            if db:
                log_id = await db.insert_action_log(
                    action_type=action_type,
                    alert_id=alert.get("id"),
                    action_config=action_cfg,
                    status="executing",
                )

            result = await self._execute_single(action_type, alert, action_cfg)
            result["action_type"] = action_type
            result["log_id"] = log_id
            results.append(result)

            # Update log with result
            if db and log_id:
                await db.update_action_log(
                    log_id, status=result.get("status", "unknown"),
                    result=result.get("message", ""),
                )

        return results

    def _match_rules(self, severity: str) -> list[dict]:
        """Find action rules matching the given severity level."""
        for rule in self.action_rules:
            if rule.get("severity") == severity:
                return rule.get("actions", [])
        return []

    async def _execute_single(self, action_type: str, alert: dict, config: dict) -> dict:
        """Execute a single action."""
        handlers = {
            "log": self._action_log,
            "slack": self._action_slack,
            "webhook": self._action_webhook,
            "email": self._action_email,
            "draft_response": self._action_draft_response,
            "incident_ticket": self._action_incident_ticket,
            "escalate": self._action_escalate,
        }

        handler = handlers.get(action_type)
        if not handler:
            logger.warning("Unknown action type: %s", action_type)
            return {"status": "skipped", "message": f"Unknown action type: {action_type}"}

        try:
            return await handler(alert, config)
        except Exception as e:
            logger.error("Action '%s' failed: %s", action_type, e)
            return {"status": "error", "message": str(e)}

    async def _action_log(self, alert: dict, config: dict) -> dict:
        """Log the alert to the application logger."""
        severity = alert.get("severity", "unknown").upper()
        title = alert.get("title", "Untitled alert")
        description = alert.get("description", "")
        logger.warning(
            "\n%s ALERT %s\n  Title: %s\n  Description: %s\n",
            "=" * 20, "=" * 20, title, description
        )
        return {"status": "success", "message": "Logged to application logger"}

    async def _action_slack(self, alert: dict, config: dict) -> dict:
        """Send alert to Slack via webhook."""
        webhook_url = config.get("url") or self.env.get("SLACK_WEBHOOK_URL", "")
        if not webhook_url:
            return {"status": "skipped", "message": "No Slack webhook URL configured"}

        severity = alert.get("severity", "unknown")
        color_map = {"low": "#36a64f", "medium": "#ff9900", "high": "#ff6600", "critical": "#ff0000"}

        payload = {
            "attachments": [{
                "color": color_map.get(severity, "#999999"),
                "title": alert.get("title", "Sentinel Alert"),
                "text": alert.get("description", ""),
                "fields": [
                    {"title": "Severity", "value": severity.upper(), "short": True},
                    {"title": "Type", "value": alert.get("alert_type", "unknown"), "short": True},
                    {"title": "Mentions", "value": str(alert.get("mention_count", 0)), "short": True},
                    {"title": "Avg Sentiment", "value": f"{alert.get('avg_sentiment', 0):.3f}", "short": True},
                ],
                "footer": "Sentinel Agent",
                "ts": int(time.time()),
            }]
        }

        channel = config.get("channel", "")
        if channel:
            payload["channel"] = channel

        async with self.session.post(webhook_url, json=payload) as resp:
            if resp.status == 200:
                return {"status": "success", "message": "Slack notification sent"}
            else:
                body = await resp.text()
                return {"status": "error", "message": f"Slack API error {resp.status}: {body}"}

    async def _action_webhook(self, alert: dict, config: dict) -> dict:
        """POST alert to a generic webhook URL."""
        url = config.get("url", "")
        if not url:
            return {"status": "skipped", "message": "No webhook URL configured"}

        headers = config.get("headers", {"Content-Type": "application/json"})
        payload = {
            "event": "sentinel_alert",
            "severity": alert.get("severity"),
            "title": alert.get("title"),
            "description": alert.get("description"),
            "alert_type": alert.get("alert_type"),
            "signals": alert.get("signals", {}),
            "timestamp": time.time(),
        }

        async with self.session.post(url, json=payload, headers=headers) as resp:
            if 200 <= resp.status < 300:
                return {"status": "success", "message": f"Webhook delivered ({resp.status})"}
            else:
                return {"status": "error", "message": f"Webhook error {resp.status}"}

    async def _action_email(self, alert: dict, config: dict) -> dict:
        """Send alert via email using SMTP."""
        smtp_host = self.env.get("SMTP_HOST", "")
        smtp_port = int(self.env.get("SMTP_PORT", "587"))
        smtp_user = self.env.get("SMTP_USER", "")
        smtp_pass = self.env.get("SMTP_PASS", "")
        to_email = self.env.get("ALERT_EMAIL_TO", "")
        subject_prefix = config.get("subject_prefix", "[SENTINEL]")

        if not all([smtp_host, smtp_user, smtp_pass, to_email]):
            return {"status": "skipped", "message": "SMTP not fully configured"}

        subject = f"{subject_prefix} {alert.get('title', 'Sentinel Alert')}"
        body = self._format_email_body(alert)

        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = smtp_user
            msg["To"] = to_email
            msg.attach(MIMEText(body, "plain"))

            # Send in a thread to avoid blocking the event loop
            import asyncio
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._send_smtp, smtp_host, smtp_port,
                                       smtp_user, smtp_pass, to_email, msg)
            return {"status": "success", "message": f"Email sent to {to_email}"}
        except Exception as e:
            return {"status": "error", "message": f"Email send failed: {e}"}

    def _send_smtp(self, host, port, user, password, to_email, msg):
        """Send email via SMTP (blocking, called in executor)."""
        with smtplib.SMTP(host, port) as server:
            server.starttls()
            server.login(user, password)
            server.sendmail(user, [to_email], msg.as_string())

    def _format_email_body(self, alert: dict) -> str:
        """Format alert data into an email body."""
        lines = [
            f"SENTINEL ALERT - {alert.get('severity', 'unknown').upper()}",
            "=" * 50,
            "",
            f"Title: {alert.get('title', 'N/A')}",
            f"Severity: {alert.get('severity', 'N/A')}",
            f"Type: {alert.get('alert_type', 'N/A')}",
            f"Time: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
            "",
            "Description:",
            alert.get("description", "No description"),
            "",
        ]

        keywords = alert.get("crisis_keywords_found", [])
        if keywords:
            lines.append(f"Crisis Keywords Found: {', '.join(keywords)}")
            lines.append("")

        actions = alert.get("recommended_actions", [])
        if actions:
            lines.append("Recommended Actions:")
            for i, action in enumerate(actions, 1):
                lines.append(f"  {i}. {action}")
            lines.append("")

        lines.append("---")
        lines.append("Sentinel Agent - Automated Alert")
        return "\n".join(lines)

    async def _action_draft_response(self, alert: dict, config: dict) -> dict:
        """Flag that a response draft should be created (actual generation handled separately)."""
        require_approval = config.get("require_approval", True)
        return {
            "status": "pending",
            "message": f"Response draft queued for {'human approval' if require_approval else 'auto-post'}",
            "require_approval": require_approval,
        }

    async def _action_incident_ticket(self, alert: dict, config: dict) -> dict:
        """Create an incident ticket (logs to database as structured record)."""
        priority = config.get("priority", "normal")
        ticket = {
            "type": "incident_ticket",
            "priority": priority,
            "title": alert.get("title", ""),
            "description": alert.get("description", ""),
            "severity": alert.get("severity", ""),
            "created_at": time.time(),
        }
        logger.info("Incident ticket created: %s (priority=%s)", ticket["title"], priority)
        return {"status": "success", "message": f"Incident ticket created (priority: {priority})", "ticket": ticket}

    async def _action_escalate(self, alert: dict, config: dict) -> dict:
        """Flag the alert for human escalation."""
        escalate_to = config.get("escalate_to", "team-lead")
        logger.warning("ESCALATION REQUIRED [%s]: Alert '%s' escalated to %s",
                       alert.get("severity", "unknown").upper(),
                       alert.get("title", ""),
                       escalate_to)
        return {
            "status": "success",
            "message": f"Escalated to {escalate_to}",
            "escalate_to": escalate_to,
        }
