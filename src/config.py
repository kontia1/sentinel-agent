"""Configuration management with YAML files and environment variable overrides."""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from typing import Any


DEFAULT_CONFIG = {
    "agent": {
        "scan_interval": 300,
        "max_mentions_per_cycle": 100,
        "max_concurrent_requests": 10,
        "autonomous": True,
        "log_level": "INFO",
    },
    "platforms": {
        "twitter": {"enabled": False, "search_queries": [], "max_results": 50, "min_engagement": 0},
        "reddit": {"enabled": False, "subreddits": ["technology", "business", "news"], "sort": "new", "max_results": 25},
        "rss": {"enabled": True, "feeds": [], "refresh_interval": 600},
        "news_api": {"enabled": False, "language": "en", "sort_by": "publishedAt", "max_results": 50},
        "web": {"enabled": False, "search_engine": "duckduckgo", "max_results": 20},
    },
    "watchlists": [],
    "competitors": [],
    "sentiment": {
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "aspects": ["product", "service", "price", "quality", "support"],
        "max_tokens_per_cycle": 50000,
        "batch_size": 10,
    },
    "crisis": {
        "negative_threshold": -0.3,
        "volume_spike_multiplier": 3.0,
        "crisis_keywords": [
            "scandal", "lawsuit", "breach", "hack", "leak", "fraud",
            "recall", "outage", "down", "broken", "terrible", "worst", "boycott",
        ],
        "severity": {
            "low": {"min_mentions": 1, "sentiment_range": [-0.3, -0.1]},
            "medium": {"min_mentions": 5, "sentiment_range": [-0.6, -0.3]},
            "high": {"min_mentions": 15, "sentiment_range": [-0.9, -0.6]},
            "critical": {"min_mentions": 30, "sentiment_range": [-1.0, -0.9]},
        },
    },
    "anomaly": {
        "window_size": 20,
        "std_multiplier": 2.5,
        "min_data_points": 5,
        "viral_velocity_threshold": 100,
        "viral_time_window": 3600,
    },
    "actions": {
        "default": [{"type": "log", "enabled": True}],
        "rules": [],
        "response": {
            "tone": "professional",
            "max_length": 500,
            "require_approval": True,
        },
    },
    "reporting": {
        "default_period_hours": 24,
        "include_competitors": True,
        "top_mentions_count": 10,
        "include_crisis_timeline": True,
        "format": "markdown",
    },
    "database": {
        "path": "./data/sentinel.db",
        "retention_days": 90,
    },
}


class Config:
    """Loads and manages configuration from YAML file with env var overrides."""

    def __init__(self, config_path: str | None = None, env_path: str | None = None):
        # Load .env file
        env_file = env_path or ".env"
        if os.path.exists(env_file):
            load_dotenv(env_file)

        # Start with defaults
        self._data = self._deep_copy(DEFAULT_CONFIG)

        # Overlay YAML config
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                user_config = yaml.safe_load(f) or {}
            self._data = self._deep_merge(self._data, user_config)

        # Apply environment variable overrides
        self._apply_env_overrides()

    def _deep_copy(self, d: dict) -> dict:
        """Deep copy a nested dictionary."""
        result = {}
        for k, v in d.items():
            if isinstance(v, dict):
                result[k] = self._deep_copy(v)
            elif isinstance(v, list):
                result[k] = list(v)
            else:
                result[k] = v
        return result

    def _deep_merge(self, base: dict, override: dict) -> dict:
        """Deep merge override into base dictionary."""
        result = self._deep_copy(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _apply_env_overrides(self):
        """Apply environment variable overrides to configuration."""
        env_map = {
            "LLM_MODEL": ("sentiment", "model"),
            "DATABASE_PATH": ("database", "path"),
            "SCAN_INTERVAL": ("agent", "scan_interval"),
        }
        for env_var, config_path in env_map.items():
            value = os.environ.get(env_var)
            if value is not None:
                section = self._data
                for key in config_path[:-1]:
                    section = section[key]
                # Type coercion for numeric values
                final_key = config_path[-1]
                if isinstance(section.get(final_key), int):
                    try:
                        value = int(value)
                    except ValueError:
                        pass
                elif isinstance(section.get(final_key), float):
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                section[final_key] = value

    def get(self, *keys: str, default: Any = None) -> Any:
        """Get a nested config value by key path.

        Example: config.get("agent", "scan_interval")
        """
        current = self._data
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def get_env(self, key: str, default: str = "") -> str:
        """Get an environment variable with a default."""
        return os.environ.get(key, default)

    @property
    def data(self) -> dict:
        """Return full configuration dictionary."""
        return self._data

    # Convenience accessors for common settings

    @property
    def scan_interval(self) -> int:
        return self.get("agent", "scan_interval", default=300)

    @property
    def llm_model(self) -> str:
        return self.get("sentiment", "model", default="gpt-4o-mini")

    @property
    def openai_api_key(self) -> str:
        return self.get_env("OPENAI_API_KEY")

    @property
    def openai_base_url(self) -> str:
        return self.get_env("OPENAI_BASE_URL", "https://api.openai.com/v1")

    @property
    def db_path(self) -> str:
        return self.get("database", "path", default="./data/sentinel.db")

    @property
    def watchlists(self) -> list:
        return self.get("watchlists", default=[])

    @property
    def competitors(self) -> list:
        return self.get("competitors", default=[])

    @property
    def crisis_config(self) -> dict:
        return self.get("crisis", default={})

    @property
    def anomaly_config(self) -> dict:
        return self.get("anomaly", default={})

    @property
    def action_rules(self) -> list:
        return self.get("actions", "rules", default=[])

    @property
    def platforms(self) -> dict:
        return self.get("platforms", default={})

    @property
    def reporting_config(self) -> dict:
        return self.get("reporting", default={})

    def add_watchlist(self, name: str, keywords: list[str], patterns: list[str], category: str = "custom", priority: str = "medium"):
        """Add a new watchlist entry to the config."""
        entry = {
            "name": name,
            "description": f"User-added watchlist: {name}",
            "keywords": keywords,
            "patterns": patterns,
            "category": category,
            "priority": priority,
        }
        self._data.setdefault("watchlists", []).append(entry)

    def remove_watchlist(self, name: str) -> bool:
        """Remove a watchlist entry by name. Returns True if found and removed."""
        watchlists = self._data.get("watchlists", [])
        for i, wl in enumerate(watchlists):
            if wl.get("name") == name:
                watchlists.pop(i)
                return True
        return False

    def save(self, config_path: str):
        """Save current configuration to a YAML file."""
        Path(config_path).parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(self._data, f, default_flow_style=False, sort_keys=False)
