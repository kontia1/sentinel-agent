```
 ____            _   _            _             _
/ ___|  ___  ___| |_(_)_ __   ___| |_ ___  _ __(_)_ __   __ _
\___ \ / _ \/ __| __| | '_ \ / __| __/ _ \| '__| | '_ \ / _` |
 ___) |  __/ (__| |_| | | | | (__| || (_) | |  | | | | | (_| |
|____/ \___|\___|\__|_|_| |_|\___|\__\___/|_|  |_|_| |_|\__, |
                                                         |___/
    _                    _
   / \   __ _  ___ _ __ | |_ __ _ _ __   ___  ___  _   _ ___
  / _ \ / _` |/ _ \ '_ \| __/ _` | '_ \ / _ \/ _ \| | | / __|
 / ___ \ (_| |  __/ | | | || (_| | | | |  __/ (_) | |_| \__ \
/_/   \_\__, |\___|_| |_|\__\__,_|_| |_|\___|\___/ \__,_|___/
        |___/  Agent
```

# Sentinel Agent

An autonomous social media monitoring agent that tracks mentions, sentiment, and trends across platforms. Detects brand crises, viral content, and competitor moves. Auto-responds or escalates based on configurable rules.

## Workflow

```
Scan feeds -> Extract mentions -> Score sentiment -> Detect anomalies -> Trigger actions -> Report
```

## Features

- Multi-platform monitoring (Twitter/X, Reddit, RSS, News APIs, Web)
- LLM-powered sentiment analysis with aspect-level scoring
- Crisis detection with severity levels (low, medium, high, critical)
- Anomaly detection (sentiment shifts, volume spikes, viral content, competitor surges)
- Auto-response generation with human review queue
- Competitor tracking and comparison
- Trending topic detection within watchlists
- Configurable action rules (webhook, Slack, email, incident tickets)
- Token usage tracking per analysis cycle
- SQLite-backed history and reporting

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

```bash
cp .env.example .env
cp config.example.yaml config.yaml
# Edit .env with your API keys
# Edit config.yaml with your watchlists and rules
```

## Usage

```bash
# Start autonomous monitoring loop
python -m sentinel monitor --config config.yaml --interval 300

# Trigger an alert check manually
python -m sentinel alert --config config.yaml

# Generate a monitoring report
python -m sentinel report --config config.yaml --hours 24

# Manage watchlists
python -m sentinel watchlist --config config.yaml --action list
python -m sentinel watchlist --config config.yaml --action add --name "MyBrand" --keywords "mybrand,my-brand" --patterns "my\s*brand"
python -m sentinel watchlist --config config.yaml --action remove --name "MyBrand"

# View action history
python -m sentinel history --config config.yaml --limit 50
python -m sentinel history --config config.yaml --type alerts
python -m sentinel history --config config.yaml --type actions
```

## Project Structure

```
sentinel-agent/
  src/
    __init__.py            # Package init
    __main__.py            # CLI entry point
    agent.py               # Main autonomous monitoring loop
    scanner.py             # Multi-platform feed scanner
    mention_extractor.py   # Brand/person mention extraction
    sentiment_analyzer.py  # LLM-powered sentiment scoring
    anomaly_detector.py    # Anomaly detection engine
    crisis_detector.py     # Multi-signal crisis detection
    response_generator.py  # LLM response draft generation
    action_executor.py     # Rule-based action execution
    reporter.py            # Report generation
    database.py            # SQLite persistence layer
    config.py              # YAML + env var configuration
  config.example.yaml      # Example configuration
  .env.example             # Example environment variables
  requirements.txt         # Python dependencies
  pyproject.toml           # Project metadata
  README.md                # This file
```

## Configuration Reference

### config.example.yaml

The configuration file controls:

- `agent` - Scan interval, max mentions per cycle, concurrency
- `platforms` - Platform-specific settings (API endpoints, credentials)
- `watchlists` - Keywords and regex patterns to monitor
- `competitors` - Competitor brands to track
- `sentiment` - LLM model settings for sentiment analysis
- `crisis` - Crisis detection thresholds and keywords
- `anomaly` - Anomaly detection parameters
- `actions` - Rules for automated responses and alerts
- `reporting` - Report generation settings
- `database` - SQLite database path

### Environment Variables

- `OPENAI_API_KEY` - OpenAI API key (or compatible endpoint)
- `OPENAI_BASE_URL` - Custom OpenAI-compatible API base URL
- `SLACK_WEBHOOK_URL` - Slack webhook for alerts
- `TWITTER_BEARER_TOKEN` - Twitter/X API bearer token
- `REDDIT_CLIENT_ID` - Reddit API client ID
- `REDDIT_CLIENT_SECRET` - Reddit API client secret
- `NEWS_API_KEY` - News API key
- `SMTP_HOST` - SMTP server for email alerts
- `SMTP_PORT` - SMTP port
- `SMTP_USER` - SMTP username
- `SMTP_PASS` - SMTP password
- `ALERT_EMAIL_TO` - Recipient for email alerts

## Crisis Severity Levels

- **low** - Minor negative mention, single instance
- **medium** - Multiple negative mentions or moderate sentiment drop
- **high** - Significant negative trend with volume spike
- **critical** - Viral negative content, potential brand emergency

## License

MIT
