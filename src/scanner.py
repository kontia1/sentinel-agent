"""Multi-platform feed scanner for social media, RSS, news, and web mentions."""

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import aiohttp
import feedparser
from bs4 import BeautifulSoup

logger = logging.getLogger("sentinel.scanner")


@dataclass
class RawMention:
    """A raw mention scraped from a platform before processing."""
    platform: str
    content: str
    author: str = ""
    source_url: str = ""
    engagement_score: float = 0.0
    created_at: float | None = None
    raw_data: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()


class Scanner:
    """Multi-platform scanner that fetches content from various sources."""

    def __init__(self, config: dict, max_concurrent: int = 10):
        self.config = config
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.session: aiohttp.ClientSession | None = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={"User-Agent": "SentinelAgent/1.0 (Social Media Monitor)"}
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def scan_all(self, keywords: list[str]) -> list[RawMention]:
        """Scan all enabled platforms and return collected mentions."""
        tasks = []
        platforms = self.config.get("platforms", {})

        if platforms.get("twitter", {}).get("enabled"):
            tasks.append(self._scan_twitter(keywords))
        if platforms.get("reddit", {}).get("enabled"):
            tasks.append(self._scan_reddit(keywords))
        if platforms.get("rss", {}).get("enabled"):
            tasks.append(self._scan_rss(keywords))
        if platforms.get("news_api", {}).get("enabled"):
            tasks.append(self._scan_news_api(keywords))
        if platforms.get("web", {}).get("enabled"):
            tasks.append(self._scan_web(keywords))

        if not tasks:
            logger.warning("No platforms enabled for scanning")
            return []

        results = await asyncio.gather(*tasks, return_exceptions=True)
        mentions = []
        for result in results:
            if isinstance(result, Exception):
                logger.error("Scanner task failed: %s", result)
            elif isinstance(result, list):
                mentions.extend(result)

        logger.info("Scan complete: %d total mentions from %d platforms", len(mentions), len(tasks))
        return mentions

    async def _scan_twitter(self, keywords: list[str]) -> list[RawMention]:
        """Scan Twitter/X for mentions using the search API."""
        mentions = []
        bearer_token = self.config.get("platforms", {}).get("twitter", {}).get("bearer_token", "")
        if not bearer_token:
            bearer_token = self.config.get("env", {}).get("TWITTER_BEARER_TOKEN", "")
        if not bearer_token:
            logger.debug("Twitter: No bearer token configured, skipping")
            return mentions

        max_results = self.config.get("platforms", {}).get("twitter", {}).get("max_results", 50)
        min_engagement = self.config.get("platforms", {}).get("twitter", {}).get("min_engagement", 0)

        headers = {"Authorization": f"Bearer {bearer_token}"}

        for keyword in keywords:
            async with self.semaphore:
                try:
                    url = "https://api.twitter.com/2/tweets/search/recent"
                    params = {
                        "query": keyword,
                        "max_results": min(max_results, 100),
                        "tweet.fields": "created_at,author_id,public_metrics,text",
                    }
                    async with self.session.get(url, headers=headers, params=params) as resp:
                        if resp.status == 429:
                            logger.warning("Twitter: Rate limited, skipping keyword '%s'", keyword)
                            continue
                        if resp.status != 200:
                            logger.warning("Twitter: API error %d for '%s'", resp.status, keyword)
                            continue
                        data = await resp.json()
                        for tweet in data.get("data", []):
                            metrics = tweet.get("public_metrics", {})
                            engagement = (
                                metrics.get("like_count", 0)
                                + metrics.get("retweet_count", 0) * 2
                                + metrics.get("reply_count", 0)
                            )
                            if engagement < min_engagement:
                                continue
                            mentions.append(RawMention(
                                platform="twitter",
                                content=tweet.get("text", ""),
                                author=tweet.get("author_id", ""),
                                source_url=f"https://twitter.com/i/status/{tweet.get('id', '')}",
                                engagement_score=float(engagement),
                                raw_data=tweet,
                            ))
                except Exception as e:
                    logger.error("Twitter scan error for '%s': %s", keyword, e)
        return mentions

    async def _scan_reddit(self, keywords: list[str]) -> list[RawMention]:
        """Scan Reddit for mentions using the public JSON API."""
        mentions = []
        reddit_config = self.config.get("platforms", {}).get("reddit", {})
        subreddits = reddit_config.get("subreddits", ["all"])
        sort = reddit_config.get("sort", "new")
        max_results = reddit_config.get("max_results", 25)

        for subreddit in subreddits:
            async with self.semaphore:
                try:
                    url = f"https://www.reddit.com/r/{subreddit}/{sort}.json"
                    params = {"limit": max_results}
                    async with self.session.get(url, params=params) as resp:
                        if resp.status != 200:
                            logger.warning("Reddit: API error %d for r/%s", resp.status, subreddit)
                            continue
                        data = await resp.json()
                        for child in data.get("data", {}).get("children", []):
                            post = child.get("data", {})
                            title = post.get("title", "")
                            selftext = post.get("selftext", "")
                            content = f"{title} {selftext}".strip()

                            # Check if any keyword matches
                            if not any(kw.lower() in content.lower() for kw in keywords):
                                continue

                            engagement = (
                                post.get("score", 0)
                                + post.get("num_comments", 0)
                            )
                            mentions.append(RawMention(
                                platform="reddit",
                                content=content[:2000],
                                author=post.get("author", ""),
                                source_url=f"https://reddit.com{post.get('permalink', '')}",
                                engagement_score=float(engagement),
                                raw_data=post,
                            ))
                except Exception as e:
                    logger.error("Reddit scan error for r/%s: %s", subreddit, e)
        return mentions

    async def _scan_rss(self, keywords: list[str]) -> list[RawMention]:
        """Scan RSS feeds for mentions."""
        mentions = []
        feeds = self.config.get("platforms", {}).get("rss", {}).get("feeds", [])

        for feed_config in feeds:
            feed_url = feed_config.get("url", "")
            feed_name = feed_config.get("name", feed_url)
            async with self.semaphore:
                try:
                    async with self.session.get(feed_url) as resp:
                        if resp.status != 200:
                            logger.warning("RSS: Error %d for feed '%s'", resp.status, feed_name)
                            continue
                        content_text = await resp.text()
                        feed = feedparser.parse(content_text)
                        for entry in feed.entries[:50]:
                            title = entry.get("title", "")
                            summary = entry.get("summary", entry.get("description", ""))
                            # Strip HTML from summary
                            if summary:
                                summary = BeautifulSoup(summary, "html.parser").get_text(separator=" ")
                            content = f"{title} {summary}".strip()

                            if not any(kw.lower() in content.lower() for kw in keywords):
                                continue

                            published = None
                            if hasattr(entry, "published_parsed") and entry.published_parsed:
                                import calendar
                                published = calendar.timegm(entry.published_parsed)

                            mentions.append(RawMention(
                                platform="rss",
                                content=content[:2000],
                                author=entry.get("author", feed_name),
                                source_url=entry.get("link", ""),
                                engagement_score=0.0,
                                created_at=published,
                                raw_data={"feed": feed_name, "title": title},
                            ))
                except Exception as e:
                    logger.error("RSS scan error for '%s': %s", feed_name, e)
        return mentions

    async def _scan_news_api(self, keywords: list[str]) -> list[RawMention]:
        """Scan News API for mentions."""
        mentions = []
        news_config = self.config.get("platforms", {}).get("news_api", {})
        api_key = self.config.get("env", {}).get("NEWS_API_KEY", "")
        if not api_key:
            logger.debug("NewsAPI: No API key configured, skipping")
            return mentions

        language = news_config.get("language", "en")
        sort_by = news_config.get("sort_by", "publishedAt")
        max_results = news_config.get("max_results", 50)

        for keyword in keywords:
            async with self.semaphore:
                try:
                    url = "https://newsapi.org/v2/everything"
                    params = {
                        "q": keyword,
                        "language": language,
                        "sortBy": sort_by,
                        "pageSize": min(max_results, 100),
                        "apiKey": api_key,
                    }
                    async with self.session.get(url, params=params) as resp:
                        if resp.status != 200:
                            logger.warning("NewsAPI: Error %d for '%s'", resp.status, keyword)
                            continue
                        data = await resp.json()
                        for article in data.get("articles", []):
                            title = article.get("title", "") or ""
                            description = article.get("description", "") or ""
                            content = f"{title} {description}".strip()
                            mentions.append(RawMention(
                                platform="news",
                                content=content[:2000],
                                author=article.get("author", article.get("source", {}).get("name", "")),
                                source_url=article.get("url", ""),
                                raw_data=article,
                            ))
                except Exception as e:
                    logger.error("NewsAPI scan error for '%s': %s", keyword, e)
        return mentions

    async def _scan_web(self, keywords: list[str]) -> list[RawMention]:
        """Scan web for mentions using DuckDuckGo HTML search."""
        mentions = []
        web_config = self.config.get("platforms", {}).get("web", {})
        max_results = web_config.get("max_results", 20)

        for keyword in keywords:
            async with self.semaphore:
                try:
                    url = "https://html.duckduckgo.com/html/"
                    params = {"q": keyword}
                    async with self.session.get(url, params=params) as resp:
                        if resp.status != 200:
                            logger.warning("Web: DuckDuckGo error %d for '%s'", resp.status, keyword)
                            continue
                        html = await resp.text()
                        soup = BeautifulSoup(html, "html.parser")
                        results = soup.find_all("div", class_="result", limit=max_results)
                        for result_div in results:
                            title_el = result_div.find("a", class_="result__a")
                            snippet_el = result_div.find("a", class_="result__snippet")
                            if not title_el:
                                continue
                            title = title_el.get_text(strip=True)
                            snippet = snippet_el.get_text(strip=True) if snippet_el else ""
                            link = title_el.get("href", "")
                            mentions.append(RawMention(
                                platform="web",
                                content=f"{title} {snippet}".strip()[:2000],
                                source_url=link,
                                raw_data={"title": title, "snippet": snippet},
                            ))
                except Exception as e:
                    logger.error("Web scan error for '%s': %s", keyword, e)
        return mentions
