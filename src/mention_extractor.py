"""Extract brand, product, and person mentions from content using configurable watchlists."""

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger("sentinel.mention_extractor")


@dataclass
class MentionMatch:
    """Result of matching content against a watchlist."""
    watchlist_name: str
    category: str
    priority: str
    matched_keywords: list[str]
    matched_patterns: list[str]
    content_snippet: str
    relevance_score: float  # 0.0 to 1.0 based on match density


class MentionExtractor:
    """Extract and classify mentions from raw content using watchlists."""

    def __init__(self, watchlists: list[dict], competitors: list[dict] | None = None):
        self.watchlists = watchlists
        self.competitors = competitors or []
        self._compiled_patterns: dict[str, list[re.Pattern]] = {}
        self._compile_patterns()

    def _compile_patterns(self):
        """Pre-compile regex patterns for all watchlists."""
        for wl in self.watchlists:
            name = wl.get("name", "")
            patterns = []
            for pat in wl.get("patterns", []):
                try:
                    patterns.append(re.compile(pat, re.IGNORECASE))
                except re.error as e:
                    logger.error("Invalid regex pattern '%s' in watchlist '%s': %s", pat, name, e)
            self._compiled_patterns[name] = patterns

        # Compile competitor patterns too
        for comp in self.competitors:
            name = f"competitor:{comp.get('name', '')}"
            patterns = []
            for pat in comp.get("patterns", []):
                try:
                    patterns.append(re.compile(pat, re.IGNORECASE))
                except re.error as e:
                    logger.error("Invalid regex pattern '%s' for competitor '%s': %s", pat, name, e)
            self._compiled_patterns[name] = patterns

    def extract_mentions(self, content: str) -> list[MentionMatch]:
        """Match content against all watchlists and return matching entries.

        Args:
            content: The text content to analyze.

        Returns:
            List of MentionMatch objects for each watchlist that matched.
        """
        if not content:
            return []

        content_lower = content.lower()
        matches = []
        content_length = max(len(content.split()), 1)

        for wl in self.watchlists:
            name = wl.get("name", "")
            keywords = wl.get("keywords", [])
            patterns = self._compiled_patterns.get(name, [])
            category = wl.get("category", "general")
            priority = wl.get("priority", "medium")

            matched_kw = []
            matched_pat = []

            # Check keyword matches
            for kw in keywords:
                if kw.lower() in content_lower:
                    matched_kw.append(kw)

            # Check regex pattern matches
            for pat in patterns:
                if pat.search(content):
                    matched_pat.append(pat.pattern)

            # Only include if at least one match
            if matched_kw or matched_pat:
                # Calculate relevance score based on match density
                total_matches = len(matched_kw) + len(matched_pat)
                relevance = min(1.0, total_matches / max(len(keywords) + len(patterns), 1))
                # Boost relevance for longer content matches
                match_words = sum(content_lower.count(kw.lower()) for kw in matched_kw)
                density = min(1.0, match_words / content_length)
                relevance = (relevance + density) / 2

                # Extract snippet around first match
                snippet = self._extract_snippet(content, matched_kw)

                matches.append(MentionMatch(
                    watchlist_name=name,
                    category=category,
                    priority=priority,
                    matched_keywords=matched_kw,
                    matched_patterns=matched_pat,
                    content_snippet=snippet,
                    relevance_score=round(relevance, 3),
                ))

        return matches

    def extract_competitor_mentions(self, content: str) -> list[dict]:
        """Check if content mentions any tracked competitors.

        Args:
            content: The text content to analyze.

        Returns:
            List of dicts with competitor info and matched terms.
        """
        if not content:
            return []

        content_lower = content.lower()
        results = []

        for comp in self.competitors:
            comp_name = comp.get("name", "")
            keywords = comp.get("keywords", [])
            pattern_key = f"competitor:{comp_name}"
            patterns = self._compiled_patterns.get(pattern_key, [])

            matched_kw = [kw for kw in keywords if kw.lower() in content_lower]
            matched_pat = [pat.pattern for pat in patterns if pat.search(content)]

            if matched_kw or matched_pat:
                results.append({
                    "competitor_name": comp_name,
                    "matched_keywords": matched_kw,
                    "matched_patterns": matched_pat,
                })

        return results

    def extract_crisis_keywords(self, content: str, crisis_keywords: list[str]) -> list[str]:
        """Check for crisis-related keywords in content.

        Args:
            content: The text content to analyze.
            crisis_keywords: List of crisis keywords to check.

        Returns:
            List of matched crisis keywords.
        """
        if not content:
            return []
        content_lower = content.lower()
        return [kw for kw in crisis_keywords if kw.lower() in content_lower]

    def _extract_snippet(self, content: str, keywords: list[str], context_chars: int = 150) -> str:
        """Extract a snippet of text around the first keyword match.

        Args:
            content: Full text content.
            keywords: Keywords to search for.
            context_chars: Number of characters of context around match.

        Returns:
            A text snippet centered on the first keyword match.
        """
        if not keywords:
            return content[:300]

        content_lower = content.lower()
        best_pos = len(content)
        for kw in keywords:
            pos = content_lower.find(kw.lower())
            if pos != -1 and pos < best_pos:
                best_pos = pos

        if best_pos == len(content):
            return content[:300]

        start = max(0, best_pos - context_chars)
        end = min(len(content), best_pos + context_chars)
        snippet = content[start:end]

        if start > 0:
            snippet = "..." + snippet
        if end < len(content):
            snippet = snippet + "..."

        return snippet.strip()

    def get_all_keywords(self) -> list[str]:
        """Get a flat list of all keywords across all watchlists.

        Returns:
            Deduplicated list of all keywords.
        """
        all_kw = set()
        for wl in self.watchlists:
            for kw in wl.get("keywords", []):
                all_kw.add(kw)
        return list(all_kw)

    def get_priority_for_watchlist(self, name: str) -> str:
        """Get the priority level for a given watchlist name."""
        for wl in self.watchlists:
            if wl.get("name") == name:
                return wl.get("priority", "medium")
        return "medium"
