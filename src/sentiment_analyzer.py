"""LLM-powered sentiment analysis with aspect-level scoring."""

import json
import logging
import time
import uuid
from dataclasses import dataclass

from openai import AsyncOpenAI

logger = logging.getLogger("sentinel.sentiment")


@dataclass
class SentimentResult:
    """Result of sentiment analysis for a piece of content."""
    overall_score: float  # -1.0 to +1.0
    aspect_scores: dict[str, float]  # aspect name -> score
    confidence: float  # 0.0 to 1.0
    summary: str
    tokens_used: int


SENTIMENT_PROMPT = """You are a sentiment analysis engine. Analyze the following text and provide:

1. An overall sentiment score from -1.0 (extremely negative) to +1.0 (extremely positive)
2. Aspect-level sentiment scores for each of these aspects: {aspects}
3. A confidence score from 0.0 to 1.0
4. A brief one-sentence summary of the sentiment

Respond ONLY with valid JSON in this exact format:
{{
    "overall_score": <float>,
    "aspect_scores": {{
        "<aspect>": <float>,
        ...
    }},
    "confidence": <float>,
    "summary": "<string>"
}}

Text to analyze:
\"\"\"
{text}
\"\"\"
"""


class SentimentAnalyzer:
    """Analyzes sentiment using an OpenAI-compatible LLM API."""

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1",
                 model: str = "gpt-4o-mini", temperature: float = 0.1,
                 aspects: list[str] | None = None, batch_size: int = 10,
                 max_tokens_per_cycle: int = 50000):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.aspects = aspects or ["product", "service", "price", "quality", "support"]
        self.batch_size = batch_size
        self.max_tokens_per_cycle = max_tokens_per_cycle
        self.cycle_tokens_used = 0
        self.cycle_id = str(uuid.uuid4())[:8]

    def start_new_cycle(self):
        """Reset token tracking for a new analysis cycle."""
        self.cycle_id = str(uuid.uuid4())[:8]
        self.cycle_tokens_used = 0

    def can_analyze(self) -> bool:
        """Check if we have token budget remaining for this cycle."""
        return self.cycle_tokens_used < self.max_tokens_per_cycle

    async def analyze(self, text: str) -> SentimentResult:
        """Analyze sentiment of a single piece of text.

        Args:
            text: The text content to analyze.

        Returns:
            SentimentResult with scores and metadata.
        """
        if not text or not text.strip():
            return SentimentResult(
                overall_score=0.0, aspect_scores={}, confidence=0.0,
                summary="Empty content", tokens_used=0,
            )

        if not self.can_analyze():
            logger.warning("Token budget exhausted for cycle %s", self.cycle_id)
            return SentimentResult(
                overall_score=0.0, aspect_scores={}, confidence=0.0,
                summary="Token budget exhausted", tokens_used=0,
            )

        prompt = SENTIMENT_PROMPT.format(
            aspects=", ".join(self.aspects),
            text=text[:3000],  # Truncate very long content
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
            )

            usage = response.usage
            tokens = usage.total_tokens if usage else 0
            self.cycle_tokens_used += tokens

            content = response.choices[0].message.content.strip()
            result = self._parse_response(content)

            return SentimentResult(
                overall_score=result.get("overall_score", 0.0),
                aspect_scores=result.get("aspect_scores", {}),
                confidence=result.get("confidence", 0.0),
                summary=result.get("summary", ""),
                tokens_used=tokens,
            )

        except Exception as e:
            logger.error("Sentiment analysis failed: %s", e)
            return SentimentResult(
                overall_score=0.0, aspect_scores={}, confidence=0.0,
                summary=f"Analysis error: {str(e)[:100]}", tokens_used=0,
            )

    async def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        """Analyze sentiment for a batch of texts.

        Processes texts in batches to stay within token budget.

        Args:
            texts: List of text content to analyze.

        Returns:
            List of SentimentResult objects in same order as input.
        """
        results = []
        for i in range(0, len(texts), self.batch_size):
            if not self.can_analyze():
                logger.warning("Token budget exhausted, stopping batch analysis")
                # Fill remaining with neutral results
                remaining = len(texts) - len(results)
                for _ in range(remaining):
                    results.append(SentimentResult(
                        overall_score=0.0, aspect_scores={}, confidence=0.0,
                        summary="Skipped - token budget", tokens_used=0,
                    ))
                break

            batch = texts[i:i + self.batch_size]
            batch_results = []
            for text in batch:
                result = await self.analyze(text)
                batch_results.append(result)
            results.extend(batch_results)

        return results

    async def analyze_comparative(self, text: str, brand_name: str, competitor_name: str) -> dict:
        """Analyze comparative sentiment between brand and competitor.

        Args:
            text: The text content to analyze.
            brand_name: The brand name to compare.
            competitor_name: The competitor name to compare.

        Returns:
            Dict with comparative analysis results.
        """
        prompt = f"""Analyze the following text for comparative sentiment between {brand_name} and {competitor_name}.

Respond ONLY with valid JSON:
{{
    "brand_sentiment": <float -1.0 to 1.0>,
    "competitor_sentiment": <float -1.0 to 1.0>,
    "comparison": "<who is viewed more favorably and why>",
    "confidence": <float 0.0 to 1.0>
}}

Text:
\"\"\"
{text[:3000]}
\"\"\"
"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
            usage = response.usage
            tokens = usage.total_tokens if usage else 0
            self.cycle_tokens_used += tokens

            content = response.choices[0].message.content.strip()
            return self._parse_response(content)

        except Exception as e:
            logger.error("Comparative analysis failed: %s", e)
            return {"brand_sentiment": 0.0, "competitor_sentiment": 0.0,
                    "comparison": "Analysis failed", "confidence": 0.0}

    def _parse_response(self, content: str) -> dict:
        """Parse JSON from LLM response, handling markdown code blocks."""
        # Strip markdown code block wrappers if present
        stripped = content.strip()
        if stripped.startswith("```"):
            # Remove ```json or ``` prefix
            first_newline = stripped.index("\n")
            stripped = stripped[first_newline + 1:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        stripped = stripped.strip()

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            logger.warning("Failed to parse LLM response as JSON: %s", content[:200])
            return {"overall_score": 0.0, "aspect_scores": {}, "confidence": 0.0, "summary": "Parse error"}

    def get_cycle_usage(self) -> dict:
        """Get token usage for the current cycle."""
        return {
            "cycle_id": self.cycle_id,
            "tokens_used": self.cycle_tokens_used,
            "token_budget": self.max_tokens_per_cycle,
            "remaining": max(0, self.max_tokens_per_cycle - self.cycle_tokens_used),
            "utilization": round(self.cycle_tokens_used / max(self.max_tokens_per_cycle, 1) * 100, 1),
        }
