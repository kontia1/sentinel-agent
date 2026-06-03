"""LLM-powered response draft generation for different social media scenarios."""

import json
import logging
from dataclasses import dataclass

from openai import AsyncOpenAI

logger = logging.getLogger("sentinel.response")


@dataclass
class ResponseDraft:
    """A generated response draft."""
    scenario: str
    response_text: str
    tone: str
    tokens_used: int
    original_content: str
    platform: str


# System prompt templates for different response scenarios
SCENARIO_PROMPTS = {
    "acknowledge_issue": """You are a professional social media manager. Write a response that:
- Acknowledges the customer's issue or complaint
- Shows empathy and understanding
- Provides next steps or escalation path
- Does NOT make promises you cannot keep
- Does NOT admit fault or liability
- Keeps the brand voice professional and caring""",

    "thank_positive": """You are a professional social media manager. Write a response that:
- Thanks the person for their positive feedback
- Reinforces the positive experience mentioned
- Feels genuine and not generic
- Optionally invites further engagement
- Keeps the brand voice warm and appreciative""",

    "correct_misinformation": """You are a professional social media manager. Write a response that:
- Politely corrects the misinformation with facts
- Provides credible sources or references if possible
- Does NOT sound confrontational or defensive
- Maintains a helpful, educational tone
- Keeps the brand voice authoritative but friendly""",

    "general_response": """You are a professional social media manager. Write a response that:
- Is contextually appropriate to the mention
- Maintains professional brand voice
- Is concise and to the point
- Encourages positive engagement
- Is platform-appropriate (shorter for Twitter, more detailed for others)""",
}

RESPONSE_GENERATION_PROMPT = """Generate a social media response for the following scenario.

Scenario type: {scenario}
Tone: {tone}
Platform: {platform}
Max length: {max_length} characters

Original content being responded to:
\"\"\"
{content}
\"\"\"

Context (brand info, additional details):
\"\"\"
{context}
\"\"\"

Respond ONLY with valid JSON:
{{
    "response_text": "<the generated response>",
    "reasoning": "<brief explanation of approach taken>"
}}
"""


class ResponseGenerator:
    """Generates response drafts using LLM for various social media scenarios."""

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1",
                 model: str = "gpt-4o-mini", temperature: float = 0.7,
                 default_tone: str = "professional", max_length: int = 500):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.default_tone = default_tone
        self.max_length = max_length

    async def generate_response(self, content: str, scenario: str = "general_response",
                                tone: str | None = None, platform: str = "twitter",
                                context: str = "") -> ResponseDraft:
        """Generate a response draft for a given piece of content.

        Args:
            content: The original content to respond to.
            scenario: Response scenario type (acknowledge_issue, thank_positive,
                      correct_misinformation, general_response).
            tone: Override tone for the response.
            platform: Platform the response is for (twitter, reddit, etc.).
            context: Additional context about the brand or situation.

        Returns:
            ResponseDraft with the generated response.
        """
        tone = tone or self.default_tone
        if scenario not in SCENARIO_PROMPTS:
            scenario = "general_response"

        system_prompt = SCENARIO_PROMPTS[scenario]
        user_prompt = RESPONSE_GENERATION_PROMPT.format(
            scenario=scenario,
            tone=tone,
            platform=platform,
            max_length=self.max_length,
            content=content[:2000],
            context=context[:500] or "No additional context provided.",
        )

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=500,
            )

            usage = response.usage
            tokens = usage.total_tokens if usage else 0

            raw = response.choices[0].message.content.strip()
            parsed = self._parse_response(raw)
            response_text = parsed.get("response_text", "")

            # Enforce max length
            if len(response_text) > self.max_length:
                response_text = response_text[:self.max_length - 3] + "..."

            return ResponseDraft(
                scenario=scenario,
                response_text=response_text,
                tone=tone,
                tokens_used=tokens,
                original_content=content[:500],
                platform=platform,
            )

        except Exception as e:
            logger.error("Response generation failed: %s", e)
            return ResponseDraft(
                scenario=scenario,
                response_text="[Generation failed - manual response required]",
                tone=tone,
                tokens_used=0,
                original_content=content[:500],
                platform=platform,
            )

    async def generate_crisis_response(self, crisis_description: str,
                                       affected_mentions: list[str],
                                       brand_name: str = "",
                                       tone: str = "apologetic") -> ResponseDraft:
        """Generate a response specifically for crisis situations.

        Args:
            crisis_description: Description of the crisis situation.
            affected_mentions: Sample of affected mention content.
            brand_name: Brand name for context.
            tone: Tone for crisis response (usually apologetic or professional).

        Returns:
            ResponseDraft with the crisis response.
        """
        context = f"Brand: {brand_name}\nCrisis: {crisis_description}"
        sample_mentions = "\n---\n".join(affected_mentions[:5])

        system_prompt = """You are a crisis communications specialist. Write a social media response that:
- Acknowledges the situation with appropriate gravity
- Shows genuine concern for those affected
- Outlines concrete steps being taken
- Provides a timeline or next update expectation
- Directs to official channels for more information
- Does NOT minimize the issue
- Does NOT blame others
- Does NOT make specific promises about resolution
- Maintains composure and professionalism"""

        user_prompt = f"""Generate a crisis response for this situation.

Tone: {tone}
Context:
{context}

Sample of affected public messages:
{sample_mentions}

Respond ONLY with valid JSON:
{{
    "response_text": "<the crisis response>",
    "reasoning": "<brief explanation of crisis communication approach>"
}}
"""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0.5,  # Lower temp for crisis - more controlled
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=600,
            )
            usage = response.usage
            tokens = usage.total_tokens if usage else 0
            raw = response.choices[0].message.content.strip()
            parsed = self._parse_response(raw)

            return ResponseDraft(
                scenario="crisis_response",
                response_text=parsed.get("response_text", ""),
                tone=tone,
                tokens_used=tokens,
                original_content=crisis_description[:500],
                platform="multi",
            )
        except Exception as e:
            logger.error("Crisis response generation failed: %s", e)
            return ResponseDraft(
                scenario="crisis_response",
                response_text="[Crisis response generation failed - immediate manual intervention required]",
                tone=tone,
                tokens_used=0,
                original_content=crisis_description[:500],
                platform="multi",
            )

    def detect_scenario(self, content: str, sentiment_score: float) -> str:
        """Auto-detect the appropriate response scenario based on content and sentiment.

        Args:
            content: The mention content.
            sentiment_score: Sentiment score (-1.0 to 1.0).

        Returns:
            Scenario name string.
        """
        content_lower = content.lower()

        # Check for misinformation indicators
        misinfo_keywords = ["fake", "false", "lie", "scam", "fraud", "not true", "misleading"]
        if any(kw in content_lower for kw in misinfo_keywords):
            return "correct_misinformation"

        # Check sentiment for positive vs issue
        if sentiment_score >= 0.3:
            return "thank_positive"
        elif sentiment_score <= -0.3:
            return "acknowledge_issue"

        return "general_response"

    def _parse_response(self, content: str) -> dict:
        """Parse JSON from LLM response."""
        stripped = content.strip()
        if stripped.startswith("```"):
            first_newline = stripped.index("\n")
            stripped = stripped[first_newline + 1:]
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        stripped = stripped.strip()

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            logger.warning("Failed to parse response JSON: %s", content[:200])
            return {"response_text": content, "reasoning": "Parse failed, using raw text"}
