"""Zero-dependency OpenAI-compatible LLM adapter, parser, and 3-strike circuit breaker."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable

from .engine import ActionType, MemoryEntry, TacticalDirective, WorldState

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class DirectiveParseError(ValueError):
    """Raised when a model response cannot be parsed into a valid TacticalDirective."""


class CircuitOpenError(RuntimeError):
    """Raised immediately while the LLM circuit breaker is open."""


class PromptAssembler:
    """Builds compact (<350 token) structured prompts for System-2 tactical planning."""

    @staticmethod
    def build_messages(
        world: WorldState,
        memories: list[MemoryEntry],
        event_tag: str,
        role_hint: str = "SOLO",
    ) -> list[dict[str, str]]:
        legal_actions = ", ".join(a.value for a in ActionType)
        zones = ", ".join(sorted(world.allowed_zones))
        mem_lines = (
            "\n".join(f"- {m.summary}" for m in memories[:3])
            if memories
            else "- (no notable prior events)"
        )
        system_msg = (
            "You are a tactical game NPC planner. Respond with ONLY one JSON object "
            "using keys: preferred_action, aggression_bias (0..1), target_zone, bark_line (<=80 chars), ttl_sec (0.5..15). "
            f"Valid preferred_action values: [{legal_actions}]. "
            f"Valid target_zone values: [{zones}]."
        )
        user_msg = (
            f"Role={role_hint} Event={event_tag} Epoch={world.epoch} "
            f"HP={world.npc_hp:.2f} Stamina={world.npc_stamina:.2f} Ammo={world.npc_ammo} "
            f"InCover={world.in_cover} Dist={world.dist_to_player:.1f} "
            f"PlayerHeavyCast={world.player_is_casting_heavy} TargetAlive={world.target_alive}\n"
            f"RecentMemories:\n{mem_lines}"
        )
        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]


def _extract_json_object(raw_text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise DirectiveParseError("No JSON object found in model response.")
    return cleaned[start : end + 1]


def parse_directive_json(raw_text: str, source_epoch: int) -> TacticalDirective:
    """Parse raw model text (tolerating <think> blocks and markdown fences) into a directive."""
    json_slice = _extract_json_object(raw_text)
    try:
        data = json.loads(json_slice)
    except json.JSONDecodeError as exc:
        raise DirectiveParseError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(data, dict):
        raise DirectiveParseError("Parsed payload must be a JSON object.")

    for key in ("preferred_action", "aggression_bias", "target_zone", "bark_line"):
        if key not in data:
            raise DirectiveParseError(f"Missing required field: {key}")

    raw_action = str(data["preferred_action"]).strip().upper()
    try:
        action = ActionType(raw_action)
    except ValueError as exc:
        raise DirectiveParseError(f"Unknown ActionType: {raw_action}") from exc

    try:
        aggression = max(0.0, min(1.0, float(data["aggression_bias"])))
        ttl_raw = float(data.get("ttl_sec", 4.0))
        ttl_sec = max(0.5, min(15.0, ttl_raw))
    except (TypeError, ValueError) as exc:
        raise DirectiveParseError(f"Numeric field parse error: {exc}") from exc

    target_zone = str(data["target_zone"]).strip()
    bark_line = str(data["bark_line"]).strip()
    if not target_zone or not bark_line:
        raise DirectiveParseError("target_zone and bark_line must be non-empty strings.")

    return TacticalDirective(
        source_epoch=source_epoch,
        preferred_action=action,
        aggression_bias=aggression,
        target_zone=target_zone,
        bark_line=bark_line,
        ttl_sec=ttl_sec,
    )


TransportFn = Callable[[str, dict[str, str], dict[str, object], float], str]


def _default_urllib_transport(
    url: str,
    headers: dict[str, str],
    body: dict[str, object],
    timeout_sec: float,
) -> str:
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise TimeoutError(f"LLM endpoint unreachable: {exc}") from exc
    parsed = json.loads(raw)
    return str(parsed["choices"][0]["message"]["content"])


class OpenAICompatibleLLMPlanner:
    """Async System-2 planner for OpenAI / Qwen / DeepSeek / vLLM / Ollama endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: float = 2.5,
        failure_threshold: int = 3,
        cooldown_sec: float = 15.0,
        role_hint: str = "SOLO",
        transport_fn: TransportFn | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_sec = max(0.1, cooldown_sec)
        self.role_hint = role_hint
        self._transport = transport_fn or _default_urllib_transport
        self._clock = clock_fn or time.monotonic

        self._consecutive_failures = 0
        self._open_until: float = 0.0

    @property
    def circuit_is_open(self) -> bool:
        return self._clock() < self._open_until

    def __call__(
        self,
        world: WorldState,
        memories: list[MemoryEntry],
        event_tag: str,
    ) -> TacticalDirective:
        now = self._clock()
        if now < self._open_until:
            raise CircuitOpenError("LLM circuit breaker is open; falling back to System-1.")

        messages = PromptAssembler.build_messages(
            world, memories, event_tag, role_hint=self.role_hint
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 220,
        }
        try:
            raw_content = self._transport(self.endpoint, headers, body, self.timeout_sec)
            directive = parse_directive_json(raw_content, source_epoch=world.epoch)
        except Exception:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._open_until = self._clock() + self.cooldown_sec
            raise

        self._consecutive_failures = 0
        self._open_until = 0.0
        return directive
