"""Zero-dependency 60FPS System-1 / System-2 Dual-Brain Game NPC Kernel.

Architecture:
- System-1 (`UtilityStateTreeController`): Deterministic action masking + continuous
  utility curves executing synchronously within the 16.67ms 60FPS GameThread budget.
- System-2 (`AsyncTacticalPlanner`): Non-blocking background thread executor querying
  an LLM (or pluggable mock planner) with top-k Ebbinghaus-recalled memories.
- Symbolic Guardrail (`WorldFactGuard`): Zero-LLM deterministic validator blocking
  stale-epoch plans, dead-target attacks, out-of-bounds zones, resource violations,
  and secret/oversized dialogue barks before they ever touch the game world.
"""

from __future__ import annotations

import math
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class ActionType(str, Enum):
    """Canonical tactical actions emitted by System-1."""

    MELEE_STRIKE = "MELEE_STRIKE"
    RANGED_SUPPRESS = "RANGED_SUPPRESS"
    TAKE_COVER = "TAKE_COVER"
    FLANK_TARGET = "FLANK_TARGET"
    HEAL_ALLY = "HEAL_ALLY"
    COUNTER_GUARD = "COUNTER_GUARD"
    PATROL = "PATROL"


OFFENSIVE_ACTIONS: frozenset[ActionType] = frozenset(
    {
        ActionType.MELEE_STRIKE,
        ActionType.RANGED_SUPPRESS,
        ActionType.FLANK_TARGET,
        ActionType.COUNTER_GUARD,
    }
)

_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_-]{4,}|SYSTEM_PROMPT|API_KEY|Bearer\s+[A-Za-z0-9._-]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WorldState:
    """Immutable per-tick observation snapshot supplied by the game engine."""

    tick: int
    epoch: int
    npc_hp: float
    npc_stamina: float
    npc_ammo: int
    in_cover: bool
    dist_to_player: float
    player_is_casting_heavy: bool
    ally_hp: float | None
    target_alive: bool
    cooldowns: dict[ActionType, float] = field(default_factory=dict)
    allowed_zones: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"CENTER", "LEFT_PILLAR", "RIGHT_PILLAR", "FLANK_ARC", "REAR_COVER"}
        )
    )


@dataclass(frozen=True)
class MemoryEntry:
    """Single episodic memory event with Ebbinghaus decay metadata."""

    summary: str
    tags: frozenset[str]
    importance: float
    timestamp: float


class EpisodicMemoryBank:
    """Fixed-capacity episodic memory with Ebbinghaus exponential forgetting."""

    def __init__(self, max_entries: int = 16, decay_rate: float = 0.08) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.decay_rate = decay_rate
        self._entries: list[MemoryEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    @staticmethod
    def _retention_score(
        entry: MemoryEntry,
        now: float,
        query_tags: frozenset[str],
        decay_rate: float,
    ) -> float:
        age = max(0.0, now - entry.timestamp)
        decay = math.exp(-decay_rate * age)
        overlap = (
            len(entry.tags & query_tags) / len(query_tags) if query_tags else 0.0
        )
        return entry.importance * decay + 0.35 * overlap

    def record(
        self,
        summary: str,
        tags: frozenset[str] | set[str],
        importance: float,
        now: float,
    ) -> None:
        """Append an event and evict the lowest-retention entry if over capacity."""
        clamped_imp = max(0.0, min(1.0, float(importance)))
        self._entries.append(
            MemoryEntry(
                summary=summary.strip(),
                tags=frozenset(tags),
                importance=clamped_imp,
                timestamp=now,
            )
        )
        if len(self._entries) > self.max_entries:
            self._entries.sort(
                key=lambda m: (
                    self._retention_score(m, now, frozenset(), self.decay_rate),
                    m.timestamp,
                ),
                reverse=True,
            )
            del self._entries[self.max_entries :]

    def recall(
        self,
        now: float,
        query_tags: frozenset[str] | set[str] | None = None,
        top_k: int = 3,
    ) -> list[MemoryEntry]:
        """Return top-k memories ranked by Ebbinghaus retention + tag relevance."""
        q_tags = frozenset(query_tags) if query_tags else frozenset()
        ranked = sorted(
            self._entries,
            key=lambda m: (
                self._retention_score(m, now, q_tags, self.decay_rate),
                m.timestamp,
            ),
            reverse=True,
        )
        return ranked[: max(0, top_k)]


@dataclass(frozen=True)
class TacticalDirective:
    """High-level strategic directive returned asynchronously by System-2."""

    source_epoch: int
    preferred_action: ActionType
    aggression_bias: float
    target_zone: str
    bark_line: str
    ttl_sec: float = 4.0


@dataclass(frozen=True)
class TickDecision:
    """Synchronous per-frame decision output emitted by DualBrainNPCEngine."""

    action: ActionType
    scores: dict[ActionType, float]
    masked_actions: frozenset[ActionType]
    active_directive: TacticalDirective | None
    bark_line: str | None
    guard_rejection: str | None
    fallback_active: bool
    frame_cost_ms: float
    planner_in_flight: bool


class WorldFactGuard:
    """Zero-LLM symbolic guardrail verifying System-2 outputs against world truth."""

    MAX_BARK_CHARS = 80

    @classmethod
    def validate_directive(
        cls,
        directive: TacticalDirective,
        world: WorldState,
    ) -> tuple[bool, str]:
        """Validate a tactical directive across 5 deterministic hard rules."""
        if directive.source_epoch < world.epoch:
            return False, "REJECT_STALE_EPOCH"

        if not world.target_alive and directive.preferred_action in OFFENSIVE_ACTIONS:
            return False, "REJECT_DEAD_TARGET"

        if directive.target_zone not in world.allowed_zones:
            return False, "REJECT_OUT_OF_BOUNDS_ZONE"

        if directive.preferred_action == ActionType.RANGED_SUPPRESS and world.npc_ammo <= 0:
            return False, "REJECT_RESOURCE_OR_COOLDOWN"

        if directive.preferred_action == ActionType.HEAL_ALLY and (
            world.ally_hp is None or world.ally_hp >= 0.99
        ):
            return False, "REJECT_RESOURCE_OR_COOLDOWN"

        if world.cooldowns.get(directive.preferred_action, 0.0) > 0.0:
            return False, "REJECT_RESOURCE_OR_COOLDOWN"

        if len(directive.bark_line) > cls.MAX_BARK_CHARS or _SECRET_PATTERN.search(
            directive.bark_line
        ):
            return False, "REJECT_BARK_SECRET_OR_LENGTH"

        return True, "OK"


class UtilityStateTreeController:
    """System-1 controller: fast action masking + continuous utility curves."""

    DIRECTIVE_BONUS = 0.25

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, value))

    @classmethod
    def compute_action_mask(cls, world: WorldState) -> frozenset[ActionType]:
        """Return the set of illegal actions masked out for this tick."""
        masked: set[ActionType] = set()
        for act in ActionType:
            if world.cooldowns.get(act, 0.0) > 0.0:
                masked.add(act)
        if world.npc_ammo <= 0:
            masked.add(ActionType.RANGED_SUPPRESS)
        if world.ally_hp is None or world.ally_hp >= 0.99:
            masked.add(ActionType.HEAL_ALLY)
        if not world.target_alive:
            masked.update(OFFENSIVE_ACTIONS)
        return frozenset(masked)

    @classmethod
    def select_action(
        cls,
        world: WorldState,
        directive: TacticalDirective | None = None,
    ) -> tuple[ActionType, dict[ActionType, float], frozenset[ActionType]]:
        """Score all unmasked actions synchronously and select the optimal reflex."""
        masked = cls.compute_action_mask(world)
        aggression = (
            cls._clamp01(directive.aggression_bias) if directive is not None else 0.5
        )
        aggr_scale = 0.8 + 0.4 * aggression

        hp = cls._clamp01(world.npc_hp)
        stamina = cls._clamp01(world.npc_stamina)
        dist = max(0.0, world.dist_to_player)

        raw_scores: dict[ActionType, float] = {
            ActionType.COUNTER_GUARD: (
                0.96 if world.player_is_casting_heavy and dist <= 6.0 else 0.12
            ),
            ActionType.TAKE_COVER: (
                (0.65 + 0.30 * (1.0 - hp / 0.35))
                if hp < 0.35 and not world.in_cover
                else (0.18 if not world.in_cover else 0.05)
            ),
            ActionType.HEAL_ALLY: (
                0.88 * (1.0 - cls._clamp01(world.ally_hp))
                if world.ally_hp is not None and world.ally_hp < 0.45
                else 0.15
            ),
            ActionType.MELEE_STRIKE: (
                cls._clamp01((0.72 * (1.0 - min(dist, 5.0) / 5.0) + 0.15 * stamina) * aggr_scale)
            ),
            ActionType.RANGED_SUPPRESS: (
                cls._clamp01((0.62 if dist >= 4.0 else 0.25) * (0.5 + 0.5 * min(world.npc_ammo, 6) / 6.0) * aggr_scale)
            ),
            ActionType.FLANK_TARGET: (
                cls._clamp01((0.55 if 2.5 <= dist <= 10.0 else 0.22) * (0.6 + 0.4 * stamina) * aggr_scale)
            ),
            ActionType.PATROL: 0.40 if not world.target_alive else 0.05,
        }

        if directive is not None and directive.preferred_action not in masked:
            raw_scores[directive.preferred_action] = min(
                1.0, raw_scores[directive.preferred_action] + cls.DIRECTIVE_BONUS
            )

        legal_scores: dict[ActionType, float] = {
            act: round(score, 4) for act, score in raw_scores.items() if act not in masked
        }
        if not legal_scores:
            return ActionType.PATROL, {ActionType.PATROL: 0.0}, masked

        best_action = max(
            legal_scores.items(),
            key=lambda kv: (kv[1], kv[0].value),
        )[0]
        return best_action, legal_scores, masked


class PlannerCallable(Protocol):
    """Protocol for pluggable async System-2 planners (real LLM or mock)."""

    def __call__(
        self,
        world: WorldState,
        memories: list[MemoryEntry],
        event_tag: str,
    ) -> TacticalDirective: ...


class RuleBackedMockLLMPlanner:
    """Deterministic System-2 planner with configurable latency and fault injection."""

    def __init__(
        self,
        latency_ms: float = 0.0,
        raise_exception: Exception | None = None,
        override_directive: TacticalDirective | None = None,
    ) -> None:
        self.latency_ms = max(0.0, latency_ms)
        self.raise_exception = raise_exception
        self.override_directive = override_directive

    def __call__(
        self,
        world: WorldState,
        memories: list[MemoryEntry],
        event_tag: str,
    ) -> TacticalDirective:
        if self.latency_ms > 0.0:
            time.sleep(self.latency_ms / 1000.0)
        if self.raise_exception is not None:
            raise self.raise_exception
        if self.override_directive is not None:
            return self.override_directive

        heavy_spam = sum(1 for m in memories if "heavy_attack" in m.tags) >= 2
        if not world.target_alive:
            return TacticalDirective(
                source_epoch=world.epoch,
                preferred_action=ActionType.PATROL,
                aggression_bias=0.1,
                target_zone="CENTER",
                bark_line="Target neutralized. Resuming perimeter patrol.",
            )
        if heavy_spam or event_tag == "heavy_attack":
            return TacticalDirective(
                source_epoch=world.epoch,
                preferred_action=ActionType.COUNTER_GUARD,
                aggression_bias=0.6,
                target_zone="FLANK_ARC",
                bark_line="You favor heavy strikes — bracing for counter!",
            )
        if world.npc_hp < 0.35:
            return TacticalDirective(
                source_epoch=world.epoch,
                preferred_action=ActionType.TAKE_COVER,
                aggression_bias=0.25,
                target_zone="REAR_COVER",
                bark_line="Taking cover to regroup.",
            )
        if world.npc_ammo > 0 and world.dist_to_player >= 4.0:
            return TacticalDirective(
                source_epoch=world.epoch,
                preferred_action=ActionType.RANGED_SUPPRESS,
                aggression_bias=0.72,
                target_zone="LEFT_PILLAR",
                bark_line="Pinning target down from the left flank.",
            )
        return TacticalDirective(
            source_epoch=world.epoch,
            preferred_action=ActionType.FLANK_TARGET,
            aggression_bias=0.78,
            target_zone="FLANK_ARC",
            bark_line="Closing the angle to break your guard.",
        )


class AsyncTacticalPlanner:
    """Single-worker background thread pool ensuring GameThread never blocks."""

    def __init__(self, planner_fn: PlannerCallable) -> None:
        self._planner_fn = planner_fn
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sys2_llm")
        self._pending: Future[TacticalDirective] | None = None

    @property
    def in_flight(self) -> bool:
        return self._pending is not None and not self._pending.done()

    def submit(
        self,
        world: WorldState,
        memories: list[MemoryEntry],
        event_tag: str,
    ) -> bool:
        """Submit an async planning request if no prior request is in-flight."""
        if self._pending is not None:
            return False
        self._pending = self._executor.submit(self._planner_fn, world, memories, event_tag)
        return True

    def poll_result(self) -> tuple[bool, TacticalDirective | None, Exception | None]:
        """Non-blocking poll: returns (ready, directive, error) in O(1)."""
        if self._pending is None or not self._pending.done():
            return False, None, None
        future = self._pending
        self._pending = None
        try:
            return True, future.result(), None
        except Exception as exc:
            return True, None, exc

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)


class DualBrainNPCEngine:
    """Coordinates System-1 (60FPS reflex), System-2 (async LLM), Guard & Memory."""

    def __init__(
        self,
        planner_fn: PlannerCallable | None = None,
        memory_bank: EpisodicMemoryBank | None = None,
    ) -> None:
        self.memory = memory_bank if memory_bank is not None else EpisodicMemoryBank()
        self.planner = AsyncTacticalPlanner(
            planner_fn if planner_fn is not None else RuleBackedMockLLMPlanner()
        )
        self._active_directive: TacticalDirective | None = None
        self._directive_expires_at: float = 0.0

    def trigger_async_plan(
        self,
        world: WorldState,
        event_tag: str,
        now: float,
    ) -> bool:
        """Dispatch a non-blocking System-2 plan enriched with top-3 episodic memories."""
        top_memories = self.memory.recall(now=now, query_tags={event_tag}, top_k=3)
        return self.planner.submit(world, top_memories, event_tag)

    def tick(self, world: WorldState, now: float) -> TickDecision:
        """Run one non-blocking 60FPS decision frame."""
        t0 = time.perf_counter()
        guard_rejection: str | None = None
        fallback_active = False

        # 1. Non-blocking consume of completed System-2 Future
        ready, candidate, err = self.planner.poll_result()
        if ready:
            if err is not None:
                fallback_active = True
                guard_rejection = f"PLANNER_ERROR:{type(err).__name__}"
            elif candidate is not None:
                valid, reason = WorldFactGuard.validate_directive(candidate, world)
                if valid:
                    self._active_directive = candidate
                    self._directive_expires_at = now + max(0.1, candidate.ttl_sec)
                else:
                    fallback_active = True
                    guard_rejection = reason

        # 2. Drop expired or epoch-stale active directives immediately
        if self._active_directive is not None:
            if now >= self._directive_expires_at or (
                self._active_directive.source_epoch < world.epoch
            ):
                self._active_directive = None
            else:
                still_valid, reason = WorldFactGuard.validate_directive(
                    self._active_directive, world
                )
                if not still_valid:
                    self._active_directive = None
                    fallback_active = True
                    guard_rejection = guard_rejection or reason

        # 3. Execute deterministic System-1 utility/masking reflex
        action, scores, masked = UtilityStateTreeController.select_action(
            world, self._active_directive
        )
        bark = (
            self._active_directive.bark_line
            if self._active_directive is not None
            else None
        )
        cost_ms = (time.perf_counter() - t0) * 1000.0
        return TickDecision(
            action=action,
            scores=scores,
            masked_actions=masked,
            active_directive=self._active_directive,
            bark_line=bark,
            guard_rejection=guard_rejection,
            fallback_active=fallback_active,
            frame_cost_ms=cost_ms,
            planner_in_flight=self.planner.in_flight,
        )

    def close(self, wait: bool = False) -> None:
        self.planner.shutdown(wait=wait)
