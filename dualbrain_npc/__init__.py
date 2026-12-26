"""DualBrain-NPC: 60FPS Frame-Budgeted System-1/System-2 Game NPC Engine."""

from .engine import (
    ActionType,
    AsyncTacticalPlanner,
    DualBrainNPCEngine,
    EpisodicMemoryBank,
    MemoryEntry,
    RuleBackedMockLLMPlanner,
    TacticalDirective,
    TickDecision,
    UtilityStateTreeController,
    WorldFactGuard,
    WorldState,
)
from .llm_adapter import (
    CircuitOpenError,
    DirectiveParseError,
    OpenAICompatibleLLMPlanner,
    PromptAssembler,
    parse_directive_json,
)
from .squad_and_eval import (
    BenchmarkResult,
    SquadBlackboard,
    SquadRole,
    run_comparative_benchmark,
)

__all__ = [
    "ActionType",
    "AsyncTacticalPlanner",
    "BenchmarkResult",
    "CircuitOpenError",
    "DirectiveParseError",
    "DualBrainNPCEngine",
    "EpisodicMemoryBank",
    "MemoryEntry",
    "OpenAICompatibleLLMPlanner",
    "PromptAssembler",
    "RuleBackedMockLLMPlanner",
    "SquadBlackboard",
    "SquadRole",
    "TacticalDirective",
    "TickDecision",
    "UtilityStateTreeController",
    "WorldFactGuard",
    "WorldState",
    "parse_directive_json",
    "run_comparative_benchmark",
]
