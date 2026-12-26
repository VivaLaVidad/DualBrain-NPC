# DualBrain-NPC v1.2.0 Architecture & UE 5.9 Integration Guide

## 1. Runtime Data Flow

```mermaid
flowchart LR
    World["Game Engine WorldState (60Hz Tick, epoch)"] --> S1["System-1: UtilityStateTreeController (< 0.2ms)"]
    World --> Mem["EpisodicMemoryBank (Ebbinghaus Decay)"]
    World --> SB["SquadBlackboard (Cover Leases & Roles)"]
    SB -->|"Unoccupied Zones"| Guard["WorldFactGuard (5 Deterministic Rules)"]
    SB -->|"Role Hint"| Prompt["PromptAssembler (<350 tokens)"]
    Mem -->|"Top-3 Recalled"| Prompt
    Prompt --> S2["OpenAICompatibleLLMPlanner (3-Strike Circuit Breaker)"]
    S2 --> Parser["parse_directive_json (<think> strip + schema clamp)"]
    Parser --> Guard
    Guard -->|"Valid Directive"| S1
    Guard -->|"REJECT_*"| Fallback["Safe System-1 Fallback"]
    S1 --> Out["TickDecision (Action, Scores, frame_cost_ms)"]
```

## 2. UE 5.9 C++ `UStateTreeTask` & Dedicated Server Integration Pattern

In production Unreal Engine 5.9 builds (`Win64 Shipping` or Linux Dedicated Server), `DualBrain-NPC` runs as a lightweight **out-of-process Python sidecar / microservice** while C++ handles 60Hz animation, NavMesh, and physics:

1. **GameThread (`Tick`, 60Hz)**: `AAIController` runs a UE5 **`StateTree`** consuming strongly typed blackboard keys (`PreferredAction`, `AggressionBias`, `TargetZone`, `Epoch`) — zero blocking HTTP calls on the GameThread.
2. **Async Event Trigger**: On combat phase transitions (`Epoch++`), heavy attack detection, or cover break, the server sends a compact JSON `WorldState` DTO to the `DualBrain-NPC` worker.
3. **Deterministic Acceptance**: Responses from `OpenAICompatibleLLMPlanner` (Qwen / DeepSeek / vLLM / Ollama) pass through `parse_directive_json` and `WorldFactGuard` against the **live** server `WorldState` and `SquadBlackboard` before updating the NPC's `StateTree` blackboard.
4. **Degradation**: If the external LLM times out 3 times consecutively, the **3-Strike Circuit Breaker** opens for `15s` and fails fast in `< 0.001ms` while System-1 continues full tactical combat seamlessly.
