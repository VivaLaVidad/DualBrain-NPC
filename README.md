# DualBrain-NPC — 60FPS System-1 / System-2 Game NPC Engine

[![CI & Pages](https://github.com/VivaLaVidad/DualBrain-NPC/actions/workflows/ci_and_pages.yml/badge.svg)](https://github.com/VivaLaVidad/DualBrain-NPC/actions/workflows/ci_and_pages.yml)
[![Playable Arena](https://img.shields.io/badge/Live_Arena-60FPS_Web_Demo-0284C7?logo=github)](https://vivalavidad.github.io/DualBrain-NPC/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Runtime Deps](https://img.shields.io/badge/Runtime_Deps-Zero_(Stdlib_Only)-22C55E)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **核心痛点**：60FPS 游戏单帧预算只有 **`16.67 ms`**，而大语言模型（LLM）单次推理耗时 **`500–1500 ms`**。如何在不掉帧、不呆立、不“吃书幻觉”的前提下，让游戏 NPC 兼具 **毫秒级战斗反应** 与 **跨回合记忆与战术涌现**？
>
> **[▶ 立即在线体验 60FPS 战术竞技场与 16.67ms 帧预算示波器（零安装 · 零境外 CDN 秒开）](https://vivalavidad.github.io/DualBrain-NPC/)**

---

## 架构总览（快慢双脑 + 零 LLM 世界事实守卫 + 艾宾浩斯记忆）

```mermaid
flowchart LR
    World["Game Engine WorldState (60FPS Tick, epoch)"] --> S1["System-1: UtilityStateTreeController (< 0.2ms, Action Mask)"]
    World --> Mem["EpisodicMemoryBank (Ebbinghaus Decay, Fixed Capacity)"]
    Mem -->|"Top-3 Recalled"| S2["System-2: AsyncTacticalPlanner (Background Thread)"]
    S2 -->|"Future (Non-Blocking Poll)"| Guard["WorldFactGuard (5 Zero-LLM Hard Rules)"]
    Guard -->|"Valid Directive"| S1
    Guard -->|"REJECT_*"| Fallback["Safe System-1 Fallback"]
    S1 --> Out["TickDecision (Action, Scores, frame_cost_ms)"]
```

## 三种方案实测对比

| 方案 | 单帧 GameThread 阻塞 | 网络超时表现 | 跨阶段“吃书”幻觉 | 记忆上下文控制 |
| :--- | :---: | :---: | :---: | :---: |
| **传统同步阻塞调用 LLM** | `500–1500 ms`（严重掉帧卡死） | 画面假死 / 崩溃 | 无防护 | 上下文无限膨胀 |
| **朴素异步调用（无守卫）** | `< 0.5 ms` | 可能卡住无动作 | **易攻击已死亡目标 / 越界瞬移** | 易塞入陈旧噪音 |
| **`DualBrain-NPC`（本项目）** | **`< 0.2 ms`（300 Tick SLA 全过）** | **零异常丝滑回退 System-1** | **5 条符号规则 100% 拦截** | **艾宾浩斯指数遗忘 + 硬上限淘汰** |

## 核心特性

1. **零第三方运行时依赖**：纯 Python 3.11+ 标准库实现（`dependencies = []`），可直接嵌入 **UE 5.9 Python 3.13** 或作为独立 Sidecar 挂接 Unity / 游戏服务器。
2. **5 条零 LLM `WorldFactGuard` 符号硬门禁**：
   - `REJECT_STALE_EPOCH`：大模型思考期间若 Boss 转阶段/目标切换（`source_epoch < world.epoch`），回包瞬间作废，杜绝“幽灵指令”。
   - `REJECT_DEAD_TARGET`、`REJECT_OUT_OF_BOUNDS_ZONE`、`REJECT_RESOURCE_OR_COOLDOWN`、`REJECT_BARK_SECRET_OR_LENGTH`。
3. **Ebbinghaus 艾宾浩斯情景记忆库**：`score = importance * exp(-decay_rate * age) + 0.35 * tag_overlap`，按重要度与时间衰减自动淘汰低价值琐事。
4. **System-1 `UtilityStateTreeController`**：硬性 Action Mask（0 弹药屏蔽射击、冷却拦截、目标死亡切巡逻）+ 连续效用曲线平滑叠加 System-2 战术偏置。

## 快速复现

```bash
pip install -e ".[dev]"
pytest -v
```

## UE5 / Unity 工业级接入方式

- **Editor / 原型验证**：通过 UE 5.9 `PythonScriptPlugin` 直接导入 `dualbrain_npc`，每帧在 GameThread 调用非阻塞 `engine.tick(world, now)`。
- **商业化 Shipping 客户端**：将本内核部署为进程外 Sidecar 或后端微服务，C++ `StateTree` / `BehaviorTree` 每帧读取黑板中的最新合法 `TacticalDirective`，彻底隔离网络延迟与渲染帧率。

## 作品集生态三部曲（Portfolio Trinity）

- **[AegisForge](https://github.com/VivaLaVidad/AegisForge)** — 生产端：UE 5.9 AI Agent 研发工具链、400 局 Paired CRN 数值闭环与 40 题 `GameBench`（455 tests ✅）
- **`DualBrain-NPC`**（本仓库）— 玩法端：60FPS 快慢双脑实时智能 NPC 运行时内核与在线交互竞技场
- **[OpsPilot](https://github.com/VivaLaVidad/OpsPilot)** — 服务端：企业级受控多智能体后端、CAS 乐观锁与 JSON-RPC 2.0 `MCP` 服务端（328 tests ✅）
