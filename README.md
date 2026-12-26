# DualBrain-NPC v1.2.0 — 60FPS System-1 / System-2 Game NPC Engine

[![CI & Pages](https://github.com/VivaLaVidad/DualBrain-NPC/actions/workflows/ci_and_pages.yml/badge.svg)](https://github.com/VivaLaVidad/DualBrain-NPC/actions/workflows/ci_and_pages.yml)
[![Playable Arena](https://img.shields.io/badge/Live_Arena-Squad_60FPS_Demo-0284C7?logo=github)](https://vivalavidad.github.io/DualBrain-NPC/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Runtime Deps](https://img.shields.io/badge/Runtime_Deps-Zero_(Stdlib_Only)-22C55E)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **核心工程问题**：60FPS 游戏单帧预算只有 **`16.67 ms`**，而大语言模型（LLM）单次推理耗时 **`500–1500 ms`**。`DualBrain-NPC` 通过 **纯标准库零依赖** 架构，实现 **Sub-0.2ms 实时战术反射 × 异步真实 LLM 规划（含 `<think>` 解析与 3 次失败熔断）× 5 规则符号事实守卫 × 多 NPC 小队掩体互斥协同**。
>
> **[▶ 立即在线试玩双 NPC 小队包抄竞技场与熔断示波器（零安装 · 零境外 CDN 秒开）](https://vivalavidad.github.io/DualBrain-NPC/)** · **[架构与 UE 5.9 C++ `UStateTree` 接入指南](ARCHITECTURE.md)**

---

## v1.2.0 核心能力

1. **System-1 `UtilityStateTreeController`（`< 0.2 ms` 同步执行）**：硬性 Action Mask（0 弹药屏蔽射击、冷却拦截、目标死亡切巡逻）+ 连续效用曲线 + System-2 战术偏置平滑融合。
2. **System-2 `OpenAICompatibleLLMPlanner`（`llm_adapter.py`，零第三方依赖）**：
   - 原生兼容 OpenAI / 通义千问 DashScope / DeepSeek / vLLM / Ollama `/v1/chat/completions`；
   - `PromptAssembler` 生成 `< 350 token` 紧凑结构化 Prompt；
   - `parse_directive_json` 自动剥离 `<think>...</think>` 与 Markdown 代码围栏，并执行严格枚举/边界钳制；
   - **3-Strike 熔断器**：连续 3 次网络或解析失败自动开启 `15s` 熔断（`< 0.001ms` 快速失败回退 System-1），冷却后半开探活自动恢复。
3. **5 条零 LLM `WorldFactGuard` 符号事实守卫**：`REJECT_STALE_EPOCH`（跨阶段过期作废）、`REJECT_DEAD_TARGET`、`REJECT_OUT_OF_BOUNDS_ZONE`、`REJECT_RESOURCE_OR_COOLDOWN`、`REJECT_BARK_SECRET_OR_LENGTH`。
4. **多 NPC 协同 `SquadBlackboard`（`squad_and_eval.py`）**：线程安全掩体柱租赁互斥（杜绝小队 NPC 扎堆撞柱）+ 基于血量的 `VANGUARD / FLANKER / SUPPRESSOR` 动态角色互换。
5. **Ebbinghaus 艾宾浩斯情景记忆库**：`score = importance * exp(-decay_rate * age) + 0.35 * tag_overlap`，固定容量自动淘汰低留存事件。

## 三种架构实测对比（`python -m dualbrain_npc.squad_and_eval`）

| Architecture Mode | p99 Tick (ms) | Dropped Frames (`>16.67ms`) | Invalid Directives Leaked | Squad Zone Collisions |
| :--- | :---: | :---: | :---: | :---: |
| `naive_sync_llm` | `45.0000` | `> 0`（周期性卡帧） | `3` | `2` |
| `unguarded_async_llm` | `0.1400` | `0` | `3` | `2` |
| **`dualbrain_v1_2`** | **`< 0.2000`** | **`0`** | **`0`** | **`0`** |

## 快速运行

```bash
pip install -e ".[dev]"
pytest -v                               # 36 deterministic tests passing
python -m dualbrain_npc.squad_and_eval  # 3-way architecture benchmark
```

## 作品集三部曲（819 Tests Cloud-CI Verified）

- **[AegisForge](https://github.com/VivaLaVidad/AegisForge)** — 生产端：UE 5.9 AI Agent 研发工具链、400 局 Paired CRN 数值闭环与 40 题 `GameBench`（455 tests ✅）
- **`DualBrain-NPC`**（本仓库）— 玩法端：60FPS 快慢双脑智能 NPC 内核与小队协同在线竞技场（36 tests ✅）
- **[OpsPilot](https://github.com/VivaLaVidad/OpsPilot)** — 服务端：企业级受控多智能体后端、CAS 乐观锁与 JSON-RPC 2.0 `MCP` 服务端（328 tests ✅）
