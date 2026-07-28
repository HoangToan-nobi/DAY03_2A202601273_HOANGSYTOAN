# Group Report: Lab 3 - Production-Grade Agentic System

- **Team Name**: Nhóm Lab 3 - ReAct Agent
- **Team Members**: Hoàng Sỹ Toàn (2A202601273), Đỗ Thái Dương (2A202601331), Nguyễn Phương Linh (2A202601355)
- **Deployment Date**: 2026-07-28

---

## 1. Executive Summary

This lab compares a one-call chatbot baseline with a ReAct Agent for an e-commerce assistant. The chatbot is appropriate for static FAQ questions, while the Agent is better for grounded multi-step tasks that require tool evidence.

- **Evaluation Set**: 5 deterministic test cases.
- **Agent Success Rate**: 100% (`5/5`) on the scripted evaluation.
- **Chatbot Success Rate**: 40% (`2/5`) because it safely falls back on the 3 live-data purchase cases.
- **Key Outcome**: The Agent solved all multi-step purchase cases by using tool observations, while the chatbot avoided hallucinating unsupported totals.

---

## 2. System Architecture & Tooling

### 2.1 ReAct Loop Implementation

```mermaid
flowchart LR
    U["User query"] --> A["ReActAgentV2"]
    A --> L["LLM Provider / ScriptedLLM"]
    L --> P["parse_action / parse_final_answer"]
    P --> R["Tool registry"]
    R --> T["Tool function"]
    T --> O["Observation JSON"]
    O --> A
    A --> F["Final Answer or Safe Fallback"]
    A --> G["Telemetry logs"]
```

The application, not the model, inserts each `Observation`. The loop stops when a valid `Final Answer` is produced or when `max_steps` is reached.

### 2.2 Tool Definitions

| Tool Name | Input Format | Use Case |
| :--- | :--- | :--- |
| `check_stock` | `{"item_name": "iPhone"}` | Return price, stock status, and item weight. |
| `get_discount` | `{"coupon_code": "WINNER"}` | Validate coupon and return discount percent. |
| `calc_shipping` | `{"weight": 0.8, "destination": "Hanoi"}` | Calculate shipping cost and delivery estimate. |
| `estimate_tax` | `{"amount": 100000, "country_code": "VN"}` | Estimate VAT or sales tax for a supported country. |
| `calculate_order_total` | `{"unit_price": 25000000, "quantity": 2, "discount_percent": 10, "shipping_cost": 38000}` | Calculate exact final total from grounded observations. |

### 2.3 Tool Design Evolution

The tool layer was designed separately from the Agent so that tool failures could be isolated before debugging the ReAct loop.

| Stage | Decision | Evidence |
| :--- | :--- | :--- |
| v0 - Idea | Start with one broad purchase helper. | Rejected because `solve_everything()` would hide stock, coupon, and shipping errors from the trace. |
| v1 - Separated tools | Split into `check_stock`, `get_discount`, and `calc_shipping`. | Each tool does one job and can be tested independently in `tests/test_tools.py`. |
| v2 - Structured contract | Standardize success/error shape with `ok`, `data`, `error`, and `message`. | Agent can treat business errors as Observations instead of Python crashes. |
| v3 - Deterministic tests | Hardcode catalog, coupons, and shipping table. | Same input returns same output; this supports reliable scripted evaluation. |
| v4 - Exact totals | Add `calculate_order_total` after stock, coupon, and shipping observations. | Prevents the LLM from doing arithmetic in free text and makes purchase totals reproducible. |

Tool contract principles:

- **Name**: unique verb phrase matching the action.
- **Input schema**: explicit JSON object arguments.
- **Output schema**: structured success or structured business error.
- **Error semantics**: invalid input, not found, and unsupported destination are distinguishable.
- **Side effects**: all tools are read-only.
- **Safety**: no API key, PII, or external network call inside tools.

### 2.4 LLM Providers Used

- **Deterministic evaluation**: `ScriptedLLM`, no API/model call.
- **Available live providers in repo**: OpenAI, Gemini, local GGUF, Ollama, and DeepSeek.
- **Demo routing**: `scripts/run_demo_ui.py` lets the user choose Agent V1/V2 plus Scripted, Ollama `qwen3:8b`/`qwen3:14b`, or DeepSeek `deepseek-chat`/`deepseek-reasoner`.

---

## 3. Telemetry & Performance Dashboard

Artifacts:

- `artifacts/evaluation/raw_results.json`
- `artifacts/evaluation/summary.json`
- `artifacts/traces/success_trace_case3.json`
- `artifacts/traces/failed_trace_v1.json`
- `artifacts/traces/recovered_trace_v2.json`

Metrics from deterministic evaluation:

| Metric | Value |
| :--- | :---: |
| Case count | 5 |
| Agent success rate | 100% |
| Chatbot success rate | 40% |
| Chatbot safe-fallback rate | 60% |
| Average Agent steps | 2.8 |
| Average Agent tool calls | 1.8 |
| Agent wins | 3 |
| Draws | 2 |
| Agent total tokens | 766 |
| Chatbot total tokens | 135 |
| Agent cost estimate | $0.00766 |
| Chatbot cost estimate | $0.00135 |
| Average Agent latency | 210 ms |
| Average Chatbot latency | 75 ms |

---

## 4. Root Cause Analysis - Failure Trace

### Case Study: Malformed Tool Arguments

- **Input**: `Can I buy an iPhone?`
- **Expected path**: `check_stock`
- **V1 actual path**: no tool call completed
- **First divergence**: Step 1 parser failed before tool execution.
- **Error class**: Parser
- **V1 LLM output**:

```text
Thought: Need stock.
Action: check_stock({'item_name': 'iPhone'})
```

- **Root Cause**: V1 accepted only strict JSON arguments. The model emitted a Python-style dict with single quotes.
- **Smallest Fix**: Agent V2 keeps strict JSON first, then uses `ast.literal_eval()` as a safe fallback for dict-shaped arguments.
- **Regression Test**: `tests/test_agent_recovery.py`
- **Before/After**:
  - V1: safe fallback, `0` tool calls completed.
  - V2: parsed action, called `check_stock`, returned final answer.

---

## 5. Ablation Studies & Experiments

### Experiment 1: Chatbot Baseline vs ReAct Agent

| Case | Chatbot Result | Agent Result | Winner |
| :--- | :--- | :--- | :--- |
| Return policy | Correct | Correct | Draw |
| Working hours | Correct | Correct | Draw |
| 2 iPhones + WINNER + Hanoi | Safe fallback | Correct grounded total | Agent |
| MacBook out of stock | Safe fallback | Correctly blocks purchase | Agent |
| iPad + invalid LEGACY + Saigon | Safe fallback | Correct grounded total without discount | Agent |

### Experiment 2: Agent V1 vs Agent V2 Parser

| Version | Malformed args handling | Outcome |
| :--- | :--- | :--- |
| V1 | Strict JSON only | Parse error -> safe fallback |
| V2 | JSON first, safe literal fallback | Tool call recovered |

Artifact: `artifacts/evaluation/ablation_results.json`

---

## 6. Bonus Evidence

| Bonus Category | Evidence | Points Target |
| :--- | :--- | :---: |
| Extra Monitoring | Token, latency, cost, and completion/prompt ratio in `summary.json`. | +3 |
| Extra Tools | Added `estimate_tax` and `calculate_order_total` with deterministic tests. | +2 |
| Failure Handling | Added malformed args, unknown tool, and missing arguments recovery tests. | +3 |
| Live System Demo | `scripts/run_live_demo.py` and `scripts/run_demo_ui.py` work with Scripted, Ollama, DeepSeek, and a visible V1-vs-V2 parser recovery scenario. | +5 |
| Ablation Experiments | `scripts/run_ablation.py` compares V1 vs V2 parser behavior. | +2 |

Live demo result:

```text
Provider: Ollama (qwen3:8b)
Query: Can I buy an iPhone? Check stock before answering.
Final Answer: Yes, the iPhone is available for purchase. There are 15 units in stock.
```

---

## 7. Production Readiness Review

- **Security**: `.env`, `.venv/`, `logs/`, and `models/` are ignored. Traces contain no API keys or PII.
- **Guardrails**: `max_steps` prevents infinite loops; repeated-action guard prevents duplicate tool loops.
- **Reliability**: Unit tests cover chatbot baseline, tools, ReAct loop, and Agent V2 recovery.
- **Scaling**: A production version should add schema validation, rate limits, persistent trace storage, and DeepSeek/OpenAI/Gemini live provider routing behind the same provider interface.

---

## Reproduction Commands

```bash
python -m pytest -q
python scripts/run_lab_evaluation.py
python scripts/run_ablation.py
python scripts/run_live_demo.py
python scripts/run_demo_ui.py
```
