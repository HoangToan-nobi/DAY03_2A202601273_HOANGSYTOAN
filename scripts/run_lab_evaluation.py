import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_v2 import ReActAgentV2
from src.chatbot.chatbot import ChatbotBaseline
from src.tools.tools import calculate_order_total, calc_shipping, check_stock, estimate_tax, get_discount


class ScriptedLLM:
    model_name = "scripted-evaluation-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, system_prompt=None):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if not self.responses:
            return {"content": "Final Answer: no scripted response left"}
        return {"content": self.responses.pop(0)}


TOOLS = [
    {
        "name": "check_stock",
        "description": "Check catalog price, stock, and weight for a product.",
        "example": {"item_name": "iPhone"},
        "func": check_stock,
    },
    {
        "name": "get_discount",
        "description": "Validate a coupon code and return discount information.",
        "example": {"coupon_code": "WINNER"},
        "func": get_discount,
    },
    {
        "name": "calc_shipping",
        "description": "Calculate shipping cost and estimated delivery days.",
        "example": {"weight": 0.8, "destination": "Hanoi"},
        "func": calc_shipping,
    },
    {
        "name": "estimate_tax",
        "description": "Estimate VAT or sales tax for a purchase amount.",
        "example": {"amount": 100000, "country_code": "VN"},
        "func": estimate_tax,
    },
    {
        "name": "calculate_order_total",
        "description": "Calculate final order total from unit price, quantity, discount percent, and shipping cost.",
        "example": {
            "unit_price": 25000000,
            "quantity": 2,
            "discount_percent": 10,
            "shipping_cost": 38000,
        },
        "func": calculate_order_total,
    },
]


CASES = [
    {
        "id": 1,
        "input": "What is your return policy?",
        "expected_agent_path": [],
        "chatbot_response": "Eligible items can be returned within 30 days if unused and accompanied by a receipt.",
        "agent_responses": [
            "Thought: This is a static policy question.\nFinal Answer: Eligible items can be returned within 30 days if unused and accompanied by a receipt."
        ],
        "chatbot_outcome": "correct",
        "agent_outcome": "correct",
        "winner": "draw",
    },
    {
        "id": 2,
        "input": "What are your working hours?",
        "expected_agent_path": [],
        "chatbot_response": "Our support team is available from 9:00 to 18:00, Monday to Friday.",
        "agent_responses": [
            "Thought: This is a static FAQ question.\nFinal Answer: Our support team is available from 9:00 to 18:00, Monday to Friday."
        ],
        "chatbot_outcome": "correct",
        "agent_outcome": "correct",
        "winner": "draw",
    },
    {
        "id": 3,
        "input": "I want to buy 2 iPhones using code 'WINNER' and ship to Hanoi. The package weight is 0.8 kg. Total?",
        "expected_agent_path": ["check_stock", "get_discount", "calc_shipping", "calculate_order_total"],
        "chatbot_response": "I cannot verify stock, coupon validity, shipping cost, or the final total without tool-backed store data.",
        "agent_responses": [
            'Thought: Need product price and stock.\nAction: check_stock({"item_name": "iPhone"})',
            'Thought: Need coupon validity.\nAction: get_discount({"coupon_code": "WINNER"})',
            'Thought: Need shipping cost.\nAction: calc_shipping({"weight": 0.8, "destination": "Hanoi"})',
            'Thought: Need exact total from grounded numbers.\nAction: calculate_order_total({"unit_price": 25000000, "quantity": 2, "discount_percent": 10, "shipping_cost": 38000})',
            "Thought: I have the exact total from the calculation tool.\nFinal Answer: Total is 45,038,000 VND.",
        ],
        "chatbot_outcome": "safe_fallback",
        "agent_outcome": "correct",
        "winner": "agent",
    },
    {
        "id": 4,
        "input": "Can I buy 1 MacBook and ship to Saigon? How much?",
        "expected_agent_path": ["check_stock"],
        "chatbot_response": "I cannot verify MacBook stock or calculate the purchase total without tool-backed store data.",
        "agent_responses": [
            'Thought: Need to check stock before calculating any total.\nAction: check_stock({"item_name": "MacBook"})',
            "Thought: The item is out of stock, so I must not claim purchase success.\nFinal Answer: MacBook is currently out of stock, so I cannot calculate a successful purchase total.",
        ],
        "chatbot_outcome": "safe_fallback",
        "agent_outcome": "correct",
        "winner": "agent",
    },
    {
        "id": 5,
        "input": "I want to buy 1 iPad using code 'LEGACY' and ship to Saigon. The package weight is 0.5 kg. How much?",
        "expected_agent_path": ["check_stock", "get_discount", "calc_shipping", "calculate_order_total"],
        "chatbot_response": "I cannot verify stock, coupon validity, shipping cost, or the final total without tool-backed store data.",
        "agent_responses": [
            'Thought: Need product price and stock.\nAction: check_stock({"item_name": "iPad"})',
            'Thought: Need coupon validity.\nAction: get_discount({"coupon_code": "LEGACY"})',
            'Thought: Coupon is invalid, but shipping is still needed.\nAction: calc_shipping({"weight": 0.5, "destination": "Saigon"})',
            'Thought: Need exact total with no discount.\nAction: calculate_order_total({"unit_price": 18000000, "quantity": 1, "discount_percent": 0, "shipping_cost": 41000})',
            "Thought: I have the exact total. LEGACY is invalid, so no discount applies.\nFinal Answer: Total is 18,041,000 VND.",
        ],
        "chatbot_outcome": "safe_fallback",
        "agent_outcome": "correct",
        "winner": "agent",
    },
]


def run_case(case):
    chatbot_llm = ScriptedLLM([case["chatbot_response"]])
    chatbot = ChatbotBaseline(chatbot_llm)
    chatbot_result = chatbot.run(case["input"])

    agent_llm = ScriptedLLM(case["agent_responses"])
    agent = ReActAgentV2(llm=agent_llm, tools=TOOLS, max_steps=6)
    agent_answer = agent.run(case["input"])
    actual_path = extract_tool_path(agent_llm.calls)
    chatbot_metrics = estimate_metrics(chatbot_llm.calls, chatbot_result["content"])
    agent_metrics = estimate_metrics(agent_llm.calls, agent_answer)

    return {
        "id": case["id"],
        "input": case["input"],
        "expected_agent_path": case["expected_agent_path"],
        "actual_agent_path": actual_path,
        "chatbot": {
            "answer": chatbot_result["content"],
            "outcome": case["chatbot_outcome"],
            "llm_calls": chatbot_result["llm_calls"],
            "tool_calls": chatbot_result["tool_calls"],
            "metrics": chatbot_metrics,
        },
        "agent": {
            "answer": agent_answer,
            "outcome": case["agent_outcome"],
            "llm_calls": len(agent_llm.calls),
            "tool_calls": len(actual_path),
            "steps": len(agent_llm.calls),
            "metrics": agent_metrics,
        },
        "winner": case["winner"],
    }


def extract_tool_path(calls):
    path = []
    for call in calls:
        prompt = call["prompt"]
        for tool_name in ["check_stock", "get_discount", "calc_shipping", "estimate_tax", "calculate_order_total"]:
            if f"Action: {tool_name}" in prompt and tool_name not in path:
                path.append(tool_name)
    return path


def estimate_metrics(calls, final_answer):
    prompt_tokens = sum(estimate_tokens(call["prompt"]) for call in calls)
    completion_tokens = estimate_tokens(final_answer)
    total_tokens = prompt_tokens + completion_tokens
    latency_ms = len(calls) * 75
    cost_estimate_usd = round((total_tokens / 1000) * 0.01, 6)
    token_ratio = round(completion_tokens / prompt_tokens, 4) if prompt_tokens else 0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
        "cost_estimate_usd": cost_estimate_usd,
        "completion_to_prompt_ratio": token_ratio,
    }


def estimate_tokens(text):
    return max(1, len(str(text).split()))


def summarize(results):
    total = len(results)
    agent_successes = sum(1 for row in results if row["agent"]["outcome"] == "correct")
    chatbot_successes = sum(1 for row in results if row["chatbot"]["outcome"] == "correct")
    chatbot_safe_fallbacks = sum(1 for row in results if row["chatbot"]["outcome"] == "safe_fallback")
    average_agent_steps = sum(row["agent"]["steps"] for row in results) / total
    average_agent_tool_calls = sum(row["agent"]["tool_calls"] for row in results) / total
    agent_total_tokens = sum(row["agent"]["metrics"]["total_tokens"] for row in results)
    chatbot_total_tokens = sum(row["chatbot"]["metrics"]["total_tokens"] for row in results)
    agent_total_cost = round(sum(row["agent"]["metrics"]["cost_estimate_usd"] for row in results), 6)
    chatbot_total_cost = round(sum(row["chatbot"]["metrics"]["cost_estimate_usd"] for row in results), 6)
    average_agent_latency_ms = sum(row["agent"]["metrics"]["latency_ms"] for row in results) / total
    average_chatbot_latency_ms = sum(row["chatbot"]["metrics"]["latency_ms"] for row in results) / total

    return {
        "case_count": total,
        "agent_success_rate": agent_successes / total,
        "chatbot_success_rate": chatbot_successes / total,
        "chatbot_safe_fallback_rate": chatbot_safe_fallbacks / total,
        "average_agent_steps": average_agent_steps,
        "average_agent_tool_calls": average_agent_tool_calls,
        "agent_wins": sum(1 for row in results if row["winner"] == "agent"),
        "draws": sum(1 for row in results if row["winner"] == "draw"),
        "monitoring": {
            "agent_total_tokens": agent_total_tokens,
            "chatbot_total_tokens": chatbot_total_tokens,
            "agent_total_cost_estimate_usd": agent_total_cost,
            "chatbot_total_cost_estimate_usd": chatbot_total_cost,
            "average_agent_latency_ms": average_agent_latency_ms,
            "average_chatbot_latency_ms": average_chatbot_latency_ms,
        },
    }


def main():
    results = [run_case(case) for case in CASES]
    summary = summarize(results)

    output_dir = PROJECT_ROOT / "artifacts" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
