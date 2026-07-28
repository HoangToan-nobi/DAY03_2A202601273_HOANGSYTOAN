import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent import ReActAgent
from src.agent.agent_v2 import ReActAgentV2
from src.tools.tools import check_stock


class ScriptedLLM:
    model_name = "scripted-ablation-model"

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
    }
]


CASES = [
    {
        "name": "strict_json_args",
        "responses": [
            'Thought: Need stock.\nAction: check_stock({"item_name": "iPhone"})',
            "Thought: I have evidence.\nFinal Answer: stock checked.",
        ],
        "expected_v1": "final",
        "expected_v2": "final",
    },
    {
        "name": "python_single_quote_args",
        "responses": [
            "Thought: Need stock.\nAction: check_stock({'item_name': 'iPhone'})",
            "Thought: I have evidence.\nFinal Answer: stock checked.",
        ],
        "expected_v1": "parse_error",
        "expected_v2": "final",
    },
]


def run_agent(agent_cls, responses):
    llm = ScriptedLLM(responses)
    agent = agent_cls(llm=llm, tools=TOOLS, max_steps=2)
    answer = agent.run("Can I buy an iPhone?")
    status = "fallback" if "could not complete" in answer.lower() else "final"
    tool_success = any('"ok": true' in call["prompt"] for call in llm.calls[1:])
    parse_error = any('"error": "parse_error"' in call["prompt"] for call in llm.calls[1:])
    return {
        "status": status,
        "answer": answer,
        "llm_calls": len(llm.calls),
        "tool_success": tool_success,
        "parse_error": parse_error,
    }


def main():
    results = []
    for case in CASES:
        v1 = run_agent(ReActAgent, case["responses"])
        v2 = run_agent(ReActAgentV2, case["responses"])
        results.append(
            {
                "case": case["name"],
                "v1": v1,
                "v2": v2,
                "expected_v1": case["expected_v1"],
                "expected_v2": case["expected_v2"],
                "v2_improved": (not v1["tool_success"]) and v2["tool_success"],
            }
        )

    summary = {
        "case_count": len(results),
        "v2_improvements": sum(1 for row in results if row["v2_improved"]),
        "results": results,
    }

    output_path = PROJECT_ROOT / "artifacts" / "evaluation" / "ablation_results.json"
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
