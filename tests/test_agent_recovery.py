from src.agent.agent import ReActAgent
from src.agent.agent_v2 import ReActAgentV2
from src.tools.tools import check_stock


class ScriptedLLM:
    model_name = "scripted-recovery-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, prompt, system_prompt=None):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if not self.responses:
            return {"content": "Thought: no response left.\nFinal Answer: no response left"}
        return {"content": self.responses.pop(0)}


TOOLS = [
    {
        "name": "check_stock",
        "description": "Check catalog price, stock, and weight for a product.",
        "example": {"item_name": "iPhone"},
        "func": check_stock,
    }
]


def test_v1_fails_to_recover_from_python_style_single_quote_args():
    llm = ScriptedLLM(
        [
            "Thought: Need stock.\nAction: check_stock({'item_name': 'iPhone'})",
        ]
    )
    agent = ReActAgent(llm=llm, tools=TOOLS, max_steps=1)

    answer = agent.run("Can I buy an iPhone?")

    assert answer == "I could not complete the task safely within the step limit."


def test_v2_recovers_from_python_style_single_quote_args():
    llm = ScriptedLLM(
        [
            "Thought: Need stock.\nAction: check_stock({'item_name': 'iPhone'})",
            "Thought: I have stock evidence.\nFinal Answer: iPhone is in stock with 15 units.",
        ]
    )
    agent = ReActAgentV2(llm=llm, tools=TOOLS, max_steps=3)

    answer = agent.run("Can I buy an iPhone?")

    assert answer == "iPhone is in stock with 15 units."
    assert len(llm.calls) == 2
    assert "Observation:" in llm.calls[1]["prompt"]
    assert '"stock": 15' in llm.calls[1]["prompt"]


def test_v2_handles_unknown_tool_with_structured_observation():
    llm = ScriptedLLM(
        [
            'Thought: Need product search.\nAction: search_product({"q": "iPhone"})',
            "Thought: The tool does not exist, so I should use a safe fallback.\nFinal Answer: I cannot use an unavailable tool.",
        ]
    )
    agent = ReActAgentV2(llm=llm, tools=TOOLS, max_steps=3)

    answer = agent.run("Search for an iPhone.")

    assert answer == "I cannot use an unavailable tool."
    assert len(llm.calls) == 2
    assert '"error": "unknown_tool"' in llm.calls[1]["prompt"]
    assert '"available_tools": ["check_stock"]' in llm.calls[1]["prompt"]


def test_v2_handles_missing_arguments_with_structured_observation():
    llm = ScriptedLLM(
        [
            "Thought: Need stock but forgot args.\nAction: check_stock({})",
            "Thought: The tool reported missing arguments.\nFinal Answer: I need an item name before checking stock.",
        ]
    )
    agent = ReActAgentV2(llm=llm, tools=TOOLS, max_steps=3)

    answer = agent.run("Can I buy it?")

    assert answer == "I need an item name before checking stock."
    assert len(llm.calls) == 2
    assert '"error": "invalid_arguments"' in llm.calls[1]["prompt"]
