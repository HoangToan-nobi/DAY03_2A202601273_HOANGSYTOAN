from src.agent.agent import ReActAgent
from src.tools.tools import calc_shipping, check_stock, get_discount


class ScriptedLLM:
    model_name = "scripted-test-model"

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
]


def test_react_agent_calls_three_tools_then_returns_final_answer():
    llm = ScriptedLLM(
        [
            'Thought: Need product price and stock.\nAction: check_stock({"item_name": "iPhone"})',
            'Thought: Need coupon validity.\nAction: get_discount({"coupon_code": "WINNER"})',
            'Thought: Need shipping cost.\nAction: calc_shipping({"weight": 0.8, "destination": "Hanoi"})',
            "Thought: I have all evidence.\nFinal Answer: Total is 45,038,000 VND.",
        ]
    )
    agent = ReActAgent(llm=llm, tools=TOOLS, max_steps=5)

    answer = agent.run(
        "I want to buy 2 iPhones using code 'WINNER' and ship to Hanoi. "
        "The package weight is 0.8 kg. Total?"
    )

    assert answer == "Total is 45,038,000 VND."
    assert len(llm.calls) == 4
    assert '"price": 25000000' in llm.calls[1]["prompt"]
    assert '"discount_percent": 10' in llm.calls[2]["prompt"]
    assert '"shipping_cost": 38000' in llm.calls[3]["prompt"]


def test_react_agent_puts_observation_back_into_next_prompt():
    llm = ScriptedLLM(
        [
            'Thought: Need stock.\nAction: check_stock({"item_name": "iPad"})',
            "Thought: I saw the stock observation.\nFinal Answer: iPad is available.",
        ]
    )
    agent = ReActAgent(llm=llm, tools=TOOLS, max_steps=3)

    answer = agent.run("Can I buy an iPad?")

    assert answer == "iPad is available."
    assert len(llm.calls) == 2
    assert "Observation:" in llm.calls[1]["prompt"]
    assert '"item_name": "iPad"' in llm.calls[1]["prompt"]
    assert '"status": "in_stock"' in llm.calls[1]["prompt"]


def test_react_agent_returns_safe_fallback_after_max_steps():
    llm = ScriptedLLM(
        [
            'Thought: Output is malformed.\nAction: check_stock({"item_name": "iPhone"',
            'Thought: Still malformed.\nAction: get_discount({"coupon_code": "WINNER"',
        ]
    )
    agent = ReActAgent(llm=llm, tools=TOOLS, max_steps=2)

    answer = agent.run("Calculate my total.")

    assert answer == "I could not complete the task safely within the step limit."
    assert len(llm.calls) == 2
