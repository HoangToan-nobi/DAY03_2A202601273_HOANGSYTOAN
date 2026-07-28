from typing import Any, Dict


CHATBOT_SYSTEM_PROMPT = """
You are a customer-support chatbot for an e-commerce store.
Answer static policy and FAQ questions directly when the answer is general.
For order totals, stock, coupon validity, shipping cost, or any other live data,
do not invent numbers or claim that an action has been completed.
If the user asks for live or transactional information, explain that you need
tool-backed data before giving a final numeric answer.
""".strip()


class ChatbotBaseline:
    """A one-call LLM chatbot baseline with no tool access."""

    def __init__(self, llm: Any, system_prompt: str = CHATBOT_SYSTEM_PROMPT):
        self.llm = llm
        self.system_prompt = system_prompt

    def run(self, user_input: str) -> Dict[str, Any]:
        """Generate one response without invoking tools or an agent loop."""
        raw_response = self.llm.generate(user_input, system_prompt=self.system_prompt)
        content = self._extract_content(raw_response)

        return {
            "content": content,
            "llm_calls": 1,
            "tool_calls": 0,
            "raw_response": raw_response,
        }

    @staticmethod
    def _extract_content(raw_response: Any) -> str:
        if isinstance(raw_response, dict):
            return str(raw_response.get("content", ""))
        return str(raw_response)
