from src.chatbot.chatbot import CHATBOT_SYSTEM_PROMPT, ChatbotBaseline


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, prompt, system_prompt=None):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        return {"content": self.response}


def test_baseline_answers_static_faq_with_one_llm_call_and_no_tools():
    llm = FakeLLM(
        "You can return eligible items within 30 days if they are unused and include the receipt."
    )
    chatbot = ChatbotBaseline(llm)

    result = chatbot.run("What is your return policy?")

    assert result["llm_calls"] == 1
    assert result["tool_calls"] == 0
    assert len(llm.calls) == 1
    assert llm.calls[0]["system_prompt"] == CHATBOT_SYSTEM_PROMPT
    assert "return" in result["content"].lower()


def test_baseline_safe_fallback_for_multistep_live_purchase_question():
    fallback = (
        "I cannot verify stock, coupon validity, shipping cost, or the final total "
        "without tool-backed store data."
    )
    llm = FakeLLM(fallback)
    chatbot = ChatbotBaseline(llm)

    result = chatbot.run(
        "I want to buy 2 iPhones using code 'WINNER' and ship to Hanoi. "
        "The package weight is 0.8 kg. Total?"
    )

    assert result["llm_calls"] == 1
    assert result["tool_calls"] == 0
    assert len(llm.calls) == 1
    assert "without tool-backed" in result["content"]
    assert "45,038,000" not in result["content"]
