import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv():
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_v2 import ReActAgentV2
from src.core.ollama_provider import OllamaProvider
from src.tools.tools import calculate_order_total, calc_shipping, check_stock, estimate_tax, get_discount

try:
    from src.core.deepseek_provider import DeepSeekProvider
except ModuleNotFoundError:
    DeepSeekProvider = None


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


def main():
    load_dotenv()
    provider_name = os.getenv("LIVE_PROVIDER", "ollama").lower()
    if provider_name == "deepseek":
        if DeepSeekProvider is None:
            raise RuntimeError("Install the optional 'openai' package to use LIVE_PROVIDER=deepseek.")
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        provider = DeepSeekProvider(
            model_name=model,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            timeout=int(os.getenv("DEEPSEEK_TIMEOUT", "120")),
        )
        provider_label = f"DeepSeek ({model})"
    elif provider_name == "ollama":
        model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        provider = OllamaProvider(
            model_name=model,
            base_url=base_url,
            timeout=int(os.getenv("OLLAMA_TIMEOUT", "300")),
            num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "256")),
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
            keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
        )
        provider_label = f"Ollama ({model})"
    else:
        raise ValueError("LIVE_PROVIDER must be ollama or deepseek.")

    max_steps = int(os.getenv("LIVE_MAX_STEPS", "3" if provider_name == "ollama" else "4"))
    agent = ReActAgentV2(llm=provider, tools=TOOLS, max_steps=max_steps)

    query = os.getenv("LIVE_DEMO_QUERY", "Can I buy an iPhone? Check stock before answering.")
    print(f"Provider: {provider_label}")
    print(f"Query: {query}")
    print("\n--- Agent Answer ---")
    print(agent.run(query))


if __name__ == "__main__":
    main()
