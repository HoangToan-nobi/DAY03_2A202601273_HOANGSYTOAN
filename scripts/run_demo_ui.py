import html
import json
import os
import re
import sys
import time
import requests
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv():
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent import ReActAgent
from src.agent.agent_v2 import ReActAgentV2
from src.chatbot.chatbot import ChatbotBaseline
from src.core.ollama_provider import OllamaProvider
from src.tools.tools import (
    calculate_order_total,
    calculate_inventory_total,
    calc_shipping,
    check_stock,
    compare_products,
    estimate_tax,
    get_discount,
    get_policy,
    get_product_details,
    list_payment_methods,
    search_products,
    track_order,
)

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
        "name": "search_products",
        "description": "Search products by name, category, or tag.",
        "example": {"query": "ios", "in_stock_only": True},
        "func": search_products,
    },
    {
        "name": "get_product_details",
        "description": "Return category, warranty, tags, weight, price, and stock for one product.",
        "example": {"item_name": "iPad"},
        "func": get_product_details,
    },
    {
        "name": "compare_products",
        "description": "Compare multiple products by price, stock, warranty, and weight.",
        "example": {"item_names": ["iPhone", "iPad"]},
        "func": compare_products,
    },
    {
        "name": "get_discount",
        "description": "Validate a coupon code and return discount information.",
        "example": {"coupon_code": "WINNER"},
        "func": get_discount,
    },
    {
        "name": "get_policy",
        "description": "Retrieve return, warranty, shipping, or working-hours policy.",
        "example": {"policy_type": "return"},
        "func": get_policy,
    },
    {
        "name": "calc_shipping",
        "description": "Calculate shipping cost and estimated delivery days.",
        "example": {"weight": 0.8, "destination": "Hanoi"},
        "func": calc_shipping,
    },
    {
        "name": "list_payment_methods",
        "description": "List supported payment methods and fees.",
        "example": {},
        "func": list_payment_methods,
    },
    {
        "name": "track_order",
        "description": "Return deterministic order status for demo order IDs.",
        "example": {"order_id": "A1001"},
        "func": track_order,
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
    {
        "name": "calculate_inventory_total",
        "description": "Calculate the total cost to buy every unit currently in stock.",
        "example": {"in_stock_only": True},
        "func": calculate_inventory_total,
    },
]

CHAT_HISTORY = []


class ScriptedLLM:
    model_name = "scripted-ui-model"

    def __init__(self, responses, fallback_response=None):
        self.responses = list(responses)
        self.fallback_response = fallback_response or (
            "Thought: No scripted response left.\nFinal Answer: I cannot continue."
        )

    def generate(self, prompt, system_prompt=None):
        if not self.responses:
            return {"content": self.fallback_response}
        return {"content": self.responses.pop(0)}


def scripted_responses(query, agent_version="v2", scenario="checkout"):
    text = query.lower()
    wants_inventory_total = any(phrase in text for phrase in ["số tiền", "so tien", "phải trả", "phai tra", "tổng tiền", "tong tien", "bao nhiêu tiền", "bao nhieu tien"]) and any(
        phrase in text for phrase in ["mua hết", "mua het", "hết sản phẩm", "het san pham", "trong kho", "inventory"]
    )
    if wants_inventory_total:
        return [
            'Thought: Cần tính tổng tiền để mua toàn bộ sản phẩm còn hàng trong kho.\nAction: calculate_inventory_total({"in_stock_only": true})',
            "Thought: Đã có tổng tiền inventory từ tool.\nFinal Answer: Tổng tiền mua hết sản phẩm trong kho sẽ được tính theo Observation.",
        ]

    if any(phrase in text for phrase in ["tất cả sản phẩm", "tat ca san pham", "sản phẩm trong kho", "san pham trong kho"]):
        return [
            'Thought: Cần liệt kê các sản phẩm đang còn trong kho từ catalog.\nAction: search_products({"query": "*", "in_stock_only": true})',
            "Thought: Đã có danh sách sản phẩm còn hàng từ tool.\nFinal Answer: Các sản phẩm còn hàng sẽ được liệt kê theo Observation.",
        ]

    if scenario == "parser_recovery":
        if agent_version == "v1":
            return [
                "Thought: Cần kiểm tra tồn kho iPhone.\nAction: check_stock({'item_name': 'iPhone'})",
                "Thought: Vẫn cần kiểm tra tồn kho.\nAction: check_stock({'item_name': 'iPhone'})",
                "Thought: Parser vẫn chưa nhận args.\nAction: check_stock({'item_name': 'iPhone'})",
                "Thought: Chưa có Observation hợp lệ.\nAction: check_stock({'item_name': 'iPhone'})",
                "Thought: Không có bằng chứng tool.\nAction: check_stock({'item_name': 'iPhone'})",
                "Thought: Không thể hoàn tất an toàn.\nAction: check_stock({'item_name': 'iPhone'})",
            ]
        final_answer = (
            "Thought: V2 đã parse được args single quote và nhận Observation từ tool.\n"
            "Final Answer: iPhone đang còn 15 sản phẩm trong kho, nên có thể mua."
        )
        return [
            "Thought: Cần kiểm tra tồn kho iPhone.\nAction: check_stock({'item_name': 'iPhone'})",
            final_answer,
        ]

    if scenario == "product_advice":
        return [
            'Thought: Cần tìm các sản phẩm iOS còn hàng trước khi tư vấn.\nAction: search_products({"query": "ios", "in_stock_only": true})',
            'Thought: Cần xem chi tiết iPhone để biết giá, bảo hành và tags.\nAction: get_product_details({"item_name": "iPhone"})',
            'Thought: Cần xem chi tiết iPad để so sánh công bằng.\nAction: get_product_details({"item_name": "iPad"})',
            'Thought: Cần so sánh iPhone và iPad bằng tool thay vì đoán.\nAction: compare_products({"item_names": ["iPhone", "iPad"]})',
            "Thought: Đã có search, details và comparison từ tool.\nFinal Answer: Nếu ưu tiên thiết bị di động/camera thì chọn iPhone; nếu ưu tiên màn hình lớn để học/vẽ thì chọn iPad. iPad rẻ hơn, còn iPhone có stock cao hơn.",
        ]

    if scenario == "stock_block" or "macbook" in text:
        return [
            'Thought: Cần kiểm tra tồn kho trước khi hứa mua hàng.\nAction: check_stock({"item_name": "MacBook"})',
            "Thought: MacBook đã hết hàng, nên không được báo mua thành công.\nFinal Answer: MacBook hiện đã hết hàng, nên mình không thể hoàn tất đơn mua này.",
        ]
    if scenario == "coupon_invalid" or "ipad" in text:
        return [
            'Thought: Cần kiểm tra giá và tồn kho iPad.\nAction: check_stock({"item_name": "iPad"})',
            'Thought: Cần kiểm tra mã giảm giá LEGACY.\nAction: get_discount({"coupon_code": "LEGACY"})',
            'Thought: Coupon không hợp lệ, nhưng vẫn cần tính phí giao hàng.\nAction: calc_shipping({"weight": 0.5, "destination": "Saigon"})',
            'Thought: Cần tính tổng chính xác bằng tool.\nAction: calculate_order_total({"unit_price": 18000000, "quantity": 1, "discount_percent": 0, "shipping_cost": 41000})',
            "Thought: Đã có tổng tiền từ tool tính toán. LEGACY không hợp lệ nên không giảm giá.\nFinal Answer: Tổng tiền là 18,041,000 VND.",
        ]
    return [
        'Thought: Cần kiểm tra giá và tồn kho iPhone.\nAction: check_stock({"item_name": "iPhone"})',
        'Thought: Cần kiểm tra mã giảm giá WINNER.\nAction: get_discount({"coupon_code": "WINNER"})',
        'Thought: Cần tính phí giao hàng tới Hà Nội.\nAction: calc_shipping({"weight": 0.8, "destination": "Hanoi"})',
        'Thought: Cần tính tổng chính xác bằng tool.\nAction: calculate_order_total({"unit_price": 25000000, "quantity": 2, "discount_percent": 10, "shipping_cost": 38000})',
        "Thought: Đã có tổng tiền từ tool tính toán.\nFinal Answer: Tổng tiền là 45,038,000 VND.",
    ]


def scripted_chatbot_response(query, scenario="checkout"):
    text = query.lower()
    if "return" in text or "đổi trả" in text:
        return "Bạn có thể đổi trả sản phẩm đủ điều kiện trong 30 ngày nếu sản phẩm chưa sử dụng và còn hóa đơn."
    if "working hours" in text or "giờ làm" in text:
        return "Bộ phận hỗ trợ làm việc từ 9:00 đến 18:00, thứ Hai đến thứ Sáu."
    if scenario in {"checkout", "coupon_invalid"} or any(word in text for word in ["tổng", "mua", "ship", "giao", "coupon", "mã"]):
        return (
            "Mình chưa thể xác minh tồn kho, mã giảm giá, phí giao hàng hoặc tổng tiền vì chatbot baseline "
            "không có quyền gọi tool. Cần agent có tool evidence để trả lời chính xác."
        )
    if scenario == "product_advice":
        return (
            "Mình có thể đưa lời khuyên chung, nhưng không thể xác minh danh mục, tồn kho, bảo hành "
            "hoặc so sánh sản phẩm nếu không gọi tool."
        )
    if scenario == "stock_block":
        return "Mình chưa thể xác minh tồn kho MacBook vì chatbot baseline không có quyền gọi công cụ kiểm tra kho."
    return "Mình có thể trả lời câu hỏi chung, nhưng không thể xác minh dữ liệu live nếu không có tool."


def extract_content(raw_response):
    if isinstance(raw_response, dict):
        return str(raw_response.get("content", ""))
    return str(raw_response)


def estimate_tokens(text):
    return max(1, len(str(text).split()))


def build_verdict(final_status, metrics):
    if final_status == "final" and metrics["successful_tools"] > 0 and metrics["parse_errors"] == 0:
        return {
            "label": "Grounded answer",
            "tone": "success",
            "detail": "The final answer is backed by tool observations.",
        }
    if final_status == "final" and metrics["parse_errors"] > 0 and metrics["successful_tools"] == 0:
        return {
            "label": "Final without evidence",
            "tone": "warning",
            "detail": "The model produced a final answer after parse errors, but no tool evidence was collected.",
        }
    if final_status == "repeated_action":
        return {
            "label": "Guardrail stopped loop",
            "tone": "warning",
            "detail": "The repeated-action guard stopped the run before it could loop.",
        }
    if metrics["parse_errors"] > 0:
        return {
            "label": "Parser failure",
            "tone": "danger",
            "detail": "The agent could not parse a valid tool action.",
        }
    return {
        "label": "Safe fallback",
        "tone": "danger",
        "detail": "The run ended without enough evidence to answer safely.",
    }


def format_vnd(amount):
    return f"{int(round(amount)):,} VND"


def latest_successful_observation(trace, tool_name=None):
    for item in reversed(trace):
        action = item.get("action") or {}
        observation = item.get("observation") or {}
        if observation.get("ok") is True and (tool_name is None or action.get("tool_name") == tool_name):
            return action.get("tool_name"), observation
    return None, None


def build_grounded_answer_from_trace(user_query, trace, raw_final_answer):
    lowered_query = user_query.lower()
    tool_name, observation = latest_successful_observation(trace)
    if not observation:
        return raw_final_answer, False

    data = observation.get("data", {})
    if tool_name == "calculate_order_total":
        return (
            "Tổng tiền dựa trên tool là "
            f"{format_vnd(data['total'])} "
            f"(tạm tính {format_vnd(data['subtotal'])}, giảm {format_vnd(data['discount_amount'])}, "
            f"phí ship {format_vnd(data['shipping_cost'])}).",
            True,
        )

    if tool_name == "search_products" or ("matches" in data and any(word in lowered_query for word in ["tất cả", "tat ca", "kho", "sản phẩm", "san pham", "catalog"])):
        matches = data.get("matches", [])
        if not matches:
            return "Không tìm thấy sản phẩm phù hợp trong catalog demo.", True
        rows = [
            f"{index}. {item['item_name']} - {format_vnd(item['price'])}, tồn kho {item['stock']}"
            for index, item in enumerate(matches, start=1)
        ]
        return f"Mình tìm thấy {len(matches)} sản phẩm từ tool: " + "; ".join(rows) + ".", True

    if tool_name == "compare_products":
        products = data.get("products", [])
        rows = [
            f"{item['item_name']}: {format_vnd(item['price'])}, tồn kho {item['stock']}, bảo hành {item['warranty_months']} tháng"
            for item in products
        ]
        return (
            "So sánh từ tool: "
            + "; ".join(rows)
            + f". Rẻ nhất: {data['cheapest']}. Còn hàng nhiều nhất: {data['most_available']}.",
            True,
        )

    if tool_name == "get_product_details":
        return (
            f"{data['item_name']} thuộc nhóm {data['category']}, giá {format_vnd(data['price'])}, "
            f"tồn kho {data['stock']}, bảo hành {data['warranty_months']} tháng.",
            True,
        )

    if tool_name == "check_stock":
        return (
            f"{data['item_name']} hiện {data['status']}, tồn kho {data['stock']}, "
            f"giá {format_vnd(data['price'])}.",
            True,
        )

    if tool_name == "get_policy":
        return data["answer"], True

    if tool_name == "track_order":
        return (
            f"Đơn {data['order_id']} đang ở trạng thái {data['status']}, "
            f"điểm đến {data['destination']}, ETA {data['eta_days']} ngày.",
            True,
        )

    if tool_name == "list_payment_methods":
        methods = [
            f"{method['name']} ({method['fee_percent']}% fee)"
            for method in data.get("methods", [])
            if method.get("available")
        ]
        return "Các phương thức thanh toán hỗ trợ: " + ", ".join(methods) + ".", True

    return raw_final_answer, False


def run_agent_with_trace(llm, query, agent_version="v2", max_steps=6):
    agent_class = ReActAgent if agent_version == "v1" else ReActAgentV2
    agent = agent_class(llm=llm, tools=TOOLS, max_steps=max_steps)
    system_prompt = (
        agent.get_system_prompt()
        + "\n- Be concise. Keep each Thought short. Do not add extra explanation outside the required format."
        + "\n- Never invent products, stock numbers, prices, coupons, shipping fees, or order IDs."
        + '\n- To list all products, call search_products({"query": "*", "in_stock_only": false}).'
        + '\n- To list products currently in stock, call search_products({"query": "*", "in_stock_only": true}).'
        + "\n- Final Answer must mention only facts present in Observations."
    )
    if has_vietnamese(query):
        system_prompt = (
            system_prompt
            + "\n- The user is asking in Vietnamese. Use Vietnamese in Thought and Final Answer."
        )
    prompt_parts = [f"Question: {query}"]
    trace = []
    final_answer = "I could not complete the task safely within the step limit."
    final_status = "max_steps"
    previous_action = None
    prompt_tokens = 0
    completion_tokens = 0
    started_at = time.perf_counter()

    for step in range(1, max_steps + 1):
        current_prompt = "\n\n".join(prompt_parts)
        prompt_tokens += estimate_tokens(current_prompt) + estimate_tokens(system_prompt)
        step_started_at = time.perf_counter()
        raw_response = llm.generate(current_prompt, system_prompt=system_prompt)
        latency_ms = int(round((time.perf_counter() - step_started_at) * 1000))
        content = extract_content(raw_response)
        completion_tokens += estimate_tokens(content)
        trace_item = {
            "step": step,
            "llm_output": content,
            "action": None,
            "observation": None,
            "latency_ms": latency_ms,
            "status": "thinking",
        }

        parsed_final = agent.parse_final_answer(content)
        if parsed_final is not None:
            final_answer = parsed_final
            final_status = "final"
            trace_item["final_answer"] = parsed_final
            trace_item["status"] = "final"
            trace.append(trace_item)
            break

        action = agent.parse_action(content)
        if action is None:
            observation = {
                "ok": False,
                "error": "parse_error",
                "message": "No valid Action or Final Answer was found.",
            }
            trace_item["status"] = "parse_error"
        else:
            tool_name, args = action
            trace_item["action"] = {"tool_name": tool_name, "args": args}
            if previous_action == action:
                observation = {
                    "ok": False,
                    "error": "repeated_action",
                    "message": "The agent repeated the same action and was stopped safely.",
                }
                trace_item["status"] = "guardrail"
                final_status = "repeated_action"
                final_answer = "I could not complete the task safely because the same action repeated."
                trace_item["observation"] = observation
                trace.append(trace_item)
                break
            previous_action = action
            observation = agent._execute_tool(tool_name, args)
            trace_item["status"] = "tool_ok" if observation.get("ok") else "tool_error"

        trace_item["observation"] = observation
        trace.append(trace_item)
        prompt_parts.append(content)
        prompt_parts.append(f"Observation: {json.dumps(observation, ensure_ascii=False)}")

    total_latency_ms = int(round((time.perf_counter() - started_at) * 1000))
    grounded_answer, was_grounded_override = build_grounded_answer_from_trace(query, trace, final_answer)
    if was_grounded_override:
        final_answer = grounded_answer
        for item in reversed(trace):
            if item.get("final_answer") is not None:
                item["final_answer"] = grounded_answer
                break
    tool_path = [
        item["action"]["tool_name"]
        for item in trace
        if item.get("action") and item["action"].get("tool_name")
    ]
    successful_tools = sum(1 for item in trace if (item.get("observation") or {}).get("ok") is True)
    parse_errors = sum(1 for item in trace if (item.get("observation") or {}).get("error") == "parse_error")
    tool_errors = sum(
        1
        for item in trace
        if item.get("observation")
        and item["observation"].get("ok") is False
        and item["observation"].get("error") != "parse_error"
    )
    total_tokens = prompt_tokens + completion_tokens
    metrics = {
        "steps": len(trace),
        "tool_calls": len(tool_path),
        "successful_tools": successful_tools,
        "parse_errors": parse_errors,
        "tool_errors": tool_errors,
        "prompt_tokens_est": prompt_tokens,
        "completion_tokens_est": completion_tokens,
        "total_tokens_est": total_tokens,
        "cost_estimate_usd": round((total_tokens / 1000) * 0.01, 6),
        "latency_ms": total_latency_ms,
        "completion_to_prompt_ratio": round(completion_tokens / prompt_tokens, 4) if prompt_tokens else 0,
    }
    verdict = build_verdict(final_status, metrics)
    return {
        "answer": final_answer,
        "agent_version": "Agent V1" if agent_version == "v1" else "Agent V2",
        "trace": trace,
        "tool_path": tool_path,
        "metrics": metrics,
        "final_status": final_status,
        "verdict": verdict,
        "grounded_override": was_grounded_override,
    }


def has_vietnamese(text):
    vietnamese_chars = "ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    lowered = text.lower()
    return any(char in lowered for char in vietnamese_chars) or any(
        word in lowered for word in ["toi ", "tôi", "mua", "giao", "hà nội", "sài gòn"]
    )


def build_llm(mode, query, agent_version="v2", scenario="checkout"):
    if mode.startswith("ollama:"):
        load_dotenv()
        model = mode.split(":", 1)[1]
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        timeout = int(os.getenv("OLLAMA_TIMEOUT", "300"))
        return (
            OllamaProvider(
                model_name=model,
                base_url=base_url,
                timeout=timeout,
                num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "256")),
                num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
                keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
            ),
            f"Ollama ({model})",
        )
    if mode.startswith("deepseek:"):
        if DeepSeekProvider is None:
            raise RuntimeError("Install the optional 'openai' package to use DeepSeek mode.")
        load_dotenv()
        model = mode.split(":", 1)[1]
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        timeout = int(os.getenv("DEEPSEEK_TIMEOUT", "120"))
        return (
            DeepSeekProvider(
                model_name=model,
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
            ),
            f"DeepSeek ({model})",
        )
    return ScriptedLLM(scripted_responses(query, agent_version, scenario)), "Scripted demo"


def build_chatbot_llm(mode, query, scenario="checkout"):
    if mode == "scripted":
        return ScriptedLLM([scripted_chatbot_response(query, scenario)]), "Scripted demo"
    return build_llm(mode, query, "v2", scenario)


def run_chatbot_with_trace(llm, query):
    chatbot = ChatbotBaseline(llm)
    started_at = time.perf_counter()
    result = chatbot.run(query)
    latency_ms = int(round((time.perf_counter() - started_at) * 1000))
    content = result["content"]
    prompt_tokens = estimate_tokens(query)
    completion_tokens = estimate_tokens(content)
    total_tokens = prompt_tokens + completion_tokens
    trace = [
        {
            "step": 1,
            "llm_output": content,
            "action": None,
            "observation": {
                "ok": False,
                "error": "no_tool_access",
                "message": "Chatbot baseline does not call tools.",
            },
            "latency_ms": latency_ms,
            "status": "chatbot_answer",
            "final_answer": content,
        }
    ]
    return {
        "answer": content,
        "agent_version": "Chatbot",
        "trace": trace,
        "tool_path": [],
        "metrics": {
            "steps": 1,
            "tool_calls": 0,
            "successful_tools": 0,
            "parse_errors": 0,
            "tool_errors": 0,
            "prompt_tokens_est": prompt_tokens,
            "completion_tokens_est": completion_tokens,
            "total_tokens_est": total_tokens,
            "cost_estimate_usd": round((total_tokens / 1000) * 0.01, 6),
            "latency_ms": latency_ms,
            "completion_to_prompt_ratio": round(completion_tokens / prompt_tokens, 4) if prompt_tokens else 0,
        },
        "final_status": "final",
        "verdict": {
            "label": "No tool evidence",
            "tone": "warning",
            "detail": "The chatbot answered in one LLM call and did not access tools.",
        },
    }


def run_comparison(mode, query, scenario, max_steps=6):
    runs = []
    chatbot_llm, chatbot_provider = build_chatbot_llm(mode, query, scenario)
    chatbot_result = run_chatbot_with_trace(chatbot_llm, query)
    chatbot_result["provider"] = chatbot_provider
    runs.append(chatbot_result)
    for version in ["v1", "v2"]:
        llm, provider_label = build_llm(mode, query, version, scenario)
        result = run_agent_with_trace(llm, query, agent_version=version, max_steps=max_steps)
        result["provider"] = provider_label
        runs.append(result)
    return runs


def load_evaluation_summary():
    summary_path = PROJECT_ROOT / "artifacts" / "evaluation" / "summary.json"
    if not summary_path.exists():
        return None
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def default_query_for_scenario(scenario):
    if scenario == "parser_recovery":
        return "Tôi có mua được iPhone không? Demo lỗi parser single quote."
    if scenario == "product_advice":
        return "Tôi nên mua iPhone hay iPad cho học tập và làm việc nhẹ? So sánh giúp tôi."
    if scenario == "stock_block":
        return "Tôi muốn mua 1 MacBook và giao tới Sài Gòn. Có mua được không?"
    if scenario == "coupon_invalid":
        return "Tôi muốn mua 1 iPad, dùng mã LEGACY và giao tới Sài Gòn. Tổng tiền là bao nhiêu?"
    return "Tôi muốn mua 2 iPhone, dùng mã WINNER và giao tới Hà Nội. Tổng tiền là bao nhiêu?"


def scenario_label(scenario):
    labels = {
        "checkout": "Checkout flow",
        "parser_recovery": "Parser recovery",
        "product_advice": "Product advice",
        "stock_block": "Out-of-stock guard",
        "coupon_invalid": "Invalid coupon flow",
    }
    return labels.get(scenario, "Checkout flow")


def render_metric(label, value, tone="neutral"):
    return f"""
      <div class="metric {tone}">
        <span>{html.escape(label)}</span>
        <strong>{html.escape(str(value))}</strong>
      </div>
    """


def render_tool_path(tool_path):
    if not tool_path:
        return '<span class="path-empty">No tool calls</span>'
    return '<span class="path-arrow"> -> </span>'.join(
        f'<span class="path-node">{html.escape(tool_name)}</span>' for tool_name in tool_path
    )


def render_result_summary(result, compact=False):
    metrics = result["metrics"]
    verdict = result["verdict"]
    answer = html.escape(result["answer"])
    tool_path_html = render_tool_path(result["tool_path"])
    trace_json = html.escape(json.dumps(result, indent=2, ensure_ascii=False))
    compact_class = " compact-result" if compact else ""
    return f"""
      <section class="panel result{compact_class}">
        <div class="section-head">
          <div>
            <p class="eyebrow">{html.escape(result['agent_version'])} / {html.escape(result['provider'])}</p>
            <h2>Final Answer</h2>
          </div>
          <span class="verdict {html.escape(verdict['tone'])}">{html.escape(verdict['label'])}</span>
        </div>
        <p class="answer">{answer}</p>
        <p class="verdict-detail">{html.escape(verdict['detail'])}</p>
        <div class="tool-path">{tool_path_html}</div>
        <div class="metrics-grid">
          {render_metric("Steps", metrics["steps"])}
          {render_metric("Tool calls", metrics["tool_calls"], "success" if metrics["tool_calls"] else "warning")}
          {render_metric("Parse errors", metrics["parse_errors"], "danger" if metrics["parse_errors"] else "success")}
          {render_metric("Tokens est.", metrics["total_tokens_est"])}
          {render_metric("Cost est.", f"${metrics['cost_estimate_usd']:.5f}")}
          {render_metric("Latency", f"{metrics['latency_ms']} ms")}
        </div>
        <details class="export-box">
          <summary>Export trace JSON</summary>
          <pre>{trace_json}</pre>
        </details>
      </section>
    """


def render_trace(result):
    trace_blocks = []
    for item in result["trace"]:
        action = json.dumps(item.get("action"), indent=2, ensure_ascii=False)
        observation = json.dumps(item.get("observation"), indent=2, ensure_ascii=False)
        tool_name = item.get("action", {}).get("tool_name") if item.get("action") else "Final"
        status = item.get("status", "thinking")
        trace_blocks.append(
            f"""
            <details open class="trace-step {html.escape(status)}">
              <summary>
                <span>Step {item['step']}</span>
                <b>{html.escape(tool_name)}</b>
                <em>{html.escape(status.replace("_", " "))}</em>
              </summary>
              <div class="trace-grid">
                <div>
                  <h4>LLM Output</h4>
                  <pre>{html.escape(item['llm_output'])}</pre>
                </div>
                <div>
                  <h4>Action</h4>
                  <pre>{html.escape(action)}</pre>
                  <h4>Observation</h4>
                  <pre>{html.escape(observation)}</pre>
                </div>
              </div>
            </details>
            """
        )
    return f"""
      <section class="panel trace-panel">
        <div class="section-head">
          <div>
            <p class="eyebrow">Execution trace</p>
            <h2>Thought -> Action -> Observation</h2>
          </div>
          <span class="pill">{len(result["trace"])} steps</span>
        </div>
        {''.join(trace_blocks)}
      </section>
    """


def render_evaluation_summary():
    summary = load_evaluation_summary()
    if not summary:
        return """
          <section class="panel side-panel">
            <p class="side-title">Evaluation Snapshot</p>
            <p class="muted">Run evaluation to populate summary metrics.</p>
          </section>
        """
    monitoring = summary.get("monitoring", {})
    return f"""
      <section class="panel side-panel">
        <p class="side-title">Evaluation Snapshot</p>
        <div class="mini-metrics">
          {render_metric("Agent success", f"{summary.get('agent_success_rate', 0) * 100:.0f}%", "success")}
          {render_metric("Chatbot success", f"{summary.get('chatbot_success_rate', 0) * 100:.0f}%")}
          {render_metric("Agent wins", summary.get("agent_wins", 0), "success")}
          {render_metric("Avg steps", summary.get("average_agent_steps", 0))}
          {render_metric("Agent tokens", monitoring.get("agent_total_tokens", 0))}
          {render_metric("Agent cost", f"${monitoring.get('agent_total_cost_estimate_usd', 0):.5f}")}
        </div>
      </section>
    """


def render_page(
    query="",
    mode="scripted",
    agent_version="v2",
    scenario="checkout",
    result=None,
    comparison=None,
    view_mode="single",
    error=None,
):
    escaped_query = html.escape(query)
    scripted_selected = "selected" if mode == "scripted" else ""
    qwen8_selected = "selected" if mode == "ollama:qwen3:8b" else ""
    qwen14_selected = "selected" if mode == "ollama:qwen3:14b" else ""
    deepseek_chat_selected = "selected" if mode == "deepseek:deepseek-chat" else ""
    deepseek_reasoner_selected = "selected" if mode == "deepseek:deepseek-reasoner" else ""
    v1_selected = "selected" if agent_version == "v1" else ""
    v2_selected = "selected" if agent_version == "v2" else ""
    checkout_selected = "selected" if scenario == "checkout" else ""
    parser_selected = "selected" if scenario == "parser_recovery" else ""
    stock_selected = "selected" if scenario == "stock_block" else ""
    coupon_selected = "selected" if scenario == "coupon_invalid" else ""
    default_query = default_query_for_scenario(scenario)
    escaped_default_query = html.escape(default_query)
    result_html = ""
    catalog_html = """
    <section class="catalog">
      <article class="product">
        <div>
          <span class="sku">SKU-IPHONE</span>
          <h3>iPhone</h3>
          <p>25,000,000 VND</p>
        </div>
        <strong>15 in stock</strong>
      </article>
      <article class="product">
        <div>
          <span class="sku">SKU-IPAD</span>
          <h3>iPad</h3>
          <p>18,000,000 VND</p>
        </div>
        <strong>8 in stock</strong>
      </article>
      <article class="product warning">
        <div>
          <span class="sku">SKU-MAC</span>
          <h3>MacBook</h3>
          <p>35,000,000 VND</p>
        </div>
        <strong>Out of stock</strong>
      </article>
    </section>
    """

    if error:
        result_html = f'<section class="panel error"><h2>Error</h2><pre>{html.escape(error)}</pre></section>'
    elif comparison:
        comparison_cards = "".join(render_result_summary(item, compact=True) for item in comparison)
        trace_target = comparison[-1]
        result_html = f"""
        <section class="comparison-shell">
          <div class="section-head">
            <div>
              <p class="eyebrow">Side-by-side diagnostic</p>
              <h2>Agent V1 vs Agent V2</h2>
            </div>
            <span class="pill">{html.escape(scenario_label(scenario))}</span>
          </div>
          <div class="compare-grid">{comparison_cards}</div>
        </section>
        {render_trace(trace_target)}
        """
    elif result:
        result_html = f"""
        {render_result_summary(result)}
        {render_trace(result)}
        """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ReAct Agent Demo</title>
  <style>
    :root {{
      --ink: #102033;
      --muted: #61738a;
      --line: #d9e2ef;
      --blue: #1f73d1;
      --green: #14845b;
      --amber: #aa6a00;
      --bg: #f3f6fb;
    }}
    body {{
      margin: 0;
      font-family: Inter, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    main {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 26px 20px 40px;
    }}
    .topbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 22px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 12px;
    }}
    .logo {{
      width: 42px;
      height: 42px;
      border-radius: 8px;
      background: #102033;
      color: white;
      display: grid;
      place-items: center;
      font-weight: 900;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 30px;
    }}
    .sub {{
      color: var(--muted);
      margin: 0;
    }}
    .status {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .status span {{
      border: 1px solid var(--line);
      background: white;
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 13px;
      font-weight: 800;
      color: #23527d;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 16px;
      align-items: start;
    }}
    .panel {{
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      margin-bottom: 16px;
      box-shadow: 0 1px 2px rgba(16, 32, 51, 0.05);
    }}
    label {{
      display: block;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    textarea, select {{
      width: 100%;
      box-sizing: border-box;
      border: 1px solid #b8c5d6;
      border-radius: 6px;
      padding: 12px;
      font-size: 15px;
      background: white;
      color: #102033;
    }}
    textarea {{
      min-height: 96px;
      resize: vertical;
    }}
    .row {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 190px 190px;
      gap: 14px;
      align-items: end;
    }}
    .row.compact {{
      grid-template-columns: 260px minmax(0, 1fr);
      align-items: center;
      margin-top: 14px;
    }}
    .hint {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
      background: #f7f9fc;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 10px 12px;
    }}
    code {{
      color: #174e8a;
      font-weight: 800;
    }}
    button {{
      margin-top: 14px;
      border: 0;
      background: var(--blue);
      color: white;
      border-radius: 6px;
      padding: 12px 18px;
      font-weight: 800;
      cursor: pointer;
    }}
    .actions {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 14px;
    }}
    .actions button {{
      margin-top: 0;
    }}
    button.secondary {{
      background: #ffffff;
      color: #174e8a;
      border: 1px solid #b8c5d6;
    }}
    .catalog {{
      display: grid;
      gap: 10px;
    }}
    .product {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
    }}
    .product h3 {{
      margin: 2px 0;
      font-size: 18px;
    }}
    .product p {{
      margin: 0;
      color: var(--muted);
      font-size: 14px;
    }}
    .product strong {{
      color: var(--green);
      white-space: nowrap;
      font-size: 14px;
    }}
    .product.warning strong {{
      color: #b42318;
    }}
    .sku {{
      font-size: 11px;
      font-weight: 900;
      color: #597089;
      letter-spacing: 0;
    }}
    pre {{
      overflow-x: auto;
      background: #0f1f31;
      color: #d8e7ff;
      border-radius: 6px;
      padding: 12px;
      white-space: pre-wrap;
    }}
    details {{
      border-top: 1px solid #e4ebf4;
      padding-top: 12px;
      margin-top: 12px;
    }}
    summary {{
      cursor: pointer;
      font-weight: 800;
      display: flex;
      justify-content: space-between;
      gap: 12px;
    }}
    summary b {{
      color: var(--blue);
    }}
    .answer {{
      font-size: 18px;
      line-height: 1.5;
    }}
    .section-head {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }}
    .section-head h2 {{
      margin: 2px 0 0;
      font-size: 22px;
    }}
    .eyebrow {{
      margin: 0;
      color: #5c6f86;
      font-size: 12px;
      font-weight: 900;
      text-transform: uppercase;
      letter-spacing: 0;
    }}
    .verdict, .pill {{
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 12px;
      font-weight: 900;
      white-space: nowrap;
      border: 1px solid #d9e2ef;
      background: #f8fafc;
    }}
    .verdict.success {{
      color: #116149;
      border-color: #a8dcc8;
      background: #ecfdf5;
    }}
    .verdict.warning {{
      color: #8a5200;
      border-color: #f0cf8a;
      background: #fff8e6;
    }}
    .verdict.danger {{
      color: #a32020;
      border-color: #f0b3b3;
      background: #fff0f0;
    }}
    .verdict-detail, .muted {{
      color: var(--muted);
      line-height: 1.45;
    }}
    .tool-path {{
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      border: 1px solid #dce7f3;
      background: #f8fbff;
      border-radius: 8px;
      padding: 10px;
      margin: 14px 0;
    }}
    .path-node {{
      color: #0b5f83;
      background: #e7f8ff;
      border: 1px solid #bce7f5;
      border-radius: 999px;
      padding: 5px 9px;
      font-size: 12px;
      font-weight: 900;
    }}
    .path-arrow, .path-empty {{
      color: #6b7f95;
      font-size: 12px;
      font-weight: 800;
    }}
    .metrics-grid, .mini-metrics {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
    }}
    .mini-metrics {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .metric {{
      border: 1px solid #dbe5ef;
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfe;
      min-width: 0;
    }}
    .metric span {{
      display: block;
      color: #687b91;
      font-size: 12px;
      font-weight: 800;
    }}
    .metric strong {{
      display: block;
      margin-top: 4px;
      font-size: 18px;
      color: #14253a;
      overflow-wrap: anywhere;
    }}
    .metric.success {{
      border-color: #b9decf;
      background: #f0fbf6;
    }}
    .metric.warning {{
      border-color: #f2d49b;
      background: #fff8e9;
    }}
    .metric.danger {{
      border-color: #efb9b9;
      background: #fff3f3;
    }}
    .comparison-shell {{
      margin-bottom: 16px;
    }}
    .compare-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    .compact-result {{
      margin-bottom: 0;
    }}
    .export-box {{
      border-top: 1px solid #e4ebf4;
      padding-top: 10px;
      margin-top: 12px;
    }}
    .trace-panel .trace-step {{
      border: 1px solid #e0e8f2;
      border-left: 5px solid #93a7bd;
      border-radius: 8px;
      padding: 12px;
      margin-top: 12px;
      background: #ffffff;
    }}
    .trace-panel .trace-step.tool_ok, .trace-panel .trace-step.final {{
      border-left-color: #14845b;
    }}
    .trace-panel .trace-step.parse_error, .trace-panel .trace-step.tool_error {{
      border-left-color: #c53b3b;
    }}
    .trace-panel .trace-step.guardrail {{
      border-left-color: #aa6a00;
    }}
    .trace-step summary {{
      align-items: center;
    }}
    .trace-step summary em {{
      color: #61738a;
      font-size: 12px;
      font-style: normal;
      font-weight: 900;
      text-transform: uppercase;
    }}
    .trace-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1.2fr) minmax(0, 0.8fr);
      gap: 12px;
      margin-top: 10px;
    }}
    .side-panel {{
      margin-top: 16px;
    }}
    .tool-list {{
      list-style: none;
      padding: 0;
      margin: 0;
      display: grid;
      gap: 9px;
    }}
    .tool-list li {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      border-bottom: 1px solid #edf2f7;
      padding-bottom: 8px;
    }}
    .tool-list li:last-child {{
      border-bottom: 0;
      padding-bottom: 0;
    }}
    .tool-list span {{
      color: #687b91;
      font-size: 13px;
      text-align: right;
    }}
    .chips {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }}
    .chips span {{
      background: #eef5ff;
      border: 1px solid #c8ddf7;
      border-radius: 999px;
      padding: 6px 10px;
      color: #174e8a;
      font-size: 13px;
      font-weight: 700;
    }}
    .side-title {{
      margin: 0 0 10px;
      font-size: 15px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0;
    }}
    .error {{
      border-color: #f0a1a1;
    }}
    @media (max-width: 720px) {{
      .topbar {{ align-items: flex-start; flex-direction: column; }}
      .grid {{ grid-template-columns: 1fr; }}
      .row {{ grid-template-columns: 1fr; }}
      .compare-grid, .trace-grid {{ grid-template-columns: 1fr; }}
      .metrics-grid, .mini-metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .section-head {{ flex-direction: column; }}
      h1 {{ font-size: 28px; }}
    }}
  </style>
</head>
<body>
  <main>
    <header class="topbar">
      <div class="brand">
        <div class="logo">CA</div>
        <div>
          <h1>CommerceOps Agent</h1>
          <p class="sub">Grounded checkout assistant with ReAct trace and tool evidence.</p>
        </div>
      </div>
      <div class="status">
        <span>Catalog: deterministic</span>
        <span>Tools: 5</span>
        <span>Trace: visible</span>
      </div>
    </header>
    <div class="grid">
      <div>
        <section class="panel">
          <form method="post">
            <div class="row">
              <div>
                <label for="query">Customer request</label>
                <textarea id="query" name="query">{escaped_query or escaped_default_query}</textarea>
              </div>
              <div>
                <label for="agent_version">Agent version</label>
                <select id="agent_version" name="agent_version">
                  <option value="v2" {v2_selected}>Agent V2 - recovery</option>
                  <option value="v1" {v1_selected}>Agent V1 - strict parser</option>
                </select>
              </div>
              <div>
                <label for="mode">Mode / Model</label>
                <select id="mode" name="mode">
                  <option value="scripted" {scripted_selected}>Scripted demo</option>
                  <option value="ollama:qwen3:8b" {qwen8_selected}>Ollama live - qwen3:8b</option>
                  <option value="ollama:qwen3:14b" {qwen14_selected}>Ollama live - qwen3:14b</option>
                  <option value="deepseek:deepseek-chat" {deepseek_chat_selected}>DeepSeek live - deepseek-chat</option>
                  <option value="deepseek:deepseek-reasoner" {deepseek_reasoner_selected}>DeepSeek live - deepseek-reasoner</option>
                </select>
              </div>
            </div>
            <div class="row compact">
              <div>
                <label for="scenario">Demo scenario</label>
                <select id="scenario" name="scenario">
                  <option value="checkout" {checkout_selected}>Checkout flow</option>
                  <option value="parser_recovery" {parser_selected}>V1 vs V2 parser recovery</option>
                  <option value="stock_block" {stock_selected}>Out-of-stock guardrail</option>
                  <option value="coupon_invalid" {coupon_selected}>Invalid coupon flow</option>
                </select>
              </div>
              <div class="hint">
                Current scenario: <code>{html.escape(scenario_label(scenario))}</code>. Parser recovery intentionally emits <code>check_stock(&#123;'item_name': 'iPhone'&#125;)</code>.
              </div>
            </div>
            <div class="actions">
              <button type="submit" name="view_mode" value="single">Run selected agent</button>
              <button type="submit" name="view_mode" value="compare" class="secondary">Compare V1 vs V2</button>
            </div>
          </form>
        </section>
        {result_html}
      </div>
      <aside>
        {render_evaluation_summary()}
        <h2 class="side-title">Inventory Snapshot</h2>
        {catalog_html}
        <section class="panel side-panel">
          <p class="side-title">Tool Contract</p>
          <ul class="tool-list">
            <li><b>check_stock</b><span>price, stock, weight</span></li>
            <li><b>get_discount</b><span>coupon validity</span></li>
            <li><b>calc_shipping</b><span>destination cost</span></li>
            <li><b>estimate_tax</b><span>country tax</span></li>
            <li><b>calculate_order_total</b><span>grounded arithmetic</span></li>
          </ul>
        </section>
      </aside>
    </div>
  </main>
  <script>
    const scenarioDefaults = {{
      checkout: "Tôi muốn mua 2 iPhone, dùng mã WINNER và giao tới Hà Nội. Tổng tiền là bao nhiêu?",
      parser_recovery: "Tôi có mua được iPhone không? Demo lỗi parser single quote.",
      product_advice: "Tôi nên mua iPhone hay iPad cho học tập và làm việc nhẹ? So sánh giúp tôi.",
      stock_block: "Tôi muốn mua 1 MacBook và giao tới Sài Gòn. Có mua được không?",
      coupon_invalid: "Tôi muốn mua 1 iPad, dùng mã LEGACY và giao tới Sài Gòn. Tổng tiền là bao nhiêu?"
    }};
    const scenarioSelect = document.getElementById("scenario");
    const queryBox = document.getElementById("query");
    const chatLog = document.querySelector(".chat-log");
    const form = document.querySelector(".composer form");
    let lastDefault = scenarioDefaults[scenarioSelect.value] || "";
    const scrollChatToBottom = () => {{
      if (chatLog) {{
        chatLog.scrollTop = chatLog.scrollHeight;
      }}
    }};
    scrollChatToBottom();
    scenarioSelect.addEventListener("change", () => {{
      const nextDefault = scenarioDefaults[scenarioSelect.value] || "";
      if (!queryBox.value.trim() || queryBox.value === lastDefault) {{
        queryBox.value = nextDefault;
      }}
      lastDefault = nextDefault;
    }});
    form.addEventListener("submit", (event) => {{
      const action = event.submitter ? event.submitter.value : "single";
      if (action === "reset") {{
        return;
      }}
      const text = queryBox.value.trim();
      if (!text || !chatLog) {{
        return;
      }}
      const escapedText = text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
      chatLog.insertAdjacentHTML("beforeend", `
        <div class="message user pending-user"><div class="bubble"><p>${{escapedText}}</p></div></div>
        <div class="message assistant pending-assistant">
          <div class="avatar thinking">AI</div>
          <div class="bubble typing-bubble">
            <div class="typing-row">
              <span>Assistant đang suy nghĩ</span>
              <span class="typing-dots"><i></i><i></i><i></i></span>
            </div>
          </div>
        </div>
      `);
      scrollChatToBottom();
    }});
  </script>
</body>
</html>"""


def render_chat_inspector(result):
    if not result:
        return ""
    metrics = result["metrics"]
    trace_rows = []
    for item in result["trace"]:
        tool_name = item.get("action", {}).get("tool_name") if item.get("action") else "Final"
        status = item.get("status", "thinking")
        action = html.escape(json.dumps(item.get("action"), indent=2, ensure_ascii=False))
        observation = html.escape(json.dumps(item.get("observation"), indent=2, ensure_ascii=False))
        trace_rows.append(
            f"""
            <details class="inspect-step">
              <summary>
                <span>Step {item["step"]}</span>
                <b>{html.escape(tool_name)}</b>
                <em>{html.escape(status.replace("_", " "))}</em>
              </summary>
              <pre>{html.escape(item["llm_output"])}</pre>
              <div class="inspect-grid">
                <pre>{action}</pre>
                <pre>{observation}</pre>
              </div>
            </details>
            """
        )
    return f"""
      <aside class="inspector">
        <section class="inspect-card">
          <div class="inspect-title">
            <span>Run Inspector</span>
            <b>{html.escape(result["verdict"]["label"])}</b>
          </div>
          <div class="inspect-metrics">
            <span><b>{metrics["steps"]}</b> steps</span>
            <span><b>{metrics["tool_calls"]}</b> tools</span>
            <span><b>{metrics["parse_errors"]}</b> parse errors</span>
            <span><b>{metrics["total_tokens_est"]}</b> tokens est.</span>
          </div>
        </section>
        <section class="inspect-card">
          <div class="inspect-title">
            <span>Tool Path</span>
          </div>
          <div class="chat-tool-path">{render_tool_path(result["tool_path"])}</div>
        </section>
        <section class="inspect-card trace-list">
          <div class="inspect-title">
            <span>Trace</span>
          </div>
          {''.join(trace_rows)}
        </section>
      </aside>
    """


def extract_thought(llm_output):
    match = re.search(r"Thought:\s*(.*?)(?:\nAction:|\nFinal Answer:|$)", llm_output, re.DOTALL)
    if not match:
        return ""
    return " ".join(match.group(1).strip().split())


def summarize_observation(observation):
    if not observation:
        return "No observation."
    if observation.get("ok") is False:
        return observation.get("error", "tool_error")
    data = observation.get("data", {})
    if "matches" in data:
        names = ", ".join(item["item_name"] for item in data.get("matches", [])) or "no matches"
        return f"{data.get('count', 0)} matches: {names}"
    if "products" in data:
        return f"Cheapest: {data.get('cheapest')}; most available: {data.get('most_available')}"
    if "warranty_months" in data and "item_name" in data:
        return f"{data['item_name']}: {data['category']}, {data['warranty_months']} months warranty"
    if "policy_type" in data:
        return f"{data.get('title')}: {data.get('answer')}"
    if "methods" in data:
        return ", ".join(method["name"] for method in data.get("methods", []))
    if "order_id" in data:
        return f"{data['order_id']}: {data['status']}, ETA {data['eta_days']} days"
    if "stock" in data:
        return f"{data.get('item_name', 'Item')}: {data.get('status')} / stock {data.get('stock')}"
    if "total" in data:
        return f"Total: {data.get('total'):,} VND"
    if "discount_percent" in data:
        validity = "valid" if data.get("valid") else "invalid"
        return f"{data.get('coupon_code', 'Coupon')}: {validity}, {data.get('discount_percent')}% off"
    if "shipping_cost" in data and "total" not in data:
        return f"{data.get('destination', 'Destination')}: {data.get('shipping_cost'):,} VND shipping"
    if "tax_amount" in data:
        return f"Tax: {data.get('tax_amount'):,} / total {data.get('total_after_tax'):,}"
    return "Tool returned grounded data."


def render_thinking_flow(result, extra_html=""):
    steps = []
    trace = result["trace"]
    for index, item in enumerate(trace):
        thought = extract_thought(item.get("llm_output", ""))
        action = item.get("action")
        observation = item.get("observation")
        if item.get("final_answer"):
            label = "Final"
            body = html.escape(thought or "Enough evidence to answer.")
            meta = html.escape(item["final_answer"])
            details = ""
            step_summary = f"""
                <p>{body}</p>
                <small>{meta}</small>
            """
        else:
            label = html.escape(action["tool_name"] if action else item.get("status", "thinking"))
            body = html.escape(thought or "The agent is deciding the next step.")
            meta = html.escape(summarize_observation(observation))
            raw_args = action.get("args") if action else {}
            next_thought = ""
            if index + 1 < len(trace):
                next_thought = extract_thought(trace[index + 1].get("llm_output", ""))
            details = f"""
              <div class="tool-reasoning">
                <div><strong>Why</strong><span>{body}</span></div>
                <div><strong>Tool input</strong><code>{html.escape(json.dumps(raw_args, ensure_ascii=False))}</code></div>
                <div><strong>Tool output</strong><span>{meta}</span></div>
                <div><strong>Next</strong><span>{html.escape(next_thought or "Continue until enough evidence is available.")}</span></div>
              </div>
            """
            step_summary = ""
        steps.append(
            f"""
            <li>
              <span>{item["step"]}</span>
              <div>
                <b>{label}</b>
                {step_summary}
                {details}
              </div>
            </li>
            """
        )
    return f"""
      <details class="thinking-flow">
        <summary><span class="show-label">Xem suy luận</span><span class="hide-label">Ẩn suy luận</span></summary>
        {extra_html}
        <ol>{''.join(steps)}</ol>
      </details>
    """


def render_assistant_bubble(result, title=None, compact=False):
    verdict = result["verdict"]
    metrics = result["metrics"]
    title_html = f'<div class="bubble-title">{html.escape(title)}</div>' if title else ""
    compact_path = ""
    compact_class = " compact-bubble" if compact else ""
    meta_html = f"""
      <div class="bubble-meta">
        <span class="{html.escape(verdict["tone"])}">{html.escape(verdict["label"])}</span>
        <span>{html.escape(result["agent_version"])}</span>
        <span>{html.escape(result["provider"])}</span>
        <span>{metrics["tool_calls"]} tool calls</span>
      </div>
    """
    flow_html = "" if compact else render_thinking_flow(result, meta_html)
    if compact:
        compact_path = f"""
          <div class="compact-evidence">
            <span>Tool path</span>
            <div>{render_tool_path(result["tool_path"])}</div>
          </div>
        """
    return f"""
      <div class="message assistant">
        <div class="avatar">A</div>
        <div class="bubble{compact_class}">
          {title_html}
          <p>{html.escape(result["answer"])}</p>
          {flow_html}
          {compact_path}
          {meta_html if compact else ""}
        </div>
      </div>
    """


def render_chat_record(record):
    query_html = html.escape(record.get("query", ""))
    if record.get("error"):
        return f"""
          <div class="message user"><div class="bubble"><p>{query_html}</p></div></div>
          <div class="message assistant"><div class="avatar">A</div><div class="bubble error-bubble"><p>{html.escape(record["error"])}</p></div></div>
        """
    if record.get("comparison"):
        bubbles = "".join(
            render_assistant_bubble(item, item["agent_version"], compact=True)
            for item in record["comparison"]
        )
        return f"""
          <div class="message user"><div class="bubble"><p>{query_html}</p></div></div>
          <div class="compare-chat">{bubbles}</div>
        """
    if record.get("result"):
        return f"""
          <div class="message user"><div class="bubble"><p>{query_html}</p></div></div>
          {render_assistant_bubble(record["result"])}
        """
    return ""


def render_chat_page(
    query="",
    mode="scripted",
    agent_version="v2",
    scenario="checkout",
    result=None,
    comparison=None,
    history=None,
    view_mode="single",
    error=None,
):
    default_query = default_query_for_scenario(scenario)
    scenario_options = [
        ("checkout", "Checkout"),
        ("parser_recovery", "Parser Recovery"),
        ("product_advice", "Product Advice"),
        ("stock_block", "Out Of Stock"),
        ("coupon_invalid", "Invalid Coupon"),
    ]
    mode_options = [
        ("scripted", "Scripted"),
        ("ollama:qwen3:8b", "Ollama qwen3:8b"),
        ("ollama:qwen3:14b", "Ollama qwen3:14b"),
        ("deepseek:deepseek-chat", "DeepSeek Chat"),
        ("deepseek:deepseek-reasoner", "DeepSeek Reasoner"),
    ]
    scenario_html = "".join(
        f'<option value="{value}" {"selected" if scenario == value else ""}>{label}</option>'
        for value, label in scenario_options
    )
    mode_html = "".join(
        f'<option value="{value}" {"selected" if mode == value else ""}>{label}</option>'
        for value, label in mode_options
    )
    v1_selected = "selected" if agent_version == "v1" else ""
    v2_selected = "selected" if agent_version == "v2" else ""
    chatbot_selected = "selected" if agent_version == "chatbot" else ""
    records = list(history or [])
    if error:
        records.append({"query": query, "error": error})
    elif comparison:
        records.append({"query": query, "comparison": comparison})
    elif result:
        records.append({"query": query, "result": result})
    query_value = "" if records else html.escape(default_query)

    transcript = """
      <div class="empty-chat">
        <h2>CommerceOps Assistant</h2>
        <p>Ask a checkout question. The assistant will answer like a chatbot, with tool evidence available in the inspector after a run.</p>
      </div>
    """
    inspector_html = """
      <aside class="inspector">
        <section class="inspect-card">
          <div class="inspect-title"><span>Run Inspector</span></div>
          <p class="quiet">Run the assistant to see tool calls, parser status, and trace evidence here.</p>
        </section>
      </aside>
    """
    if records:
        transcript = "".join(render_chat_record(record) for record in records)
    latest_record = records[-1] if records else None
    if latest_record and latest_record.get("comparison"):
        inspector_html = render_chat_inspector(latest_record["comparison"][-1])
    elif latest_record and latest_record.get("result"):
        inspector_html = render_chat_inspector(latest_record["result"])

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CommerceOps Assistant</title>
  <style>
    :root {{
      --bg: #edf7f6;
      --surface: #ffffff;
      --panel: #f8fbff;
      --ink: #18243a;
      --muted: #627288;
      --line: #d7e4ef;
      --primary: #2563eb;
      --teal: #0f9f8f;
      --coral: #f05d5e;
      --sun: #f5b84b;
      --success: #0f8a62;
      --danger: #c0362c;
      --warning: #a96500;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      height: 100vh;
      font-family: Inter, Arial, sans-serif;
      background:
        radial-gradient(circle at top left, rgba(15, 159, 143, 0.18), transparent 34%),
        radial-gradient(circle at bottom right, rgba(245, 184, 75, 0.20), transparent 32%),
        var(--bg);
      color: var(--ink);
      overflow: hidden;
    }}
    .app {{
      display: grid;
      grid-template-columns: 248px minmax(0, 1fr) 360px;
      height: 100vh;
      min-height: 0;
      overflow: hidden;
    }}
    .sidebar, .inspector {{
      background: #10233f;
      border-right: 1px solid var(--line);
      padding: 18px;
      color: #eaf2ff;
      min-height: 0;
      overflow-y: auto;
    }}
    .inspector {{
      background: #fffdf7;
      color: var(--ink);
      border-right: 0;
      border-left: 1px solid var(--line);
      overflow-y: auto;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 20px;
      font-weight: 900;
    }}
    .logo {{
      width: 36px;
      height: 36px;
      border-radius: 8px;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, #0f9f8f, #2563eb);
      color: white;
    }}
    .nav-title {{
      margin: 22px 0 10px;
      color: #9fb1c8;
      font-size: 12px;
      font-weight: 900;
      text-transform: uppercase;
      letter-spacing: 0;
    }}
    .scenario-pill {{
      display: block;
      width: 100%;
      border: 1px solid rgba(255, 255, 255, 0.14);
      background: rgba(255, 255, 255, 0.08);
      color: #edf6ff;
      border-radius: 8px;
      padding: 10px 12px;
      margin-bottom: 8px;
      font-size: 14px;
      font-weight: 800;
      text-align: left;
    }}
    .scenario-pill.active {{
      border-color: rgba(245, 184, 75, 0.75);
      background: rgba(245, 184, 75, 0.18);
      color: #fff8df;
    }}
    .chat-shell {{
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      min-width: 0;
      min-height: 0;
      background: rgba(255, 255, 255, 0.92);
    }}
    .chat-header {{
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: center;
      border-bottom: 1px solid var(--line);
      padding: 16px 22px;
      background: #ffffff;
    }}
    .chat-header h1 {{
      margin: 0;
      font-size: 20px;
    }}
    .chat-header p {{
      margin: 4px 0 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .header-badges {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }}
    .header-badges span, .bubble-meta span {{
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 6px 9px;
      color: #38516f;
      font-size: 12px;
      font-weight: 800;
      background: #f7fbff;
    }}
    .chat-log {{
      overflow-y: auto;
      min-height: 0;
      padding: 28px 22px;
      scroll-behavior: smooth;
    }}
    .empty-chat {{
      max-width: 620px;
      margin: 12vh auto 0;
      text-align: center;
      color: var(--muted);
    }}
    .empty-chat h2 {{
      margin: 0 0 8px;
      color: var(--ink);
      font-size: 28px;
    }}
    .message {{
      display: flex;
      gap: 12px;
      margin: 0 auto 18px;
      max-width: 820px;
      width: 100%;
    }}
    .message.user {{
      justify-content: flex-end;
    }}
    .avatar {{
      flex: 0 0 auto;
      width: 34px;
      height: 34px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: #172033;
      color: white;
      font-weight: 900;
    }}
    .avatar.thinking {{
      background: linear-gradient(135deg, #0f9f8f, #2563eb);
      box-shadow: 0 0 0 0 rgba(15, 159, 143, 0.35);
      animation: avatarPulse 1.4s infinite;
    }}
    .bubble {{
      max-width: min(680px, 100%);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 13px 15px;
      background: #ffffff;
      border-color: #cfe4f4;
      box-shadow: 0 1px 2px rgba(23, 32, 51, 0.04);
    }}
    .compact-bubble {{
      max-height: 420px;
      overflow-y: auto;
    }}
    .compact-bubble > p {{
      max-height: 170px;
      overflow-y: auto;
      padding-right: 4px;
    }}
    .message.user .bubble {{
      background: linear-gradient(135deg, #2563eb, #0f9f8f);
      color: white;
      border-color: #2563eb;
      border-bottom-right-radius: 6px;
    }}
    .message.assistant .bubble {{
      border-bottom-left-radius: 6px;
    }}
    .bubble p {{
      margin: 0;
      line-height: 1.55;
    }}
    .bubble-title {{
      margin-bottom: 8px;
      color: #0f766e;
      font-size: 12px;
      font-weight: 900;
      text-transform: uppercase;
    }}
    .bubble-meta {{
      display: flex;
      gap: 7px;
      flex-wrap: wrap;
      margin-top: 12px;
    }}
    .thinking-flow {{
      margin-top: 12px;
      border-top: 0;
      padding-top: 0;
    }}
    .thinking-flow summary {{
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      color: #0f766e;
      font-size: 13px;
      font-weight: 900;
      border: 1px solid #bfe8e3;
      background: #effffd;
      border-radius: 999px;
      padding: 7px 10px;
      list-style: none;
      user-select: none;
    }}
    .thinking-flow summary::-webkit-details-marker {{
      display: none;
    }}
    .thinking-flow summary::before {{
      content: "›";
      display: inline-grid;
      place-items: center;
      width: 16px;
      height: 16px;
      border-radius: 50%;
      background: #dff8f5;
      color: #0f766e;
      font-size: 15px;
      line-height: 1;
      transition: transform 0.16s ease;
    }}
    .thinking-flow[open] summary::before {{
      transform: rotate(90deg);
    }}
    .thinking-flow .hide-label {{
      display: none;
    }}
    .thinking-flow[open] .show-label {{
      display: none;
    }}
    .thinking-flow[open] .hide-label {{
      display: inline;
    }}
    .thinking-flow ol {{
      list-style: none;
      padding: 0;
      margin: 12px 0 0;
      display: grid;
      gap: 10px;
    }}
    .thinking-flow[open] ol {{
      max-height: 330px;
      overflow-y: auto;
      padding-right: 6px;
      scrollbar-width: thin;
    }}
    .thinking-flow li {{
      display: grid;
      grid-template-columns: 26px minmax(0, 1fr);
      gap: 10px;
      align-items: start;
    }}
    .thinking-flow li > span {{
      width: 24px;
      height: 24px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: linear-gradient(135deg, #e8fff8, #eaf1ff);
      color: #0d6f79;
      font-size: 12px;
      font-weight: 900;
      border: 1px solid #9fded7;
    }}
    .thinking-flow b {{
      display: block;
      color: #163256;
      font-size: 13px;
      margin-bottom: 2px;
    }}
    .thinking-flow p {{
      margin: 0;
      color: #53677f;
      font-size: 13px;
      line-height: 1.4;
    }}
    .thinking-flow small {{
      display: block;
      margin-top: 3px;
      color: #0f8a62;
      font-size: 12px;
      font-weight: 800;
    }}
    .tool-reasoning {{
      display: grid;
      gap: 6px;
      margin-top: 8px;
      padding: 9px;
      border: 1px solid #d7edf0;
      border-radius: 10px;
      background: #f7fffd;
    }}
    .tool-reasoning div {{
      display: grid;
      grid-template-columns: 82px minmax(0, 1fr);
      gap: 8px;
      align-items: start;
    }}
    .tool-reasoning strong {{
      color: #0f766e;
      font-size: 12px;
      margin: 0;
    }}
    .tool-reasoning span, .tool-reasoning code {{
      color: #334761;
      font-size: 12px;
      line-height: 1.4;
      overflow-wrap: anywhere;
    }}
    .tool-reasoning code {{
      background: #eef6ff;
      border: 1px solid #cfe1f3;
      border-radius: 6px;
      padding: 3px 5px;
      font-weight: 800;
    }}
    .bubble-meta .success {{ color: var(--success); background: #e9fff5; border-color: #a8e3cc; }}
    .bubble-meta .danger {{ color: var(--danger); background: #fff0f0; border-color: #f0b1ad; }}
    .bubble-meta .warning {{ color: var(--warning); background: #fff6de; border-color: #f0ce86; }}
    .compact-evidence {{
      margin-top: 12px;
      padding: 9px;
      border-radius: 10px;
      border: 1px solid #d7edf0;
      background: #f7fffd;
    }}
    .compact-evidence > span {{
      display: block;
      margin-bottom: 6px;
      color: #0f766e;
      font-size: 12px;
      font-weight: 900;
      text-transform: uppercase;
    }}
    .typing-bubble {{
      min-width: 190px;
      background: #ffffff;
      border-color: #cfe4f4;
    }}
    .typing-row {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      color: #53677f;
      font-size: 14px;
      font-weight: 800;
    }}
    .typing-dots {{
      display: inline-flex;
      gap: 4px;
      align-items: center;
    }}
    .typing-dots i {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #0f9f8f;
      display: block;
      animation: typingBounce 1s infinite ease-in-out;
    }}
    .typing-dots i:nth-child(2) {{ animation-delay: 0.14s; background: #2563eb; }}
    .typing-dots i:nth-child(3) {{ animation-delay: 0.28s; background: #f5b84b; }}
    @keyframes typingBounce {{
      0%, 80%, 100% {{ transform: translateY(0); opacity: 0.45; }}
      40% {{ transform: translateY(-5px); opacity: 1; }}
    }}
    @keyframes avatarPulse {{
      0% {{ box-shadow: 0 0 0 0 rgba(15, 159, 143, 0.35); }}
      70% {{ box-shadow: 0 0 0 9px rgba(15, 159, 143, 0); }}
      100% {{ box-shadow: 0 0 0 0 rgba(15, 159, 143, 0); }}
    }}
    .compare-chat {{
      max-width: 1120px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 14px;
    }}
    .compare-chat .message {{
      margin: 0;
    }}
    .composer {{
      border-top: 1px solid var(--line);
      background: #f8fcff;
      padding: 14px 18px;
      position: sticky;
      bottom: 0;
      z-index: 5;
    }}
    form {{
      max-width: 980px;
      margin: 0 auto;
    }}
    textarea, select {{
      width: 100%;
      border: 1px solid #b9c6d6;
      border-radius: 10px;
      background: white;
      color: var(--ink);
      font: inherit;
    }}
    textarea {{
      min-height: 72px;
      resize: vertical;
      padding: 12px 14px;
    }}
    .controls {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 10px;
      margin-top: 10px;
    }}
    select {{
      padding: 10px 11px;
    }}
    .send-row {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      margin-top: 10px;
    }}
    button {{
      border: 0;
      border-radius: 10px;
      padding: 11px 16px;
      background: linear-gradient(135deg, #2563eb, #0f9f8f);
      color: white;
      font-weight: 900;
      cursor: pointer;
    }}
    button.secondary {{
      background: #fff8e8;
      color: #8a5200;
      border: 1px solid #efcf8e;
    }}
    button.ghost {{
      background: #ffffff;
      color: #53677f;
      border: 1px solid #d5e1ec;
    }}
    .inspect-card {{
      border: 1px solid var(--line);
      background: #ffffff;
      border-radius: 10px;
      padding: 13px;
      margin-bottom: 12px;
    }}
    .inspect-title {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      color: #55677d;
      font-size: 12px;
      font-weight: 900;
      text-transform: uppercase;
    }}
    .inspect-title b {{
      color: #174e8a;
      text-transform: none;
    }}
    .inspect-metrics {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-top: 12px;
    }}
    .inspect-metrics span {{
      border: 1px solid #e2e9f2;
      border-radius: 8px;
      padding: 8px;
      color: #66758a;
      font-size: 12px;
    }}
    .inspect-metrics b {{
      display: block;
      color: var(--ink);
      font-size: 18px;
    }}
    .chat-tool-path {{
      margin-top: 10px;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .path-node {{
      color: #0b5f83;
      background: #e6fbf8;
      border: 1px solid #a9e4dd;
      border-radius: 999px;
      padding: 5px 9px;
      font-size: 12px;
      font-weight: 900;
    }}
    .path-arrow, .path-empty {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
    }}
    .inspect-step {{
      border-top: 1px solid #e6edf5;
      padding-top: 10px;
      margin-top: 10px;
    }}
    .inspect-step summary {{
      cursor: pointer;
      display: grid;
      grid-template-columns: 52px minmax(0, 1fr) auto;
      gap: 8px;
      align-items: center;
      font-size: 12px;
      font-weight: 900;
    }}
    .inspect-step em {{
      color: var(--muted);
      font-style: normal;
      text-transform: uppercase;
    }}
    pre {{
      overflow-x: auto;
      white-space: pre-wrap;
      background: #101b2d;
      color: #dceaff;
      border-radius: 8px;
      padding: 10px;
      font-size: 12px;
    }}
    .inspect-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
    }}
    .quiet {{
      color: var(--muted);
      line-height: 1.45;
    }}
    @media (max-width: 1000px) {{
      .app {{ grid-template-columns: 1fr; grid-template-rows: minmax(0, 1fr); }}
      .sidebar, .inspector {{ display: none; }}
      .chat-shell {{ height: 100vh; }}
      .compare-chat, .controls {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="brand"><div class="logo">CA</div><span>CommerceOps</span></div>
      <div class="nav-title">Scenarios</div>
      {"".join(f'<div class="scenario-pill {"active" if scenario == value else ""}">{label}</div>' for value, label in scenario_options)}
      <div class="nav-title">Inventory</div>
      <div class="scenario-pill">iPhone - 15 in stock</div>
      <div class="scenario-pill">iPad - 8 in stock</div>
      <div class="scenario-pill">MacBook - out of stock</div>
      <div class="nav-title">Tool Coverage</div>
      <div class="scenario-pill">Catalog search / details / compare</div>
      <div class="scenario-pill">Checkout total / tax / shipping</div>
      <div class="scenario-pill">Policy / payment / order tracking</div>
    </aside>
    <main class="chat-shell">
      <header class="chat-header">
        <div>
          <h1>Chat Assistant</h1>
          <p>{html.escape(scenario_label(scenario))} / tool-grounded ReAct answer</p>
        </div>
        <div class="header-badges">
          <span>Tools: {len(TOOLS)}</span>
          <span>Trace on demand</span>
          <span>{html.escape(view_mode)}</span>
        </div>
      </header>
      <section class="chat-log">{transcript}</section>
      <section class="composer">
        <form method="post">
          <textarea id="query" name="query">{query_value}</textarea>
          <div class="controls">
            <select id="scenario" name="scenario">{scenario_html}</select>
            <select name="agent_version">
              <option value="chatbot" {chatbot_selected}>Chatbot</option>
              <option value="v2" {v2_selected}>Agent V2</option>
              <option value="v1" {v1_selected}>Agent V1</option>
            </select>
            <select name="mode">{mode_html}</select>
          </div>
          <div class="send-row">
            <button type="submit" name="view_mode" value="single">Send</button>
            <button type="submit" name="view_mode" value="compare" class="secondary">Compare Chatbot / V1 / V2</button>
            <button type="submit" name="view_mode" value="reset" class="ghost">Reset chat</button>
          </div>
        </form>
      </section>
    </main>
    {inspector_html}
  </div>
  <script>
    const scenarioDefaults = {{
      checkout: "Tôi muốn mua 2 iPhone, dùng mã WINNER và giao tới Hà Nội. Tổng tiền là bao nhiêu?",
      parser_recovery: "Tôi có mua được iPhone không? Demo lỗi parser single quote.",
      product_advice: "Tôi nên mua iPhone hay iPad cho học tập và làm việc nhẹ? So sánh giúp tôi.",
      stock_block: "Tôi muốn mua 1 MacBook và giao tới Sài Gòn. Có mua được không?",
      coupon_invalid: "Tôi muốn mua 1 iPad, dùng mã LEGACY và giao tới Sài Gòn. Tổng tiền là bao nhiêu?"
    }};
    const scenarioSelect = document.getElementById("scenario");
    const queryBox = document.getElementById("query");
    const chatLog = document.querySelector(".chat-log");
    const form = document.querySelector(".composer form");
    let lastDefault = scenarioDefaults[scenarioSelect.value] || "";
    const scrollChatToBottom = () => {{
      if (chatLog) {{
        chatLog.scrollTop = chatLog.scrollHeight;
      }}
    }};
    requestAnimationFrame(scrollChatToBottom);
    window.addEventListener("load", () => {{
      scrollChatToBottom();
      setTimeout(scrollChatToBottom, 80);
      setTimeout(scrollChatToBottom, 250);
    }});
    scenarioSelect.addEventListener("change", () => {{
      const nextDefault = scenarioDefaults[scenarioSelect.value] || "";
      if (!queryBox.value.trim() || queryBox.value === lastDefault) {{
        queryBox.value = nextDefault;
      }}
      lastDefault = nextDefault;
    }});
    form.addEventListener("submit", (event) => {{
      const action = event.submitter ? event.submitter.value : "single";
      if (action === "reset") {{
        return;
      }}
      const text = queryBox.value.trim();
      if (!text || !chatLog) {{
        return;
      }}
      const escapedText = text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
      chatLog.insertAdjacentHTML("beforeend", `
        <div class="message user pending-user"><div class="bubble"><p>${{escapedText}}</p></div></div>
        <div class="message assistant pending-assistant">
          <div class="avatar thinking">AI</div>
          <div class="bubble typing-bubble">
            <div class="typing-row">
              <span>Assistant đang suy nghĩ</span>
              <span class="typing-dots"><i></i><i></i><i></i></span>
            </div>
          </div>
        </div>
      `);
      scrollChatToBottom();
    }});
  </script>
</body>
</html>"""


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_html(render_chat_page(history=CHAT_HISTORY))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        form = parse_qs(body)
        query = form.get("query", [""])[0].strip()
        mode = form.get("mode", ["scripted"])[0]
        agent_version = form.get("agent_version", ["v2"])[0]
        scenario = form.get("scenario", ["checkout"])[0]
        view_mode = form.get("view_mode", ["single"])[0]

        try:
            if view_mode == "reset":
                CHAT_HISTORY.clear()
                self.send_html(
                    render_chat_page(
                        mode=mode,
                        agent_version=agent_version,
                        scenario=scenario,
                        history=CHAT_HISTORY,
                    )
                )
                return
            max_steps = int(os.getenv("OLLAMA_MAX_STEPS", "3")) if mode.startswith("ollama:") else 6
            if view_mode == "compare":
                comparison = run_comparison(mode, query, scenario, max_steps=max_steps)
                CHAT_HISTORY.append({"query": query, "comparison": comparison})
                page = render_chat_page(
                    query=query,
                    mode=mode,
                    agent_version=agent_version,
                    scenario=scenario,
                    history=CHAT_HISTORY,
                    view_mode=view_mode,
                )
            else:
                if agent_version == "chatbot":
                    llm, provider_label = build_chatbot_llm(mode, query, scenario)
                    result = run_chatbot_with_trace(llm, query)
                else:
                    llm, provider_label = build_llm(mode, query, agent_version, scenario)
                    result = run_agent_with_trace(llm, query, agent_version=agent_version, max_steps=max_steps)
                result["provider"] = provider_label
                CHAT_HISTORY.append({"query": query, "result": result})
                page = render_chat_page(
                    query=query,
                    mode=mode,
                    agent_version=agent_version,
                    scenario=scenario,
                    history=CHAT_HISTORY,
                    view_mode=view_mode,
                )
        except requests.exceptions.ReadTimeout:
            error = (
                "Ollama timed out. Try 'Ollama live - qwen3:8b', shorten the question, "
                "or set OLLAMA_TIMEOUT=600 before running the UI."
            )
            CHAT_HISTORY.append({"query": query, "error": error})
            page = render_chat_page(
                query=query,
                mode=mode,
                agent_version=agent_version,
                scenario=scenario,
                view_mode=view_mode,
                history=CHAT_HISTORY,
            )
        except Exception as exc:
            CHAT_HISTORY.append({"query": query, "error": str(exc)})
            page = render_chat_page(
                query=query,
                mode=mode,
                agent_version=agent_version,
                scenario=scenario,
                view_mode=view_mode,
                history=CHAT_HISTORY,
            )
        self.send_html(page)

    def send_html(self, content):
        payload = content.encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, format, *args):
        return


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    host = os.getenv("DEMO_UI_HOST", "127.0.0.1")
    port = int(os.getenv("DEMO_UI_PORT", "8000"))
    server = None
    for candidate_port in range(port, port + 20):
        try:
            server = ReusableThreadingHTTPServer((host, candidate_port), DemoHandler)
            port = candidate_port
            break
        except OSError as exc:
            if exc.errno != 98:
                raise
    if server is None:
        raise OSError(f"No available port found from {port} to {port + 19}.")
    print(f"Demo UI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDemo UI stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
