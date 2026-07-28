# Báo Cáo Cá Nhân: Lab 3 - Chatbot vs ReAct Agent

- **Họ và tên**: Hoang Sy Toan
- **Mã sinh viên**: 2A202601273
- **Ngày**: 2026-07-28

---

## I. Đóng Góp Kỹ Thuật

Trong bài lab này, em triển khai các thành phần chính để so sánh chatbot baseline với ReAct Agent trong bối cảnh trợ lý e-commerce.

### Module đã thực hiện

| Module | Nội dung |
| :--- | :--- |
| `src/chatbot/chatbot.py` | Xây chatbot baseline chỉ gọi LLM đúng một lần, không dùng tool. |
| `src/tools/tools.py` | Tạo bộ tool deterministic cho catalog, coupon, shipping, tax, policy, order tracking và tính tổng đơn/kho. |
| `src/agent/agent.py` | Lắp Agent V1 với vòng lặp `Thought -> Action -> Observation -> Final Answer`. |
| `src/agent/agent_v2.py` | Cải thiện parser ở Agent V2 để phục hồi lỗi malformed arguments. |
| `scripts/run_lab_evaluation.py` | Chạy evaluation 5 case trên cả chatbot và agent. |
| `scripts/run_ablation.py` | So sánh Agent V1 và V2 trên lỗi parser. |
| `scripts/run_live_demo.py` | Chạy live demo bằng Ollama local `qwen3:8b` hoặc DeepSeek. |
| `scripts/run_demo_ui.py` | Giao diện demo local có chọn model, chọn Agent V1/V2 và xem trace từng bước. |
| `artifacts/traces/` | Lưu failed trace và recovered trace đã sanitize. |

### Điểm nổi bật trong code

- Chatbot baseline giữ đúng protocol: `system prompt + user message -> 1 LLM call -> final response`.
- Tool trả lỗi nghiệp vụ dưới dạng dữ liệu có cấu trúc, ví dụ:

```python
{"ok": False, "error": "item_not_found", "message": "..."}
```

- Agent không để model tự sinh `Observation`. Ứng dụng parse `Action`, gọi tool thật, rồi tự append `Observation` vào prompt bước sau.
- Có `max_steps` để tránh vòng lặp vô hạn.
- Có regression test chứng minh V1 fail và V2 pass trên cùng một lỗi.
- Có bonus monitoring gồm token, latency và cost estimate trong evaluation.
- Có live demo bằng Ollama/DeepSeek để kiểm tra model thật vẫn gọi tool qua ReAct loop.
- Có scenario UI trực quan cho thấy Agent V1 fail parser còn Agent V2 recover trên cùng action dùng single quote.
- Có tool `calculate_order_total` để kết quả tổng tiền được tính bằng code, không để model tự nhẩm trong câu trả lời.

---

## II. Case Study Debug

### Mô tả lỗi

Agent V1 gặp lỗi khi model trả về action có tham số kiểu Python dict dùng single quote:

```text
Thought: Need stock.
Action: check_stock({'item_name': 'iPhone'})
```

Đường đi kỳ vọng:

```text
check_stock -> Observation -> Final Answer
```

Đường đi thực tế ở V1:

```text
parse_error -> safe fallback
```

### Nguồn log / trace

- `artifacts/traces/failed_trace_v1.json`
- `artifacts/traces/recovered_trace_v2.json`
- `tests/test_agent_recovery.py`

### Chẩn đoán

Lỗi nằm ở **Parser**, không phải ở tool. Tool `check_stock` hoạt động đúng khi nhận input hợp lệ. Nguyên nhân là parser V1 chỉ chấp nhận JSON strict:

```json
{"item_name": "iPhone"}
```

Trong khi output của model có dạng Python literal:

```python
{'item_name': 'iPhone'}
```

Do đó `json.loads()` fail, Agent không gọi được tool và rơi vào safe fallback.

### Cách sửa

Agent V2 giữ nguyên hướng parse JSON strict trước. Nếu thất bại, V2 dùng `ast.literal_eval()` để parse an toàn dict literal:

```python
json.loads(raw_args)
# nếu fail:
ast.literal_eval(raw_args)
```

Đây là thay đổi nhỏ nhất gắn trực tiếp với failed trace, không sửa theo cảm giác.

### Before / After

| Phiên bản | Kết quả |
| :--- | :--- |
| Agent V1 | Không parse được args, không gọi tool, trả safe fallback. |
| Agent V2 | Parse được args, gọi `check_stock`, trả final answer đúng. |

---

## III. Bài Học Cá Nhân: Chatbot vs ReAct Agent

### 1. Reasoning

Chatbot baseline chỉ sinh câu trả lời trực tiếp. Với câu hỏi tĩnh như chính sách đổi trả hoặc giờ làm việc, chatbot nhanh và đủ tốt.

ReAct Agent phù hợp hơn khi câu hỏi cần nhiều bước. Ví dụ với yêu cầu mua iPhone, Agent cần kiểm tra tồn kho, kiểm tra coupon, tính phí ship, rồi gọi tool tính tổng chính xác.

### 2. Reliability

Agent không tự nhiên đáng tin hơn chatbot. Nếu parser yếu, prompt mơ hồ hoặc tool contract không rõ, Agent có thể fail theo nhiều cách: gọi sai tool, truyền sai tham số, lặp action hoặc kết luận quá sớm.

Vì vậy trace quan trọng hơn câu trả lời cuối. Trace cho biết Agent đã đi đúng đường hay chỉ tình cờ trả lời đúng.

### 3. Observation

Observation là điểm khác biệt lớn giữa chatbot và agent. Chatbot có thể nói một con số nghe hợp lý, nhưng không có bằng chứng. Agent chỉ nên trả lời sau khi có Observation từ tool.

Trong bài này, các Observation như `stock`, `discount_percent`, `shipping_cost` và `total` giúp Agent đưa ra câu trả lời grounded.

---

## IV. Cải Tiến Tương Lai

Nếu mở rộng hệ thống này thành production agent, em đề xuất:

- Thêm schema validation bằng Pydantic cho tool arguments.
- Tích hợp live provider như Ollama hoặc DeepSeek nhưng giữ test deterministic bằng `ScriptedLLM`.
- Mở rộng đo latency, token usage và estimated cost thành dashboard theo ngày.
- Thêm guardrail phát hiện repeated action phức tạp hơn.
- Tách tool registry thành cấu hình rõ ràng để dễ thêm tool mới.
- Thêm human escalation khi agent không đủ bằng chứng hoặc gặp lỗi nghiệp vụ nhạy cảm.

---

## Command Tái Tạo

```bash
python3 -m pytest -q
python3 scripts/run_lab_evaluation.py
python3 scripts/run_ablation.py
python3 scripts/run_live_demo.py
python3 scripts/run_demo_ui.py
```

Kết quả kỳ vọng:

- Toàn bộ unit test pass.
- Evaluation tạo/cập nhật:
  - `artifacts/evaluation/raw_results.json`
  - `artifacts/evaluation/summary.json`
  - `artifacts/evaluation/ablation_results.json`
- `run_live_demo.py` cần Ollama hoặc DeepSeek đã được cấu hình; `run_demo_ui.py` khởi động demo UI local.
