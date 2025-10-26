import os
import httpx
import json

# ------------------------------
# Hàm gen báo cáo insights
# ------------------------------
def gen_insights(metrics: dict):
    """
    Nhận dữ liệu metrics ĐÃ ĐƯỢC TÓM TẮT (dạng chuỗi và số đơn giản), 
    trả về báo cáo phân tích.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "⚠️ Missing GEMINI_API_KEY in .env"

    model = "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1/models/{model}:generateContent?key={api_key}"

    # === [SỬA LỖI] Prompt mới, hoạt động với dữ liệu tóm tắt (toàn bộ là chuỗi/số) ===
    prompt = (
        "Bạn là chuyên gia phân tích kinh doanh. Dưới đây là dữ liệu tóm tắt:\n"
        f"```\n{json.dumps(metrics, indent=2, ensure_ascii=False)}\n```\n\n"
        "Hãy viết một báo cáo phân tích ngắn gọn, thân thiện.\n\n"
        "YÊU CẦU QUAN TRỌNG:\n"
        "1. BẮT BUỘC chia báo cáo thành 3 phần, bắt đầu bằng các emoji: 1️⃣, 2️⃣, và 3️⃣.\n"
        "2. Dùng emoji, tiêu đề phụ và ngắt dòng để báo cáo dễ đọc.\n"
        "3. LUÔN LUÔN phải có phần 3️⃣ (Gợi ý khuyến mãi). Nếu không có gợi ý, ghi: '3️⃣ Gợi ý khuyến mãi\n- Không có gợi ý đặc biệt nào.'\n"
        "4. Chỉ phân tích dựa trên dữ liệu tóm tắt được cung cấp. Đưa ra nhận xét, đặc biệt là ở Phần 2 (Insight) và Phần 3 (Gợi ý)."
    )


    headers = {"Content-Type": "application/json"}
    
    generation_config = {
        "maxOutputTokens": 8192, 
        "temperature": 0.7,
        "topP": 0.95
    }

    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation_config 
    }

    try:
        resp = httpx.post(url, headers=headers, json=body, timeout=90)

        if resp.status_code != 200:
            return f"⚠️ Gemini HTTP {resp.status_code}: {resp.text[:200]}"

        candidate = resp.json().get("candidates", [{}])[0]
        finish_reason = candidate.get("finishReason", "UNKNOWN")
        text = candidate.get("content", {}).get("parts", [{}])[0].get("text", "").strip()

        if not text:
            return "⚠️ Gemini API returned empty response"
        
        if finish_reason == "MAX_TOKENS":
            text += "\n\n... (⚠️ Phản hồi bị cắt ngắn do đạt giới hạn token) ..."

        cleaned = (
            text.replace("##", "").replace("**", "").replace("* ", "")
                .replace("\n\n\n", "\n\n").strip()
        )
        cleaned = cleaned.replace("1️⃣", "\n\n1️⃣").replace("2️⃣", "\n\n2️⃣").replace("3️⃣", "\n\n3️⃣")

        return f"🧾 BÁO CÁO PHÂN TÍCH DỮ LIỆU BÁN HÀNG\n\n{cleaned}"

    except Exception as e:
        return f"⚠️ Request failed: {str(e)[:300]}"


# ------------------------------
# Hàm parse lệnh user -> intent/action
# (Hàm này đã tốt, giữ nguyên)
# ------------------------------
def parse_user_command(text: str, metrics=None, slow_sku=None) -> dict:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"action": "UNKNOWN", "params": {}, "message": "⚠️ Missing GEMINI_API_KEY"}

    model = "gemini-2.0-flash" 
    url = f"https://generativelanguage.googleapis.com/v1/models/{model}:generateContent?key={api_key}"

    # Dọn dẹp metrics cho hàm này (nếu có)
    clean_metrics_for_parse = {}
    if metrics:
         clean_metrics_for_parse["total_revenue"] = metrics.get("total_revenue", 0)
    
    prompt = f"""
Bạn là trợ lý phân tích kinh doanh. Người dùng nhập lệnh:
"{text}"
Dữ liệu hiện có:
- Tổng doanh thu: {clean_metrics_for_parse.get('total_revenue', 'N/A')}
- SKU chậm bán: {len(slow_sku) if slow_sku is not None else 0}
Phân loại intent thành một trong các loại: PROMO_PLAN, REPORT, ANALYZE_CHANNEL, UNKNOWN.
Trả về JSON duy nhất, ví dụ:
{{"action": "PROMO_PLAN", "params": {{"discount": 12}}, "message": "Tạo promo plan cho SKU chậm bán."}}
Không thêm văn bản nào ngoài JSON.
"""

    headers = {"Content-Type": "application/json"}
    
    generation_config = {
        "maxOutputTokens": 2048,
        "temperature": 0.1
    }
    
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation_config
    }

    try:
        resp = httpx.post(url, headers=headers, json=body, timeout=90)

        if resp.status_code != 200:
            return {"action": "UNKNOWN", "params": {}, "message": f"⚠️ Gemini HTTP {resp.status_code}: {resp.text[:200]}"}

        data = resp.json()
        text_out = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()

        if not text_out:
            return {"action": "UNKNOWN", "params": {}, "message": "⚠️ Gemini trả về rỗng"}

        if text_out.startswith("```"):
            lines = text_out.splitlines()
            lines = [line for line in lines if not line.strip().startswith("```")]
            text_out = "\n".join(lines).strip()

        try:
            return json.loads(text_out)
        except Exception:
            return {"action": "UNKNOWN", "params": {}, "message": f"⚠️ Gemini trả về không phải JSON: {text_out[:300]}"}

    except Exception as e:
        return {"action": "UNKNOWN", "params": {}, "message": f"⚠️ Request failed: {str(e)[:300]}"}