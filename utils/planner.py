# utils/planner.py
import os
import httpx
import json
import pandas as pd

def build_promo_plan(slow_sku_df: pd.DataFrame, discount_default: int) -> pd.DataFrame:
    """
    Nhận DataFrame các SKU bán chậm, dùng LLM để tạo kế hoạch chi tiết
    và trả về một DataFrame kế hoạch mới.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY")

    if slow_sku_df is None or slow_sku_df.empty:
        return pd.DataFrame([{"error": "Không có sản phẩm tồn kho chậm để lập kế hoạch."}])

    model = "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1/models/{model}:generateContent?key={api_key}"

    # Chuyển DataFrame thành một chuỗi tóm tắt đơn giản cho AI
    # (Chỉ lấy 10 sản phẩm tồn kho lâu nhất để AI tập trung)
    top_slow_skus = (
        slow_sku_df.sort_values("days_of_stock", ascending=False)
        .head(10)[["name", "days_of_stock", "promo_suggest"]]
    )
    skus_summary = top_slow_skus.to_string(index=False)

    prompt = (
        "Bạn là chuyên gia lập kế hoạch Marketing (Marketing Planner).\n"
        "Dựa trên danh sách các sản phẩm tồn kho lâu ('slow-moving SKUs') dưới đây, hãy tạo một **kế hoạch khuyến mãi chi tiết trong 4 tuần**.\n\n"
        "YÊU CẦU QUAN TRỌNG:\n"
        "1. Tạo kế hoạch cho 4 tuần (Tuần 1, Tuần 2, Tuần 3, Tuần 4).\n"
        "2. Tập trung vào các sản phẩm tồn kho lâu nhất trước.\n"
        f"3. Mức giảm giá mặc định (nếu AI tự đề xuất) nên xoay quanh {discount_default}%.\n"
        "4. Trả về KẾT QUẢ DUY NHẤT là một JSON array (danh sách JSON), KHÔNG thêm bất kỳ văn bản nào khác.\n\n"
        "ĐỊNH DẠNG JSON:\n"
        "Mỗi object trong array phải có 6 keys:\n"
        "- `week` (string, vd: 'Tuần 1')\n"
        "- `product_name` (string, tên sản phẩm chính)\n"
        "- `promo_type` (string, vd: 'Flash Sale', 'Mua 1 Tặng 1', 'Combo Giảm Sốc', 'Giảm giá trực tiếp')\n"
        "- `discount_suggestion` (string, vd: 'Giảm 20%', 'Mua 2 tặng 1 Vớ', 'Combo 99k')\n"
        "- `channel_focus` (string, vd: 'Lazada, Shopee', 'Tiktok, Facebook', 'Tất cả các kênh')\n"
        "- `goal` (string, vd: 'Xả hàng tồn kho', 'Tăng nhận diện', 'Kích cầu cuối tuần')\n\n"
        f"DANH SÁCH SẢN PHẨM TỒN KHO:\n{skus_summary}\n\n"
        "TRẢ VỀ JSON ARRAY:"
    )

    headers = {"Content-Type": "application/json"}
    generation_config = {
        "maxOutputTokens": 8192,
        "temperature": 0.5, # Cần kế hoạch logic, không quá sáng tạo
        "topP": 0.95
    }
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": generation_config
    }

    try:
        resp = httpx.post(url, headers=headers, json=body, timeout=120)

        if resp.status_code != 200:
            return pd.DataFrame([{"error": f"Gemini HTTP {resp.status_code}", "message": resp.text[:200]}])

        data = resp.json()
        text_out = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()

        if not text_out:
            return pd.DataFrame([{"error": "AI không trả về kế hoạch."}])
        
        # Dọn dẹp ```json ... ```
        if text_out.startswith("```"):
            lines = text_out.splitlines()
            lines = [line for line in lines if not line.strip().startswith("```")]
            text_out = "\n".join(lines).strip()

        try:
            # Chuyển JSON text thành DataFrame
            plan_data = json.loads(text_out)
            plan_df = pd.DataFrame(plan_data)
            return plan_df
        except Exception as e:
            print(f"Lỗi parse JSON từ AI: {e}\nResponse: {text_out[:500]}")
            return pd.DataFrame([{"error": "Lỗi khi đọc kế hoạch từ AI", "message": str(e)}])

    except Exception as e:
        return pd.DataFrame([{"error": "Lỗi gọi API kế hoạch", "message": str(e)}])