# main.py — Business Assistant AI (Agent MVP)
import os
import re
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv
from io import BytesIO
import gspread
from google.oauth2.service_account import Credentials
import json # Ensure json is imported

# === utils của bạn ===
from utils.sheets import read_sheet
from utils.analytics import compute_metrics
from utils.llm import gen_insights
# === Import build_promo_plan from planner (Rule-based version) ===
from utils.planner import build_promo_plan
from utils.charts import generate_all_charts

# ----------------- ENV / PAGE -----------------
load_dotenv()
st.set_page_config(page_title="Business Assistant AI (Agent MVP)", layout="wide")
st.title("🤖 Business Assistant AI — Agent MVP")

# Define necessary paths early
CREDS_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

# ----------------- HELPERS (Moved Up!) -----------------
def _gc(scopes):
    if not CREDS_PATH or not os.path.exists(CREDS_PATH):
        raise RuntimeError("Thiếu GOOGLE_APPLICATION_CREDENTIALS hoặc đường dẫn không tồn tại.")
    creds = Credentials.from_service_account_file(CREDS_PATH, scopes=scopes)
    return gspread.authorize(creds)

def read_sheet(sheet_name: str) -> pd.DataFrame:
    sheet_id_to_read = st.session_state.get("sheet_id") # Always use session state ID
    if not sheet_id_to_read:
        st.warning("Chưa cấu hình Google Sheet ID trong sidebar.")
        return pd.DataFrame()

    try:
        gc = _gc(["https://www.googleapis.com/auth/spreadsheets.readonly"])
        sh = gc.open_by_key(sheet_id_to_read)
        ws = sh.worksheet(sheet_name)
        rows = ws.get_all_records()
        if not rows:
            #st.warning(f"Tab '{sheet_name}' trống hoặc không có dữ liệu.") # Reduce noise
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        if 'sku' in df.columns:
            df['sku'] = df['sku'].astype(str)
        return df
    except gspread.exceptions.WorksheetNotFound:
        st.warning(f"Không tìm thấy tab '{sheet_name}' trong Google Sheet '{sheet_id_to_read}'.")
        return pd.DataFrame()
    except gspread.exceptions.APIError as e:
        st.error(f"Lỗi API Google Sheets khi đọc tab '{sheet_name}': {e}. Kiểm tra lại Sheet ID và quyền truy cập.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Lỗi không xác định khi đọc tab '{sheet_name}': {e}")
        return pd.DataFrame()

def write_promo_plan_to_sheet(sheet_id: str, promo_df: pd.DataFrame) -> str:
    if not sheet_id: raise ValueError("Sheet ID không được trống khi ghi.")
    if promo_df is None or promo_df.empty: return "Không có dữ liệu promo plan để ghi."
    gc = _gc(["https://www.googleapis.com/auth/spreadsheets"])
    sh = gc.open_by_key(sheet_id)
    try:
        ws = sh.worksheet("promo_plan"); ws.clear()
    except gspread.exceptions.WorksheetNotFound:
        ws = sh.add_worksheet(title="promo_plan", rows=max(100, promo_df.shape[0]+10), cols=max(20, promo_df.shape[1]+2))
    except gspread.exceptions.APIError as e: raise RuntimeError(f"Lỗi API Google Sheets khi truy cập tab 'promo_plan': {e}") from e
    data_to_write = [promo_df.columns.tolist()] + promo_df.astype(str).values.tolist()
    try:
        ws.update(data_to_write, value_input_option='USER_ENTERED')
        return "Đã ghi tab 'promo_plan' ✅"
    except gspread.exceptions.APIError as e: raise RuntimeError(f"Lỗi API Google Sheets khi ghi dữ liệu: {e}") from e

def read_agent_state(sheet_id: str) -> dict:
    if not sheet_id: return {}
    try:
        gc = _gc(["https://www.googleapis.com/auth/spreadsheets.readonly"])
        sh = gc.open_by_key(sheet_id); ws = sh.worksheet("agent_state")
        rows = ws.get_all_records()
        return {str(r.get("key","")).strip(): str(r.get("value","")).strip() for r in rows if r and str(r.get("key","")).strip()}
    except gspread.exceptions.WorksheetNotFound: return {}
    except gspread.exceptions.APIError as e: st.warning(f"Lỗi API khi đọc agent_state: {e}."); return {}
    except Exception as e: st.warning(f"Lỗi đọc agent_state: {e}."); return {}

def write_agent_state(sheet_id: str, kv: dict) -> str:
    if not sheet_id: raise ValueError("Sheet ID không được trống khi ghi state.")
    gc = _gc(["https://www.googleapis.com/auth/spreadsheets"]); sh = gc.open_by_key(sheet_id)
    try:
        ws = sh.worksheet("agent_state"); ws.clear()
    except gspread.exceptions.WorksheetNotFound: ws = sh.add_worksheet(title="agent_state", rows=max(50, len(kv)+5), cols=2)
    except gspread.exceptions.APIError as e: raise RuntimeError(f"Lỗi API Google Sheets khi truy cập tab 'agent_state': {e}") from e
    data = [["key","value"]] + [[str(k), str(v)] for k,v in kv.items()]
    try: ws.update(data); return "Đã lưu cấu hình agent ✅"
    except gspread.exceptions.APIError as e: raise RuntimeError(f"Lỗi API Google Sheets khi ghi agent_state: {e}") from e

def clean_bullets(text: str) -> list[str]:
    text = str(text or "").strip()
    if not text or text.startswith("⚠️"): return []
    text = re.sub(r"[*•_#]+", "", text); text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(1️⃣|2️⃣|3️⃣)", r"\n\1 ", text)
    text = re.sub(r"(?<![123]️⃣\s)(Gợi ý khuyến mãi)", r"\n3️⃣ \1", text, flags=re.IGNORECASE)
    parts = re.split(r"(?:\n|^)(?=[123]️⃣)", text)
    merged_parts = []; current_emoji = None
    for p in parts:
        p_stripped = p.strip()
        if not p_stripped or "BÁO CÁO" in p_stripped.upper(): continue
        p_content_only = re.sub(r"^[123]️⃣\s*", "", p_stripped).strip()
        if not p_content_only: continue
        part_emoji = p_stripped[0] if p_stripped and p_stripped[0] in ["1️⃣","2️⃣","3️⃣"] else None
        if merged_parts and part_emoji is not None and part_emoji == current_emoji: merged_parts[-1] += "\n\n" + p_stripped
        else: merged_parts.append(p_stripped); current_emoji = part_emoji
    # Only return if structure looks correct (e.g., starts with expected emojis)
    if merged_parts and all(p[0] in ["1️⃣","2️⃣","3️⃣"] for p in merged_parts): return merged_parts
    else: return [text] # Fallback to returning cleaned text as one block if structure is unexpected

def to_number(s):
    if s is None: return pd.Series([0.0])
    if not isinstance(s, pd.Series): s = pd.Series(s, dtype="object")
    s = s.astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    s = s.str.replace(r"[^\d.\-]", "", regex=True) # Remove any remaining non-numeric after separator handling
    return pd.to_numeric(s, errors="coerce").fillna(0.0)

# --- Session state defaults ---
default_values = {
    "analyzed": False, "data": None, "metrics": None, "insights": None,
    "inv_df": None, "slow_sku": None, "sheet_id": os.getenv("SHEET_ID", ""),
    "dos_threshold": 60, "discount_default": 12, "filter_channel": None,
}
for k, v in default_values.items(): st.session_state.setdefault(k, v)

# --- Define CHANNEL_KEYWORDS after Session State ---
CHANNEL_KEYWORDS = {"shopee": "Shopee", "lazada": "Lazada", "tiktok": "Tiktok", "facebook": "Facebook", "fb": "Facebook", "web": "Web"}

# ----------------- SIDEBAR (Can now call Helpers) -----------------
st.sidebar.header("🤖 Điều khiển Agent"); st.sidebar.markdown("---")
with st.sidebar.expander("⚙️ Cấu hình Sheet & Ngưỡng"):
    sheet_id = st.text_input("🔗 Google Sheet ID", st.session_state["sheet_id"], help="Đoạn giữa /d/ và /edit", key="sheet_id_input_expander")
    if sheet_id != st.session_state.get("sheet_id"):
        st.session_state["sheet_id"] = sheet_id
        if sheet_id: os.environ["SHEET_ID"] = sheet_id
        st.rerun() # Rerun to potentially reload state or update env var usage
    current_sheet_id_for_state = st.session_state.get("sheet_id")
    state = read_agent_state(current_sheet_id_for_state) if current_sheet_id_for_state else {}
    dos_threshold_default = int(state.get("dos_threshold", 60))
    discount_default_default = int(state.get("discount_default", 12))
    dos_threshold = st.number_input("Ngưỡng days_of_stock", 15, 180, st.session_state.get("dos_threshold", dos_threshold_default), step=5, key="dos_threshold_input_expander")
    discount_default = st.number_input("Giảm giá mặc định (%)", 5, 50, st.session_state.get("discount_default", discount_default_default), step=1, key="discount_default_input_expander")
    if dos_threshold != st.session_state.get("dos_threshold"): st.session_state["dos_threshold"] = dos_threshold
    if discount_default != st.session_state.get("discount_default"): st.session_state["discount_default"] = discount_default
    col_mem1, col_mem2 = st.columns(2)
    if col_mem1.button("💾 Lưu"): # Shorter button text
        current_sheet_id_for_save = st.session_state.get("sheet_id")
        if current_sheet_id_for_save:
            try: msg = write_agent_state(current_sheet_id_for_save, {"dos_threshold": st.session_state["dos_threshold"], "discount_default": st.session_state["discount_default"]}); st.sidebar.success(msg)
            except Exception as e: st.sidebar.error(f"Lỗi lưu: {e}")
        else: st.sidebar.warning("Nhập Sheet ID.")
    if col_mem2.button("🔄 Nạp"): # Shorter button text
         current_sheet_id_for_load = st.session_state.get("sheet_id")
         if current_sheet_id_for_load:
            try:
                state = read_agent_state(current_sheet_id_for_load)
                st.session_state["dos_threshold"] = int(state.get("dos_threshold", 60))
                st.session_state["discount_default"] = int(state.get("discount_default", 12))
                st.sidebar.success("Đã nạp.")
                st.rerun()
            except Exception as e: st.sidebar.error(f"Lỗi nạp: {e}")
         else: st.sidebar.warning("Nhập Sheet ID.")

st.sidebar.markdown("---"); st.sidebar.subheader("🗣️ Ra lệnh cho agent")
user_cmd = st.sidebar.text_input("Nhập lệnh", placeholder="vd: tạo promo plan", label_visibility="collapsed")
run_cmd = st.sidebar.button("▶️ Thực thi lệnh")
st.sidebar.markdown("---")
run_analyze = st.sidebar.button("🚀 Phân tích toàn bộ dữ liệu")

# ----------------- HÀM PHÂN TÍCH & LƯU STATE -----------------
def run_analysis_and_store(channel: str | None = None):
    current_sheet_id = st.session_state.get("sheet_id")
    if not current_sheet_id: st.error("Chưa nhập Google Sheet ID."); return None, None, None, None, None # Add orders_df return
    current_dos_threshold = st.session_state.get("dos_threshold", 60)
    current_discount_default = st.session_state.get("discount_default", 12)
    try:
        data = {"orders": read_sheet("orders"), "inventory": read_sheet("inventory"), "customers": read_sheet("customers")}
        if data["orders"].empty and data["inventory"].empty:
             st.warning("Cả tab 'orders' và 'inventory' đều trống. Không thể phân tích.")
             return None, "Dữ liệu trống.", None, None, pd.DataFrame() # Return empty orders_df
    except Exception as e: st.error(f"Lỗi đọc dữ liệu: {e}"); return None, None, None, None, None
    orders_df = data.get("orders", pd.DataFrame()).copy()
    inv_df_base = data.get("inventory", pd.DataFrame()).copy()

    # --- Data Processing ---
    # 1. Ensure 'name' in orders_df
    if not orders_df.empty and 'sku' in orders_df.columns:
        orders_df['sku'] = orders_df['sku'].astype(str)
        if "name" not in orders_df.columns:
            if not inv_df_base.empty and "sku" in inv_df_base.columns and "name" in inv_df_base.columns:
                map_name = inv_df_base[["sku", "name"]].astype(str).drop_duplicates(subset=["sku"])
                orders_df = orders_df.merge(map_name, on="sku", how="left")
            if "name" not in orders_df.columns or orders_df["name"].isnull().all(): orders_df["name"] = orders_df["sku"]
            else: orders_df["name"] = orders_df["name"].fillna(orders_df["sku"])
        else: orders_df["name"] = orders_df["name"].astype(str).fillna(orders_df["sku"])
    elif not orders_df.empty: orders_df["name"] = "N/A"

    # 2. Filter orders by channel if specified
    original_orders_count = len(orders_df)
    st.session_state["filter_channel"] = None
    if channel and (not orders_df.empty) and ("channel" in orders_df.columns):
         orders_df['channel'] = orders_df['channel'].astype(str)
         filtered_df = orders_df[orders_df["channel"].str.lower() == channel.lower()]
         if filtered_df.empty and original_orders_count > 0: # Only warn if original df had data
              st.warning(f"Không tìm thấy đơn hàng nào cho kênh '{channel}'. Hiển thị dữ liệu toàn bộ.")
              # orders_df remains the original (name already added)
         elif not filtered_df.empty:
            orders_df = filtered_df
            st.session_state["filter_channel"] = channel

    # 3. Calculate basic order metrics
    metrics = {}
    date_col, qty_col, price_col = 'date', 'qty', 'unit_price'
    if not orders_df.empty and date_col in orders_df.columns:
        orders_df[date_col] = pd.to_datetime(orders_df[date_col], errors="coerce")
        if qty_col in orders_df.columns: orders_df[qty_col] = to_number(orders_df[qty_col])
        else: orders_df[qty_col] = 0
        if price_col in orders_df.columns: orders_df[price_col] = to_number(orders_df[price_col])
        else: orders_df[price_col] = 0
        orders_df = orders_df.dropna(subset=[date_col])
        if not orders_df.empty:
            orders_df["revenue"] = orders_df[qty_col] * orders_df[price_col]
            last_date = orders_df[date_col].max()
            if pd.notna(last_date):
                rev_7  = orders_df[orders_df[date_col] >= last_date - pd.Timedelta(days=6)]["revenue"].sum()
                rev_28 = orders_df[orders_df[date_col] >= last_date - pd.Timedelta(days=27)]["revenue"].sum()
                prev7_start, prev7_end = last_date - pd.Timedelta(days=13), last_date - pd.Timedelta(days=7)
                prev28_start, prev28_end = last_date - pd.Timedelta(days=55), last_date - pd.Timedelta(days=28)
                prev7  = orders_df[(orders_df[date_col] >= prev7_start) & (orders_df[date_col] <= prev7_end)]["revenue"].sum()
                prev28 = orders_df[(orders_df[date_col] >= prev28_start) & (orders_df[date_col] <= prev28_end)]["revenue"].sum()
                def pct(a, b): return float((a - b) / b * 100) if b and b != 0 else (100.0 if a > 0 else 0.0)
                metrics["total_revenue"]= float(orders_df["revenue"].sum())
                metrics["revenue_last_7d"]= float(rev_7); metrics["revenue_last_28d"]= float(rev_28)
                metrics["wow_change_pct"]= pct(rev_7, prev7); metrics["mom_change_pct"]= pct(rev_28, prev28)
    for k in ["total_revenue", "revenue_last_7d", "revenue_last_28d", "wow_change_pct", "mom_change_pct"]: metrics.setdefault(k, 0.0)

    # 4. Process inventory df
    inv_df_processed = inv_df_base.copy()
    if not inv_df_processed.empty and 'sku' in inv_df_processed.columns:
        inv_df_processed['sku'] = inv_df_processed['sku'].astype(str)
        for c in ["stock", "cost", "price"]:
            if c in inv_df_processed.columns: inv_df_processed[c] = to_number(inv_df_processed[c])
            else: inv_df_processed[c] = 0
        if 'name' not in inv_df_processed.columns:
             if 'sku' in inv_df_processed.columns: inv_df_processed['name'] = inv_df_processed['sku']
             else: inv_df_processed['name'] = 'N/A'
        else: # Ensure name is string
              inv_df_processed['name'] = inv_df_processed['name'].astype(str)


        full_orders_df = data.get("orders", pd.DataFrame()).copy() # Use original orders for velocity
        g7 = pd.DataFrame(columns=["sku", "qty_7d"]); g14 = pd.DataFrame(columns=["sku", "qty_14d"])
        if not full_orders_df.empty and date_col in full_orders_df.columns and qty_col in full_orders_df.columns and 'sku' in full_orders_df.columns:
             full_orders_df[date_col] = pd.to_datetime(full_orders_df[date_col], errors="coerce")
             full_orders_df[qty_col] = to_number(full_orders_df[qty_col])
             full_orders_df['sku'] = full_orders_df['sku'].astype(str)
             full_orders_df = full_orders_df.dropna(subset=[date_col])
             if not full_orders_df.empty:
                 last_full_date = full_orders_df[date_col].max()
                 if pd.notna(last_full_date):
                    g7 = full_orders_df[full_orders_df[date_col] >= last_full_date - pd.Timedelta(days=6)].groupby("sku", as_index=False)[qty_col].sum().rename(columns={qty_col:"qty_7d"})
                    g14 = full_orders_df[full_orders_df[date_col] >= last_full_date - pd.Timedelta(days=13)].groupby("sku", as_index=False)[qty_col].sum().rename(columns={qty_col:"qty_14d"})

        inv_df_processed = inv_df_processed.merge(g7, on="sku", how="left").merge(g14, on="sku", how="left")
        inv_df_processed["qty_7d"] = inv_df_processed["qty_7d"].fillna(0.0)
        inv_df_processed["qty_14d"] = inv_df_processed["qty_14d"].fillna(0.0)
        inv_df_processed["avg_daily_14"] = (inv_df_processed["qty_14d"] / 14).replace([np.inf, -np.inf], 0).round(1)
        stock_col = 'stock'
        if stock_col not in inv_df_processed.columns:
            inv_df_processed[stock_col] = 0
        dos_float = np.where((inv_df_processed["avg_daily_14"] > 0) & pd.notna(inv_df_processed[stock_col]) & (inv_df_processed[stock_col] >= 0), inv_df_processed[stock_col] / inv_df_processed["avg_daily_14"], np.nan)
        dos_rounded = pd.Series(dos_float).round(0)
        inv_df_processed["days_of_stock"] = dos_rounded.astype("Int64")
    else: # Handle missing inventory or sku
        for col in ["stock","cost", "price", "name", "qty_7d", "qty_14d", "avg_daily_14", "days_of_stock"]:
             if col not in inv_df_processed.columns: inv_df_processed[col] = 0 if ('qty' in col or col == 'stock') else ("N/A" if col=='name' else pd.NA)
        inv_df_processed["days_of_stock"] = inv_df_processed["days_of_stock"].astype("Int64")

    # 5. Build the promo plan
    promo_plan_df, promo_stats = build_promo_plan(inv_df_processed, dos_threshold=current_dos_threshold, default_discount=current_discount_default)
    slow_sku_for_state = promo_plan_df

    # 6. Prepare simplified data for LLM
    metrics_for_llm = {"total_revenue": metrics.get("total_revenue"), "revenue_last_7d": metrics.get("revenue_last_7d"), "revenue_last_28d": metrics.get("revenue_last_28d"), "wow_change_pct": metrics.get("wow_change_pct"), "mom_change_pct": metrics.get("mom_change_pct"), "date_range": "N/A", "top_skus_summary": "N/A", "top_channels_summary": "N/A", "slow_moving_skus_summary": "N/A", "low_stock_skus_summary": "N/A"}
    try: # Safely build summary strings
        if not orders_df.empty and date_col in orders_df.columns and pd.notna(orders_df[date_col].min()):
            metrics_for_llm["date_range"] = f"{orders_df[date_col].min().date()} to {orders_df[date_col].max().date()}"
            if 'name' in orders_df.columns and 'revenue' in orders_df.columns:
                top_skus_df = orders_df.groupby("name", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False).head(3)
                metrics_for_llm["top_skus_summary"] = "\n".join([f"- {row['name']}: {row['revenue']:,.0f} VND" for _, row in top_skus_df.iterrows()]) if not top_skus_df.empty else "Không có."
            if 'channel' in orders_df.columns and 'revenue' in orders_df.columns:
                top_channels_df = orders_df.groupby("channel", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False).head(3)
                metrics_for_llm["top_channels_summary"] = "\n".join([f"- {row['channel']}: {row['revenue']:,.0f} VND" for _, row in top_channels_df.iterrows()]) if not top_channels_df.empty else "Không có."
        if slow_sku_for_state is not None and not slow_sku_for_state.empty and 'name' in slow_sku_for_state.columns and 'days_of_stock' in slow_sku_for_state.columns:
            slow_sku_summary = slow_sku_for_state.dropna(subset=['days_of_stock']).sort_values("days_of_stock", ascending=False).head(3)[["name", "days_of_stock"]]
            metrics_for_llm["slow_moving_skus_summary"] = "\n".join([f"- {row['name']}: {row['days_of_stock']} ngày" for _, row in slow_sku_summary.iterrows()]) if not slow_sku_summary.empty else f"Không có (> {current_dos_threshold} ngày)."
        else: metrics_for_llm["slow_moving_skus_summary"] = f"Không có (> {current_dos_threshold} ngày)."
        if not inv_df_processed.empty and "days_of_stock" in inv_df_processed.columns and 'name' in inv_df_processed.columns:
            inv_df_numeric_dos = inv_df_processed.dropna(subset=['days_of_stock'])
            # Ensure DoS is numeric after dropna for comparison
            inv_df_numeric_dos['days_of_stock_num'] = pd.to_numeric(inv_df_numeric_dos['days_of_stock'])
            low_stock_summary = inv_df_numeric_dos[(inv_df_numeric_dos["days_of_stock_num"] < 30) & (inv_df_numeric_dos["days_of_stock_num"] > 0)].sort_values("days_of_stock_num", ascending=True).head(3)[["name", "days_of_stock"]]
            if not low_stock_summary.empty: metrics_for_llm["low_stock_skus_summary"] = "\n".join([f"- {row['name']}: {row['days_of_stock']} ngày" for _, row in low_stock_summary.iterrows()])
            else: metrics_for_llm["low_stock_skus_summary"] = "Không có (< 30 ngày)."
    except Exception as e: print(f"Lỗi khi tạo metrics_for_llm: {e}")

    # 7. Generate LLM insights
    insights = "⚠️ Không thể tạo nhận xét."
    try: insights = gen_insights(metrics_for_llm)
    except Exception as e: insights = f"⚠️ LLM error: {e}"; st.error(f"Lỗi khi gọi LLM: {e}")

    # 8. Update session state
    st.session_state.update({
        "analyzed": True, "data": data, "metrics": metrics, "insights": insights,
        "inv_df": inv_df_processed, "slow_sku": slow_sku_for_state, "orders_df": orders_df,
        "dos_threshold": current_dos_threshold, "discount_default": current_discount_default
    })
    # === [SỬA] Return orders_df explicitly ===
    return metrics, insights, inv_df_processed, slow_sku_for_state, orders_df


# ----------------- MAIN ANALYSIS & DISPLAY LOGIC -----------------
# Trigger analysis logic
analysis_triggered = run_analyze or (run_cmd and not st.session_state.get("analyzed", False))
analysis_results = None

# Get current sheet ID for checks
current_sheet_id = st.session_state.get("sheet_id")

if not current_sheet_id:
    st.info("👈 Vui lòng nhập Google Sheet ID vào phần Cấu hình bên trái.")
    st.stop()

if analysis_triggered:
    spinner_message = "⏳ Đang phân tích dữ liệu..." if run_analyze else "⏳ Chưa có dữ liệu, đang phân tích trước khi chạy lệnh..."
    with st.spinner(spinner_message):
        channel_to_analyze = None
        if run_cmd:
            cmd_text = (user_cmd or "").lower().strip()
            channel_to_analyze = next((v for k, v in CHANNEL_KEYWORDS.items() if k in cmd_text), None)
        analysis_results = run_analysis_and_store(channel=channel_to_analyze)
        if analysis_results is None or analysis_results[0] is None: st.stop()
        else:
             # === [SỬA] Assign orders_df_processed when analysis is triggered ===
             metrics, insights, inv_df_processed, slow_sku, orders_df_processed = analysis_results
             # Store threshold used for this analysis run in state for display consistency
             display_dos_threshold = st.session_state.get("dos_threshold", 60)
             if run_cmd and channel_to_analyze: st.success(f"Đã lọc theo kênh **{channel_to_analyze}**. Dashboard đã cập nhật."); st.rerun()

# Load data from session state if analysis wasn't just triggered but has run before
elif st.session_state.get("analyzed", False):
    metrics = st.session_state.get("metrics")
    insights = st.session_state.get("insights")
    slow_sku = st.session_state.get("slow_sku")
    orders_df_processed = st.session_state.get("orders_df") # Load potentially filtered df
    inv_df_processed = st.session_state.get("inv_df")
    display_dos_threshold = st.session_state.get("dos_threshold", 60)
elif not analysis_triggered:
    st.info("👈 Nhập Google Sheet ID, cấu hình ngưỡng (nếu cần) rồi bấm **Phân tích dữ liệu** hoặc **Thực thi lệnh**.")
    st.stop()
else:
    st.error("Trạng thái không xác định. Vui lòng thử lại."); st.stop()


# --- Check if orders_df_processed exists before proceeding ---
if 'orders_df_processed' not in locals() or orders_df_processed is None:
     # This can happen if analysis failed silently or state wasn't fully loaded
     st.error("Không thể tải dữ liệu đơn hàng đã xử lý. Vui lòng thử phân tích lại.")
     st.stop()

# ----------------- DISPLAY RESULTS -----------------
st.header("📊 Dashboard Phân Tích")
if st.session_state.get("filter_channel"): st.info(f"🔍 Đang hiển thị dữ liệu lọc cho kênh: **{st.session_state['filter_channel']}**")

# Generate and display charts
if not orders_df_processed.empty: fig1, fig2, fig3, fig4 = generate_all_charts(orders_df_processed)
else: fig1, fig2, fig3, fig4 = None, None, None, None; st.warning("Không có dữ liệu đơn hàng để vẽ biểu đồ.")

st.subheader("Doanh thu tổng quan & Top sản phẩm"); col1, col2 = st.columns(2)
with col1:
    if fig1: st.pyplot(fig1, clear_figure=True)
    else: st.info("Không đủ dữ liệu vẽ BĐ doanh thu.")
with col2:
    if fig2: st.pyplot(fig2, clear_figure=True)
    else: st.info("Không đủ dữ liệu vẽ BĐ top sản phẩm.")

st.subheader("Phân tích theo kênh bán hàng")
if fig3: st.pyplot(fig3, clear_figure=True)
else: st.info("Không đủ dữ liệu vẽ BĐ doanh thu kênh.")
if fig4:
    st.pyplot(fig4, clear_figure=True)
    try:
        if not orders_df_processed.empty and all(c in orders_df_processed.columns for c in ["channel", "name", "revenue"]):
            grp = orders_df_processed.groupby(["channel", "name"], as_index=False)["revenue"].sum().sort_values(["channel", "revenue"], ascending=[True, False])
            top_by_channel = grp.dropna(subset=['revenue']).groupby("channel", sort=False).head(1).reset_index(drop=True)
            if not top_by_channel.empty: st.dataframe(top_by_channel, width='stretch', hide_index=True)
    except Exception as e: print(f"Error displaying top_by_channel df: {e}"); pass
else: st.info("Không đủ dữ liệu vẽ BĐ top SP kênh.")

# Display Promo Plan
st.subheader(f"🐢 Kế hoạch khuyến mãi SKU chậm bán (days_of_stock > {display_dos_threshold})")
current_promo_plan = st.session_state.get("slow_sku")
if current_promo_plan is not None and not current_promo_plan.empty: st.dataframe(current_promo_plan, width='stretch', hide_index=True)
else: st.info(f"Không có SKU chậm bán (> {display_dos_threshold} ngày).")

# Display LLM Insights
st.subheader("💬 Nhận xét & Gợi ý từ AI")
insights_text = str(st.session_state.get("insights", ""))
parts = clean_bullets(insights_text)
if parts:
    for i, part_content in enumerate(parts):
        st.markdown(part_content, unsafe_allow_html=True)
        if i < len(parts) - 1: st.markdown("---")
else:
    if insights_text and insights_text.startswith("⚠️"): st.error(insights_text)
    elif insights_text: st.write(insights_text)
    else: st.info("Không có nhận xét nào.")

st.success("✅ Hoàn tất phân tích!")

# ----------------- AGENT ACTIONS -----------------
st.markdown("---"); st.markdown("## 🛠️ Hành động của Agent")
colA, colB, colC = st.columns(3)

# Write Promo Plan Button
with colA:
    button_disabled_write = not st.session_state.get("sheet_id")
    if st.button("📄 Ghi Promo Plan", use_container_width=True, disabled=button_disabled_write, key="write_plan_button"): # Added key
        current_sheet_id_write = st.session_state.get("sheet_id")
        try:
            plan_to_write = st.session_state.get("slow_sku")
            if plan_to_write is None or plan_to_write.empty: st.warning("Không có kế hoạch để ghi.")
            else:
                with st.spinner("⏳ Đang ghi..."): msg = write_promo_plan_to_sheet(current_sheet_id_write, plan_to_write)
                st.success(msg)
        except Exception as e: st.error(f"Lỗi ghi: {e}")

# Report Download Button
report_total = metrics.get("total_revenue", 0) if metrics else 0
report_r7 = metrics.get("revenue_last_7d", 0) if metrics else 0
report_r28 = metrics.get("revenue_last_28d", 0) if metrics else 0
report_wow = metrics.get("wow_change_pct", 0) if metrics else 0
report_mom = metrics.get("mom_change_pct", 0) if metrics else 0
report_part_3 = ""
report_parts = clean_bullets(st.session_state.get("insights", ""))
if len(report_parts) >= 3: report_part_3 = re.sub(r"^[123]️⃣\s*", "", report_parts[2]).strip()
elif len(report_parts) > 0 and not report_parts[0].startswith("⚠️"): report_part_3 = f"- (Xem bảng Kế hoạch KM bên trên)"
else: report_part_3 = "- (Lỗi gợi ý)"
orders_for_report = st.session_state.get("orders_df")
date_range_report = "N/A"
if orders_for_report is not None and not orders_for_report.empty and 'date' in orders_for_report.columns:
     min_date = pd.to_datetime(orders_for_report['date']).min(); max_date = pd.to_datetime(orders_for_report['date']).max()
     if pd.notna(min_date) and pd.notna(max_date): date_range_report = f"{min_date.date()} - {max_date.date()}"
report_md = f"# Báo cáo tuần ({date_range_report})\n- Tổng DT: {report_total:,.0f}₫ | 7 ngày: {report_r7:,.0f}₫ | 28 ngày: {report_r28:,.0f}₫\n- WoW: {report_wow:.1f}% | MoM: {report_mom:.1f}%\n## Gợi ý\n{report_part_3}"
with colB: st.download_button("📥 Tải báo cáo (MD)", data=BytesIO(report_md.encode("utf-8")), file_name="weekly_report.md", mime="text/markdown", use_container_width=True, key="download_report_button") # Added key

# Promo Plan Download Button
with colC:
    plan_to_download = st.session_state.get("slow_sku")
    download_disabled = plan_to_download is None or plan_to_download.empty
    st.download_button("📥 Tải plan (CSV)", data=plan_to_download.to_csv(index=False).encode("utf-8") if not download_disabled else "", file_name="promo_plan.csv", mime="text/csv", use_container_width=True, disabled=download_disabled, key="download_plan_button") # Added key
    if download_disabled: st.caption("Chưa có plan.")


# ----------------- INTENT ROUTING (on run_cmd click) -----------------
if run_cmd:
    st.markdown("---"); st.markdown("## 🧭 Thực thi lệnh tự nhiên")
    text = (user_cmd or "").lower().strip()
    current_sheet_id_cmd = st.session_state.get("sheet_id")

    if not text: st.warning("Nhập lệnh.")
    elif not current_sheet_id_cmd: st.warning("Nhập Sheet ID.")
    elif not st.session_state.get("analyzed"): st.warning("Chạy 'Phân tích' trước.")
    else:
        # Channel analysis intent (already handled by triggering re-analysis earlier if detected)
        channel_in_cmd = next((v for k, v in CHANNEL_KEYWORDS.items() if k in text), None)

        if channel_in_cmd:
            # The analysis+rerun for channel filter already happened.
            # We just need to acknowledge it here.
            st.info(f"Đã xử lý lệnh phân tích kênh '{channel_in_cmd}'. Kết quả được hiển thị.")

        # Check other intents ONLY if it wasn't a channel command that triggered the re-analysis
        elif any(k in text for k in ["promo", "khuyến mãi", "tồn chậm", "plan"]):
            plan_to_write = st.session_state.get("slow_sku")
            if plan_to_write is None or plan_to_write.empty: st.warning("Không có kế hoạch để ghi.")
            else:
                try:
                    with st.spinner("⏳ Đang ghi..."): msg = write_promo_plan_to_sheet(current_sheet_id_cmd, plan_to_write)
                    st.success(f"Intent PROMO_PLAN: {msg}")
                except Exception as e: st.error(f"Intent PROMO_PLAN lỗi: {e}")
        elif any(k in text for k in ["báo cáo", "report"]):
            st.success("Intent REPORT: Đã có nút 'Tải báo cáo tuần' ở trên.")
        else:
             st.warning("Intent UNKNOWN: Không nhận dạng được lệnh.")
