# utils/charts.py
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# === [THAY ĐỔI 1] Tạo hàm định dạng "triệu" (tr) ở đây ===
def millions_formatter(x, pos):
    """Hàm định dạng số, ví dụ 10000000 -> '10tr'"""
    return f'{x/1e6:.0f}tr'

def generate_all_charts(orders_df: pd.DataFrame):
    """
    Tạo tất cả các biểu đồ cần thiết từ DataFrame đơn hàng.
    Trả về một tuple chứa các figure: (fig1, fig2, fig3, fig4)
    Nếu một biểu đồ không thể tạo, nó sẽ trả về None.
    """
    if orders_df is None or orders_df.empty:
        return None, None, None, None

    # Tạo bản sao để tránh thay đổi DataFrame gốc
    df = orders_df.copy()
    
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0)
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0)
    df = df.dropna(subset=["date"])
    if "revenue" not in df.columns:
        df["revenue"] = df["qty"] * df["unit_price"]

    # Khởi tạo Formatter
    formatter = FuncFormatter(millions_formatter)

    # --- Biểu đồ 1: Doanh thu theo ngày (Line) ---
    fig1, ax1 = plt.subplots(figsize=(6, 3.5), dpi=150)
    try:
        daily = df.groupby("date", as_index=False)["revenue"].sum().sort_values("date")
        ax1.plot(daily["date"], daily["revenue"], marker="o")
        ax1.set_title("Doanh thu theo ngày")
        ax1.set_xlabel("Ngày"); ax1.set_ylabel("Doanh thu (₫)")
        
        # === [THAY ĐỔI 2] Áp dụng formatter cho trục Y ===
        ax1.yaxis.set_major_formatter(formatter)
        
        for t in ax1.get_xticklabels():
            t.set_rotation(45); t.set_ha("right")
        fig1.tight_layout()
    except Exception as e:
        print(f"Lỗi Biểu đồ 1: {e}") 
        fig1 = None 

    # --- Biểu đồ 2: Top 10 Sản phẩm theo doanh thu (BarH) ---
    fig2, ax2 = plt.subplots(figsize=(6, 3.5), dpi=150)
    try:
        top_products = df.groupby("name", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False).head(10)
        ax2.barh(top_products["name"], top_products["revenue"])
        ax2.invert_yaxis()
        ax2.set_title("Top 10 Sản phẩm theo doanh thu")
        ax2.set_xlabel("Doanh thu (₫)"); ax2.set_ylabel("Sản phẩm")
        
        # === [THAY ĐỔI 3] Áp dụng formatter cho trục X ===
        ax2.xaxis.set_major_formatter(formatter)
        
        fig2.tight_layout()
    except Exception as e:
        print(f"Lỗi Biểu đồ 2: {e}")
        fig2 = None

    # --- Biểu đồ 3: Doanh thu theo kênh (Bar) ---
    fig3, ax3 = plt.subplots(figsize=(6, 3.5), dpi=150)
    try:
        channel_rev = df.groupby("channel", as_index=False)["revenue"].sum().sort_values("revenue", ascending=False)
        ax3.bar(channel_rev["channel"], channel_rev["revenue"], color="skyblue")
        ax3.set_title("Doanh thu theo kênh")
        ax3.set_xlabel("Kênh"); ax3.set_ylabel("Doanh thu (₫)")
        
        # === [THAY ĐỔI 4] Áp dụng formatter cho trục Y ===
        ax3.yaxis.set_major_formatter(formatter)
        
        for t in ax3.get_xticklabels():
            t.set_rotation(30); t.set_ha("right")
        fig3.tight_layout()
    except Exception as e:
        print(f"Lỗi Biểu đồ 3: {e}")
        fig3 = None

    # --- Biểu đồ 4: Top sản phẩm theo kênh (Bar) ---
    fig4, ax4 = plt.subplots(figsize=(6, 4), dpi=150)
    try:
        grp = df.groupby(["channel", "name"], as_index=False)["revenue"].sum().sort_values(["channel", "revenue"], ascending=[True, False])
        top_by_channel = grp.groupby("channel", sort=False).head(1).reset_index(drop=True)
        top_by_channel = top_by_channel.sort_values("revenue", ascending=False).reset_index(drop=True)
        new_labels = [f"{row['name']}\n({row['channel']})" for index, row in top_by_channel.iterrows()]
        
        ax4.bar(new_labels, top_by_channel["revenue"], color="lightgreen")
        for i, val in enumerate(top_by_channel["revenue"]):
            ax4.text(i, val, f"{val/1e6:.1f}M", ha="center", va="bottom", fontsize=8)
            
        ax4.set_title("Top sản phẩm theo kênh (doanh thu)")
        ax4.set_xlabel("Sản phẩm (Kênh)")
        ax4.set_ylabel("Doanh thu (₫)")
        
        # === [THAY ĐỔI 5] Áp dụng formatter cho trục Y (Giống 3 biểu đồ trên) ===
        ax4.yaxis.set_major_formatter(formatter)
        
        plt.xticks(rotation=45, ha="right", fontsize=8)
        fig4.tight_layout()
    except Exception as e:
        print(f"Lỗi Biểu đồ 4: {e}") 
        fig4 = None

    return fig1, fig2, fig3, fig4