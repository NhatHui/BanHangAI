import pandas as pd

def compute_metrics(orders: pd.DataFrame, inventory: pd.DataFrame) -> dict:
    """Tính toán các chỉ số doanh thu & tồn kho cơ bản."""
    if orders is None or orders.empty:
        return {
            "revenue_by_day": pd.DataFrame(),
            "top_sku": pd.DataFrame(),
            "avg_7d": 0.0,
            "avg_28d": 0.0,
            "inventory": inventory.copy() if inventory is not None else pd.DataFrame(),
            "channel_sales": pd.DataFrame(),
        }

    # Làm sạch số
    orders = orders.copy()
    orders["qty"] = pd.to_numeric(orders["qty"], errors="coerce").fillna(0)
    orders["unit_price"] = (
        orders["unit_price"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₫", "", regex=False)
    )
    orders["unit_price"] = pd.to_numeric(orders["unit_price"], errors="coerce").fillna(0)
    orders["revenue"] = orders["qty"] * orders["unit_price"]
    orders["date"] = pd.to_datetime(orders["date"], errors="coerce")

    # 1️⃣ Doanh thu theo ngày
    revenue_by_day = (
        orders.groupby("date", as_index=False)["revenue"].sum().sort_values("date")
    )

    # 2️⃣ Top SKU
    top_sku = (
        orders.groupby("sku", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
        .head(10)
    )

    # 3️⃣ Trung bình 7 và 28 ngày
    daily = revenue_by_day.set_index("date")["revenue"].sort_index()
    avg_7d = float(daily.tail(7).mean()) if len(daily) >= 7 else float(daily.mean())
    avg_28d = float(daily.tail(28).mean()) if len(daily) >= 28 else float(daily.mean())

    # 4️⃣ Bán theo kênh (nếu có cột channel)
    if "channel" in orders.columns:
        channel_sales = (
            orders.groupby("channel", as_index=False)["revenue"]
            .sum()
            .sort_values("revenue", ascending=False)
        )
    else:
        channel_sales = pd.DataFrame(columns=["channel", "revenue"])

    # 5️⃣ Tồn kho: days_of_stock
    if inventory is not None and not inventory.empty:
        inv = inventory.copy()
        inv["stock"] = (
            inv["stock"].astype(str).str.replace(",", "", regex=False)
        )
        inv["stock"] = pd.to_numeric(inv["stock"], errors="coerce").fillna(0)
        sku_sales = (
            orders.groupby("sku", as_index=False)["qty"].sum().rename(columns={"qty": "sold"})
        )
        inv = inv.merge(sku_sales, on="sku", how="left").fillna({"sold": 0})
        inv["days_of_stock"] = inv.apply(
            lambda x: x["stock"] / (x["sold"] / max(len(daily), 1))
            if x["sold"] > 0
            else 999,
            axis=1,
        )
    else:
        inv = pd.DataFrame()

    return {
        "revenue_by_day": revenue_by_day,
        "top_sku": top_sku,
        "avg_7d": avg_7d,
        "avg_28d": avg_28d,
        "inventory": inv,
        "channel_sales": channel_sales,
    }
