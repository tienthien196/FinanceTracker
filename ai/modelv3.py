# core_ai_model_v2.py
"""
HỆ THỐNG DỰ BÁO DÒNG TIỀN CÁ NHÂN – PHIÊN BẢN NÂNG CAO
- Dự báo từng danh mục chi tiêu riêng (Ăn uống, Di chuyển, Giải trí, Mua sắm)
- Tổng hợp → dòng tiền ròng
- Rule-based: Lương vào ngày cố định
- Hỗ trợ ngày lễ Việt Nam đầy đủ
- Tránh dự báo phi thực tế (số dư âm, khoảng tin cậy quá rộng)
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings("ignore")

# ================================
# 1. SINH DỮ LIỆU MẪU THEO DANH MỤC (CHO DEMO)
# ================================

CATEGORIES = ["Ăn uống", "Di chuyển", "Giải trí", "Mua sắm", "Học tập"]

def generate_mock_user_data(
    start_date="2024-12-02",
    days=180,
    monthly_income=8_000_000,
    income_day=5,
    initial_balance=3_000_000
):
    """Sinh dữ liệu theo danh mục, phù hợp Gen Z VN."""
    dates = pd.date_range(start=start_date, periods=days, freq="D")
    records = []

    balance = initial_balance
    for date in dates:
        daily_tx = {"ds": date, "balance": 0}
        
        # Thu nhập (chỉ ghi nhận, không dự báo)
        income = monthly_income if date.day == income_day else 0
        
        # Chi tiêu theo danh mục
        total_spend = 0
        for cat in CATEGORIES:
            if cat == "Ăn uống":
                base = np.random.normal(150_000, 30_000)
                if date.weekday() >= 5: base *= 1.8
            elif cat == "Di chuyển":
                base = np.random.normal(40_000, 10_000) if date.weekday() < 5 else np.random.normal(60_000, 15_000)
            elif cat == "Giải trí":
                base = np.random.normal(30_000, 20_000)
                if date.weekday() >= 5: base *= 2.5
            elif cat == "Mua sắm":
                base = np.random.normal(20_000, 15_000)
                if date.month in [4, 10, 12]: base *= 2.0
            elif cat == "Học tập":
                base = np.random.normal(10_000, 5_000)
                if date.month in [1, 5, 9]: base *= 2.0
            else:
                base = 0

            spend = max(0, base)
            daily_tx[cat] = -round(spend)
            total_spend += spend

        # Cập nhật số dư
        balance = balance + income - total_spend
        balance = max(0, balance)
        daily_tx["balance"] = round(balance)
        daily_tx["income"] = income
        records.append(daily_tx)

    return pd.DataFrame(records)

# ================================
# 2. DỰ BÁO TỪNG DANH MỤC
# ================================

def forecast_category_spend(df, category, horizon_days=30):
    """Dự báo chi tiêu cho 1 danh mục bằng Prophet."""
    df_cat = df[["ds", category]].rename(columns={category: "y"})
    df_cat["y"] = -df_cat["y"]  # Chuyển thành giá trị dương để Prophet dễ học

    m = Prophet(
        growth="flat",
        weekly_seasonality=True,
        yearly_seasonality=len(df) >= 300,
        seasonality_mode="additive",
        interval_width=0.85  # Hẹp hơn để tăng độ tin cậy hành động
    )
    m.add_country_holidays(country_name='VN')
    m.fit(df_cat)

    future = m.make_future_dataframe(periods=horizon_days)
    forecast = m.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon_days)

# ================================
# 3. HÀM DỰ BÁO DÒNG TIỀN TỔNG THỂ
# ================================

def forecast_financial_flow(
    df: pd.DataFrame,
    horizon_days: int = 30,
    monthly_income: int = 8_000_000,
    income_day: int = 5,
    cash_out_threshold: int = 5_000_000
):
    """
    Dự báo dòng tiền tổng thể bằng cách:
    1. Dự báo chi tiêu từng danh mục
    2. Tổng hợp → tổng chi tiêu dự báo
    3. Áp rule lương vào ngày cố định
    """
    last_date = df["ds"].max()
    forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=horizon_days, freq="D")
    forecast_df = pd.DataFrame({"ds": forecast_dates})

    # Dự báo từng danh mục
    total_spend_mean = np.zeros(horizon_days)
    total_spend_lower = np.zeros(horizon_days)
    total_spend_upper = np.zeros(horizon_days)

    for cat in CATEGORIES:
        fc = forecast_category_spend(df, cat, horizon_days)
        total_spend_mean += fc["yhat"].values
        total_spend_lower += fc["yhat_lower"].values
        total_spend_upper += fc["yhat_upper"].values

    # Áp rule: lương vào ngày income_day
    income_series = np.zeros(horizon_days)
    for i, date in enumerate(forecast_dates):
        if date.day == income_day:
            income_series[i] = monthly_income

    # Dòng tiền ròng
    net_flow_mean = income_series - total_spend_mean
    net_flow_lower = income_series - total_spend_upper  # Worst case: chi nhiều, thu ít
    net_flow_upper = income_series - total_spend_lower  # Best case

    # Tích lũy để ra số dư
    last_balance = df["balance"].iloc[-1]
    balance_mean = last_balance + np.cumsum(net_flow_mean)
    balance_lower = last_balance + np.cumsum(net_flow_lower)
    balance_upper = last_balance + np.cumsum(net_flow_upper)

    # Đảm bảo không âm
    balance_mean = np.maximum(balance_mean, 0)
    balance_lower = np.maximum(balance_lower, 0)
    balance_upper = np.maximum(balance_upper, 0)

    # Tổng hợp kết quả
    result = pd.DataFrame({
        "ds": forecast_dates,
        "predicted_balance": np.round(balance_mean).astype(int),
        "predicted_balance_lower": np.round(balance_lower).astype(int),
        "predicted_balance_upper": np.round(balance_upper).astype(int),
        "total_spend_forecast": np.round(total_spend_mean).astype(int),
        "income_forecast": income_series.astype(int)
    })

    # Tìm ngày cạn tiền
    cash_out = result[result["predicted_balance"] <= cash_out_threshold]
    cash_out_date = None
    if not cash_out.empty:
        cash_out_date = cash_out.iloc[0]["ds"].strftime("%A, %d %B %Y")

    # Độ tin cậy: ước lượng dựa trên độ biến động
    avg_spread = np.mean(result["predicted_balance_upper"] - result["predicted_balance_lower"])
    reliability = max(80, min(95, 95 - avg_spread / 1_000_000))  # Giảm nếu khoảng rộng

    summary = (
        f"🚨 CẢNH BÁO: Cạn tiền vào {cash_out_date}" if cash_out_date
        else f"✅ AN TOÀN trong {horizon_days} ngày tới"
    )

    return {
        "forecast": result,
        "cash_out_date": cash_out_date,
        "reliability_score": round(reliability, 1),
        "summary": summary
    }


# ================================
# 4. DEMO – CHẠY VỚI DỮ LIỆU KẾT THÚC Ở HÔM NAY
# ================================

if __name__ == "__main__":
    print("🧠 HỆ THỐNG DỰ BÁO DÒNG TIỀN – PHIÊN BẢN NÂNG CAO")
    print("=" * 60)

    # Cấu hình người dùng mẫu (Gen Z VN)
    MONTHLY_INCOME = 8_000_000   # Thu nhập trung bình
    INCOME_DAY = 5               # Ngày nhận lương hàng tháng
    CASH_OUT_THRESHOLD = 5_000_000  # Ngưỡng cảnh báo cạn tiền
    HORIZON_DAYS = 30            # Dự báo 30 ngày tới
    HISTORICAL_DAYS = 180        # Dùng 180 ngày dữ liệu lịch sử

    # Tự động tạo khoảng thời gian: kết thúc ở HÔM NAY
    TODAY = datetime.today().date()
    START_DATE = (datetime.today() - timedelta(days=HISTORICAL_DAYS)).strftime("%Y-%m-%d")
    END_DATE = TODAY.strftime("%Y-%m-%d")

    print(f"🔄 Sinh dữ liệu lịch sử từ {START_DATE} đến {END_DATE}...")
    
    # Sinh dữ liệu với số dư ban đầu đủ cao để tránh cảnh báo "ảo"
    df = generate_mock_user_data(
        start_date=START_DATE,
        days=HISTORICAL_DAYS,
        monthly_income=MONTHLY_INCOME,
        income_day=INCOME_DAY,
        initial_balance=5_000_000  # 👈 ĐẢM BẢO SỐ DƯ KHỞI ĐẦU ỔN ĐỊNH
    )

    # Dự báo dòng tiền trong 30 ngày tới
    print("🔮 Đang dự báo chi tiêu theo từng danh mục...")
    result = forecast_financial_flow(
        df=df,
        horizon_days=HORIZON_DAYS,
        monthly_income=MONTHLY_INCOME,
        income_day=INCOME_DAY,
        cash_out_threshold=CASH_OUT_THRESHOLD
    )

    # Hiển thị kết quả
    print("\n📈 DỰ BÁO 30 NGÀY TỚI:")
    print(result["forecast"][[
        "ds", "predicted_balance", "predicted_balance_lower", "predicted_balance_upper"
    ]].to_string(index=False))

    print(f"\n🛡️ Độ tin cậy mô hình: {result['reliability_score']}%")
    print(result["summary"])

    # Lưu dữ liệu thô để debug hoặc dùng sau
    os.makedirs("data", exist_ok=True)
    output_path = "data/user_financial_data.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 Dữ liệu lịch sử đã lưu vào: {output_path}")