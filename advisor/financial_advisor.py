# advisor/financial_advisor.py
"""
FINANCIAL ADVISOR – TRỢ LÝ TÀI CHÍNH CÁ NHÂN CHO GEN Z VIỆT NAM (V2)
- Tích hợp ModelManager để học liên tục
- Vẫn cung cấp cùng API như V1 → tương thích ngược
- Cảnh báo rủi ro, dự báo dòng tiền, ngân sách Adaptiv™, mô phỏng kịch bản
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings("ignore")

# Import từ core AI và model manager mới
from ai.modelv3 import CATEGORIES
from ai.model_manager import ModelManager


class FinancialAdvisor:
    """
    Lớp trung tâm xử lý logic ứng dụng tài chính.
    Nhận dữ liệu người dùng → trả về quyết định hành động.
    """

    def __init__(self, user_profile: dict):
        """
        Khởi tạo với hồ sơ người dùng.
        user_profile = {
            "user_id": "user_001",
            "income": 8_000_000,
            "income_day": 5,
            "safety_threshold": 5_000_000,
            "monthly_savings": 1_000_000,
            "current_budget": {
                "Ăn uống": 5_000_000,
                "Di chuyển": 800_000,
                ...
            }
        }
        """
        self.user_profile = user_profile
        self.transaction_data = None
        # 🆕 Khởi tạo ModelManager theo user_id
        self.model_manager = ModelManager(user_id=user_profile["user_id"])

    def load_transaction_data(self, df: pd.DataFrame):
        """Nạp dữ liệu giao dịch (từ OCR, ngân hàng, hoặc mock)."""
        required_cols = ["ds"] + CATEGORIES + ["income", "balance"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"Thiếu cột bắt buộc. Yêu cầu: {required_cols}")
        self.transaction_data = df.sort_values("ds").reset_index(drop=True)

    def _forecast_total_balance(self, horizon_days: int = 30):
        """
        Dự báo dòng tiền tổng thể bằng cách:
        - Dùng ModelManager để dự báo từng danh mục
        - Áp rule lương vào ngày cố định
        """
        if self.transaction_data is None:
            raise ValueError("Chưa nạp dữ liệu giao dịch.")

        last_date = self.transaction_data["ds"].max()
        forecast_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=horizon_days,
            freq="D"
        )
        forecast_df = pd.DataFrame({"ds": forecast_dates})

        # Dự báo từng danh mục qua ModelManager
        total_spend_mean = np.zeros(horizon_days)
        total_spend_lower = np.zeros(horizon_days)
        total_spend_upper = np.zeros(horizon_days)

        for cat in CATEGORIES:
            fc = self.model_manager.predict_category(
                category=cat,
                transaction_df=self.transaction_data,
                horizon_days=horizon_days
            )
            total_spend_mean += fc["yhat"].values
            total_spend_lower += fc["yhat_lower"].values
            total_spend_upper += fc["yhat_upper"].values

        # Áp rule: lương vào ngày income_day
        income_series = np.zeros(horizon_days)
        for i, date in enumerate(forecast_dates):
            if date.day == self.user_profile["income_day"]:
                income_series[i] = self.user_profile["income"]

        # Dòng tiền ròng
        net_flow_mean = income_series - total_spend_mean
        net_flow_lower = income_series - total_spend_upper  # Worst case
        net_flow_upper = income_series - total_spend_lower  # Best case

        # Tích lũy số dư
        last_balance = self.transaction_data["balance"].iloc[-1]
        balance_mean = last_balance + np.cumsum(net_flow_mean)
        balance_lower = last_balance + np.cumsum(net_flow_lower)
        balance_upper = last_balance + np.cumsum(net_flow_upper)

        # Đảm bảo không âm
        balance_mean = np.maximum(balance_mean, 0)
        balance_lower = np.maximum(balance_lower, 0)
        balance_upper = np.maximum(balance_upper, 0)

        result = pd.DataFrame({
            "ds": forecast_dates,
            "predicted_balance": np.round(balance_mean).astype(int),
            "predicted_balance_lower": np.round(balance_lower).astype(int),
            "predicted_balance_upper": np.round(balance_upper).astype(int),
            "total_spend_forecast": np.round(total_spend_mean).astype(int),
            "income_forecast": income_series.astype(int)
        })

        # Tính độ tin cậy dựa trên độ rộng khoảng tin cậy
        avg_spread = np.mean(result["predicted_balance_upper"] - result["predicted_balance_lower"])
        reliability = max(80, min(95, 95 - avg_spread / 1_000_000))

        return result, reliability

    def check_cash_out_risk(self, horizon_days: int = 30):
        """✅ 1. Cảnh báo 'Ngày Hết Tiền Dự Kiến'"""
        if self.transaction_data is None:
            raise ValueError("Chưa nạp dữ liệu giao dịch. Gọi load_transaction_data() trước.")

        forecast_df, reliability = self._forecast_total_balance(horizon_days)
        cash_out_threshold = self.user_profile["safety_threshold"]

        # Tìm ngày đầu tiên số dư ≤ ngưỡng
        cash_out_rows = forecast_df[forecast_df["predicted_balance"] <= cash_out_threshold]
        cash_out_date = None
        if not cash_out_rows.empty:
            cash_out_date = cash_out_rows.iloc[0]["ds"].strftime("%A, %d %B %Y")

        if cash_out_date:
            days_until = (pd.to_datetime(cash_out_date) - datetime.today()).days
            severity = "critical" if days_until <= 3 else "warning" if days_until <= 7 else "info"

            actions = []
            if days_until <= 7:
                actions.append("Xem lộ trình chi tiêu an toàn")
            if days_until <= 3:
                actions.extend(["Tạm khóa chi tiêu không thiết yếu", "Đặt nhắc tiết kiệm khẩn cấp"])

            return {
                "risk_detected": True,
                "severity": severity,
                "cash_out_date": cash_out_date,
                "days_until_risk": max(0, days_until),
                "message": f"🚨 Tài khoản có thể chạm mức tối thiểu {cash_out_threshold:,} VNĐ vào {cash_out_date}.",
                "suggested_actions": actions,
                "reliability_score": round(reliability, 1)
            }
        else:
            return {
                "risk_detected": False,
                "message": "✅ Dòng tiền ổn định trong 30 ngày tới.",
                "reliability_score": round(reliability, 1)
            }

    def get_cash_flow_projection(self, horizon_days: int = 30):
        """✅ 2. Trực quan hóa Dòng tiền Tương lai"""
        if self.transaction_data is None:
            raise ValueError("Chưa nạp dữ liệu giao dịch.")

        forecast_df, reliability = self._forecast_total_balance(horizon_days)

        chart_data = []
        for _, row in forecast_df.iterrows():
            is_payday = row["ds"].day == self.user_profile["income_day"]
            chart_data.append({
                "date": row["ds"].strftime("%Y-%m-%d"),
                "balance": int(row["predicted_balance"]),
                "lower_bound": int(row["predicted_balance_lower"]),
                "upper_bound": int(row["predicted_balance_upper"]),
                "is_payday": is_payday,
                "income": int(row["income_forecast"])
            })

        return {
            "chart_type": "cash_flow_projection",
            "title": f"Dự báo Dòng tiền {horizon_days} ngày tới",
            "data": chart_data,
            "safety_line": self.user_profile["safety_threshold"],
            "reliability_score": round(reliability, 1)
        }

    def generate_adaptive_budget(self, horizon_days: int = 30):
        """✅ 3. Ngân sách Tối ưu – Adaptiv™"""
        if self.transaction_data is None:
            raise ValueError("Chưa nạp dữ liệu giao dịch.")

        # Dự báo chi tiêu từng danh mục (dùng ModelManager)
        category_forecasts = {}
        for cat in CATEGORIES:
            fc = self.model_manager.predict_category(
                category=cat,
                transaction_df=self.transaction_data,
                horizon_days=horizon_days
            )
            category_forecasts[cat] = round(fc["yhat"].mean())

        # Tính thu nhập kỳ vọng
        income_days = sum(
            1 for d in pd.date_range(start=datetime.today(), periods=horizon_days)
            if d.day == self.user_profile["income_day"]
        )
        total_income = income_days * self.user_profile["income"]
        max_spend = total_income - self.user_profile.get("monthly_savings", 0)

        # Điều chỉnh ngân sách nếu vượt
        current_total = sum(category_forecasts.values())
        if current_total > max_spend:
            scale = max_spend / current_total
            for cat in category_forecasts:
                # Danh mục thiết yếu giảm ít hơn
                factor = (0.95 + 0.05 * scale) if cat in ["Ăn uống", "Di chuyển"] else scale
                category_forecasts[cat] = round(category_forecasts[cat] * factor)

        # Tạo bảng đề xuất
        budget_table = []
        current_budget = self.user_profile.get("current_budget", {})
        for cat in CATEGORIES:
            current = current_budget.get(cat, 0)
            forecast = category_forecasts[cat]
            diff = forecast - current
            if diff > 0.1 * forecast:
                action = f"Tăng {diff:,} VNĐ"
            elif diff < -0.1 * forecast:
                action = f"Giảm {abs(diff):,} VNĐ"
            else:
                action = "Ổn định"
            budget_table.append({
                "category": cat,
                "current_budget": current,
                "forecast_spend": forecast,
                "recommended_budget": forecast,
                "action": action
            })

        return {
            "title": "Ngân sách Tối ưu (Adaptiv™)",
            "budget_table": budget_table,
            "total_income": total_income,
            "total_spend": sum(category_forecasts.values()),
            "savings_achieved": total_income - sum(category_forecasts.values())
        }

    def simulate_scenario(self, scenario: dict):
        """✅ 4. Mô phỏng Kịch bản Tài chính"""
        if self.transaction_data is None:
            raise ValueError("Chưa nạp dữ liệu giao dịch.")

        # Tạo bản sao dữ liệu có giao dịch kịch bản
        df_with_scenario = self.transaction_data.copy()
        scenario_date = pd.to_datetime(scenario["date"])

        if scenario_date > df_with_scenario["ds"].max():
            new_row = {col: 0 for col in df_with_scenario.columns}
            new_row["ds"] = scenario_date
            new_row["balance"] = df_with_scenario["balance"].iloc[-1] - scenario["amount"]
            if scenario["category"] in CATEGORIES:
                new_row[scenario["category"]] = -scenario["amount"]
            df_with_scenario = pd.concat([df_with_scenario, pd.DataFrame([new_row])], ignore_index=True)

        # Dự báo baseline và có kịch bản (dùng _forecast_total_balance để tái sử dụng logic)
        # 👉 Tạm thời: tạo advisor clone để tránh thay đổi self.transaction_data
        baseline_advisor = FinancialAdvisor(self.user_profile)
        baseline_advisor.load_transaction_data(self.transaction_data)
        scenario_advisor = FinancialAdvisor(self.user_profile)
        scenario_advisor.load_transaction_data(df_with_scenario)

        _, reliability_with = scenario_advisor._forecast_total_balance(30)
        forecast_with, _ = scenario_advisor._forecast_total_balance(30)
        forecast_baseline, _ = baseline_advisor._forecast_total_balance(30)

        threshold = self.user_profile["safety_threshold"]
        baseline_out = forecast_baseline[forecast_baseline["predicted_balance"] <= threshold]
        scenario_out = forecast_with[forecast_with["predicted_balance"] <= threshold]

        baseline_date = baseline_out.iloc[0]["ds"] if not baseline_out.empty else None
        scenario_date_out = scenario_out.iloc[0]["ds"] if not scenario_out.empty else None

        if baseline_date and scenario_date_out:
            delta = (scenario_date_out - baseline_date).days
            impact = f"Cạn tiền sớm hơn {abs(delta)} ngày" if delta < 0 else "Không ảnh hưởng"
        elif scenario_date_out:
            impact = "Gây ra rủi ro cạn tiền"
        else:
            impact = "Không ảnh hưởng đến rủi ro"

        return {
            "scenario": scenario,
            "impact_summary": impact,
            "new_cash_out_date": scenario_date_out.strftime("%A, %d %B %Y") if scenario_date_out else None,
            "reliability_score": round(reliability_with, 1)
        }