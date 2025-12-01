# advanced_goal_simulator.py
"""
AdvancedGoalSimulator – MÔ PHỎNG MỤC TIÊU TÀI CHÍNH CÁ NHÂN HÓA
- Dùng Monte Carlo (1000 lần chạy)
- Hỗ trợ người dùng mới (cold start) qua Smart Defaults
- Tự động nâng cấp lên dữ liệu thật khi có giao dịch
- Tích hợp với hệ sinh thái AI tài chính
"""

import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

class AdvancedGoalSimulator:
    """Mô phỏng xác suất đạt mục tiêu tài chính với độ tin cậy cao."""
    
    def __init__(self, n_simulations: int = 1000):
        self.n_simulations = n_simulations

    def _calculate_category_split_from_data(self, transactions_df: pd.DataFrame) -> Dict[str, float]:
        """Tính tỷ lệ chi tiêu theo danh mục từ dữ liệu thật."""
        if transactions_df.empty:
            return self._get_default_category_split({})
        
        expense_df = transactions_df[transactions_df["type"].str.lower() == "expense"]
        if expense_df.empty:
            return self._get_default_category_split({})
            
        total_expense = -expense_df["amount"].sum()
        if total_expense <= 0:
            return self._get_default_category_split({})
        
        # Danh mục chuẩn
        categories = ["Ăn uống", "Nhà ở/Tiện ích", "Giao thông", "Giải trí/Mua sắm", "Khác/Dự phòng"]
        category_split = {}
        
        for cat in categories:
            cat_expense = -expense_df[expense_df["category"] == cat]["amount"].sum()
            category_split[cat] = max(0.0, min(1.0, cat_expense / total_expense))
        
        # Chuẩn hóa tổng = 1.0
        total = sum(category_split.values())
        if total > 0:
            for cat in category_split:
                category_split[cat] /= total
        else:
            category_split = self._get_default_category_split({})
            
        return category_split

    def _get_default_category_split(self, user_profile: Dict[str, Any]) -> Dict[str, float]:
        """Trả về cấu trúc chi tiêu mặc định thông minh."""
        living = user_profile.get("living_situation", "Thuê trọ").lower()
        
        if "bố mẹ" in living or "gia đình" in living:
            # Ở với gia đình → không trả tiền nhà
            return {
                "Ăn uống": 0.40,
                "Nhà ở/Tiện ích": 0.05,
                "Giao thông": 0.15,
                "Giải trí/Mua sắm": 0.30,
                "Khác/Dự phòng": 0.10,
            }
        else:
            # Thuê trọ → có chi nhà ở
            return {
                "Ăn uống": 0.30,
                "Nhà ở/Tiện ích": 0.30,
                "Giao thông": 0.10,
                "Giải trí/Mua sắm": 0.20,
                "Khác/Dự phòng": 0.10,
            }

    def _infer_behavior_from_data(self, transactions_df: pd.DataFrame) -> Dict[str, str]:
        """Suy luận hành vi từ dữ liệu giao dịch thật."""
        if len(transactions_df) < 3:
            return self._get_smart_defaults({})
        
        # Tính tổng thu/chi
        income_df = transactions_df[transactions_df["type"].str.lower() == "income"]
        expense_df = transactions_df[transactions_df["type"].str.lower() == "expense"]
        
        total_income = income_df["amount"].sum() if not income_df.empty else 0
        total_expense = -expense_df["amount"].sum() if not expense_df.empty else 0
        
        # spending_aggressiveness
        spending_ratio = total_expense / (total_income + 1e-5)
        if spending_ratio < 0.6:
            spending = "Thấp"
        elif spending_ratio < 0.85:
            spending = "Trung bình"
        else:
            spending = "Cao"
        
        # saving_discipline (từ category "Tiết kiệm")
        saving_df = expense_df[expense_df["category"] == "Tiết kiệm"]
        saving_amount = -saving_df["amount"].sum() if not saving_df.empty else 0
        saving_ratio = saving_amount / (total_income + 1e-5)
        
        if saving_ratio > 0.2:
            saving = "Cao"
        elif saving_ratio > 0.05:
            saving = "Trung bình"
        else:
            saving = "Thấp"
        
        # entertainment_ratio
        entertainment_df = expense_df[expense_df["category"] == "Giải trí/Mua sắm"]
        entertainment_amount = -entertainment_df["amount"].sum() if not entertainment_df.empty else 0
        entertainment_ratio = entertainment_amount / (total_expense + 1e-5)
        
        if entertainment_ratio > 0.3:
            entertainment = "Nhiều"
        elif entertainment_ratio > 0.15:
            entertainment = "Vừa phải"
        else:
            entertainment = "Ít"
        
        return {
            "spending_aggressiveness": spending,
            "saving_discipline": saving,
            "entertainment_ratio": entertainment
        }

    def _get_smart_defaults(self, user_profile: Dict[str, Any]) -> Dict[str, str]:
        """Suy luận hành vi thông minh từ profile người dùng (cold start)."""
        age = user_profile.get("age", 22)
        job = str(user_profile.get("job", "Sinh viên")).lower()
        income = user_profile.get("monthly_income", 5_000_000)
        living = str(user_profile.get("living_situation", "Thuê trọ")).lower()
        family_support = user_profile.get("family_support", 0)
        first_goal = str(user_profile.get("first_goal", "")).lower()
        balance = user_profile.get("current_balance", 0)
        
        total_income = income + family_support
        
        # spending_aggressiveness
        if balance > 20_000_000 or total_income > 15_000_000:
            spending = "Thấp"
        elif total_income < 6_000_000 or ("sinh viên" in job and "bố mẹ" not in living):
            spending = "Cao"
        else:
            spending = "Trung bình"
        
        # saving_discipline
        high_saving_goals = ["mua nhà", "du học", "đầu tư", "tích lũy"]
        if any(goal in first_goal for goal in high_saving_goals) or balance > 30_000_000:
            saving = "Cao"
        elif age < 20 or "sinh viên" in job:
            saving = "Thấp"
        else:
            saving = "Trung bình"
        
        # entertainment_ratio
        entertainment_goals = ["giải trí", "du lịch", "iphone", "sneaker", "game"]
        if age <= 23 and total_income < 10_000_000:
            entertainment = "Nhiều"
        elif any(goal in first_goal for goal in entertainment_goals):
            entertainment = "Nhiều"
        else:
            entertainment = "Vừa phải"
        
        return {
            "spending_aggressiveness": spending,
            "saving_discipline": saving,
            "entertainment_ratio": entertainment
        }

    def _simulate_single_run(
        self,
        user_input: Dict[str, Any],
        behavior_params: Dict[str, tuple],
        category_split: Dict[str, float],
        scenario_modifier: Dict[str, float],
        months_to_deadline: float
    ) -> float:
        """Thực hiện một lần mô phỏng Monte Carlo."""
        monthly_income = user_input["monthly_income"]
        annual_return_rate = user_input.get("annual_return_rate", 0.0)
        monthly_return_rate = annual_return_rate / 12.0
        current_saved = user_input["current_saved"]
        num_months = int(np.ceil(months_to_deadline))
        
        # Trích mẫu hành vi
        spending_ratio = random.uniform(*behavior_params["spending_aggressiveness"]) * scenario_modifier.get("spending_mod", 1.0)
        saving_ratio = random.uniform(*behavior_params["saving_discipline"]) * scenario_modifier.get("saving_mod", 1.0)
        entertainment_ratio = random.uniform(*behavior_params["entertainment_ratio"]) * scenario_modifier.get("entertainment_mod", 1.0)
        
        # Mô phỏng biến động thị trường
        market_scenarios = [
            {"prob": 0.3, "return": (-0.01, 0.005)},   # Bear
            {"prob": 0.5, "return": (0.002, 0.008)},   # Neutral
            {"prob": 0.2, "return": (0.01, 0.02)}      # Bull
        ]
        market = random.choices(market_scenarios, weights=[s["prob"] for s in market_scenarios])[0]
        monthly_return_rate = random.uniform(*market["return"])
        
        for _ in range(num_months):
            # Biến động thu nhập (dựa trên độ lệch chuẩn thực tế ~15%)
            actual_income = monthly_income * random.uniform(0.8, 1.2)
            
            # Tiết kiệm tự động
            mandatory_saving = actual_income * saving_ratio
            
            # Tính chi tiêu
            spending_pool = actual_income - mandatory_saving
            total_expense = min(spending_ratio * monthly_income, spending_pool)
            
            # Phân bổ chi tiêu theo category_split
            fixed_ratio = 1.0 - category_split.get("Giải trí/Mua sắm", 0.2)
            fixed_expense = total_expense * fixed_ratio
            entertainment_expense = total_expense * category_split.get("Giải trí/Mua sắm", 0.2) * entertainment_ratio
            
            final_expense = fixed_expense + entertainment_expense
            monthly_net = actual_income - final_expense - mandatory_saving
            
            # Cập nhật số dư
            interest = current_saved * monthly_return_rate
            current_saved = max(0, current_saved + interest + monthly_net)
            
        return current_saved

    def _run_monte_carlo(
        self,
        user_input: Dict[str, Any],
        behavior_params: Dict[str, tuple],
        category_split: Dict[str, float],
        scenario_modifier: Dict[str, float],
        months_to_deadline: float
    ) -> List[float]:
        """Chạy mô phỏng Monte Carlo."""
        return [
            self._simulate_single_run(user_input, behavior_params, category_split, scenario_modifier, months_to_deadline)
            for _ in range(self.n_simulations)
        ]

    def run_simulation(
        self,
        user_input: Dict[str, Any],
        transactions_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Chạy mô phỏng mục tiêu tài chính.
        
        Args:
            user_input: Thông tin người dùng và mục tiêu
            transactions_df: Dữ liệu giao dịch (nếu có)
        """
        # Chuẩn hóa input
        user_input = user_input.copy()
        user_input["monthly_income"] = float(user_input.get("monthly_income", 5_000_000))
        user_input["target_amount"] = float(user_input.get("target_amount", 10_000_000))
        user_input["current_saved"] = float(user_input.get("current_saved", 0))
        user_input["annual_return_rate"] = float(user_input.get("annual_return_rate", 0.06))
        
        # Tính thời gian còn lại
        today = datetime.today()
        deadline_str = user_input.get("deadline")
        if not deadline_str:
            deadline = today + timedelta(days=180)
        else:
            try:
                deadline = datetime.strptime(deadline_str, "%Y-%m-%d")
            except:
                deadline = today + timedelta(days=365)
        
        if deadline <= today:
            deadline = today + timedelta(days=365)
        months_to_deadline = max(1, (deadline - today).days / 30.437)
        
        # XÁC ĐỊNH NGUỒN DỮ LIỆU HÀNH VI
        if transactions_df is not None and len(transactions_df) >= 5:
            # DÙNG DỮ LIỆU THẬT
            behavior_groups = self._infer_behavior_from_data(transactions_df)
            category_split = self._calculate_category_split_from_data(transactions_df)
            data_source = "real_data"
        else:
            # DÙNG SMART DEFAULTS
            behavior_groups = self._get_smart_defaults(user_input)
            category_split = self._get_default_category_split(user_input)
            data_source = "smart_defaults"
        
        # Ánh xạ nhóm → phạm vi số
        BEHAVIOR_GROUPS = {
            "spending_aggressiveness": {"Thấp": (0.45, 0.65), "Trung bình": (0.60, 0.85), "Cao": (0.80, 1.10)},
            "saving_discipline": {"Thấp": (0.00, 0.10), "Trung bình": (0.10, 0.25), "Cao": (0.25, 0.40)},
            "entertainment_ratio": {"Ít": (0.05, 0.15), "Vừa phải": (0.15, 0.25), "Nhiều": (0.25, 0.40)}
        }
        
        behavior_params = {
            key: BEHAVIOR_GROUPS[key][behavior_groups[key]]
            for key in behavior_groups
        }
        
        # Cấu hình kịch bản
        scenarios = {
            "base": {"name": "Kịch bản Cơ bản", "modifier": {}},
            "ai_intervention": {"name": "Tăng tiết kiệm", "modifier": {"saving_mod": 1.5}},
            "strict_saving": {"name": "Giảm chi tiêu", "modifier": {"spending_mod": 0.8, "entertainment_mod": 0.5}}
        }
        
        results = []
        for key, config in scenarios.items():
            sim_results = self._run_monte_carlo(
                user_input, behavior_params, category_split, config["modifier"], months_to_deadline
            )
            arr = np.array(sim_results)
            success_prob = (arr >= user_input["target_amount"]).mean() * 100
            
            results.append({
                "scenario_type": key,
                "name": config["name"],
                "success_probability": round(success_prob, 1),
                "final_saved_p50": round(np.percentile(arr, 50), 0),
                "final_saved_p10": round(np.percentile(arr, 10), 0),
                "final_saved_p90": round(np.percentile(arr, 90), 0),
                "average_saved": round(arr.mean(), 0),
                "months_to_deadline": months_to_deadline,
                "data_source": data_source
            })
        
        best = max(results, key=lambda x: x["success_probability"])
        return {
            "user_input": user_input,
            "scenarios": results,
            "best_scenario": best,
            "recommendation": self._generate_recommendation(best),
            "data_source": data_source
        }

    def _generate_recommendation(self, scenario: Dict[str, Any]) -> str:
        """Tạo lời khuyên dựa trên kết quả."""
        prob = scenario["success_probability"]
        name = scenario["name"]
        source = " (dựa trên dữ liệu của bạn)" if scenario["data_source"] == "real_data" else " (dựa trên thông tin ban đầu)"
        
        if prob >= 75:
            return f"🎯 **KHUYẾN NGHỊ**: Áp dụng **'{name}'**{source}.\nXác suất thành công: **{prob}%**"
        elif prob >= 40:
            return f"💡 **GỢI Ý**: Kịch bản **'{name}'**{source} có xác suất **{prob}%**.\nCân nhắc điều chỉnh mục tiêu hoặc tăng thu nhập."
        else:
            return f"⚠️ **CẢNH BÁO**: Xác suất thành công chỉ **{prob}%**{source}.\nHãy giảm mục tiêu hoặc thay đổi kế hoạch tiết kiệm."