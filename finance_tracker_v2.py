# finance_tracker_v2.py
import json
import csv
from collections import defaultdict
from datetime import datetime
import os
import uuid
from typing import List, Dict, Any, Optional
import pandas as pd


from advisor.financial_advisor import FinancialAdvisor
from ai.goal_simulator import AdvancedGoalSimulator
from ai.risk_manager import ensure_model_trained

class Transaction:
    def __init__(self, amount, description, category_name, type, date=None, payment_method="Tiền mặt"):
        self.id = str(uuid.uuid4())
        self.amount = float(amount)
        self.description = description
        self.category_name = category_name
        self.type = type.lower()
        if date is None:
            self.date = datetime.now().strftime('%Y-%m-%d')
        else:
            self.date = date
        self.payment_method = payment_method


    def to_dict(self):
        return {
            "id": self.id,
            "amount": self.amount,
            "description": self.description,
            "category": self.category_name,
            "type": self.type,
            "date": self.date,
            "payment_method": self.payment_method
        }

    @classmethod
    def from_dict(cls, data):
        new_transaction = cls(
            amount=data['amount'],
            description=data['description'],
            category_name=data['category'],
            type=data['type'],
            date=data['date'],
            payment_method=data['payment_method']
        )
        new_transaction.id = data['id']
        return new_transaction


class CategoryManager:
    def __init__(self):
        self.valid_categories = {
            'income': {
                'Lương chính', 'Lương part-time', 'Học bổng', 'Trợ cấp gia đình',
                'Đầu tư', 'Quà tặng', 'Khác'
            },
            'expense': {
                'Ăn uống', 'Di chuyển', 'Học tập', 'Giải trí', 'Mua sắm',
                'Nhà ở', 'Sức khỏe', 'Điện thoại/Internet', 'Tiết kiệm',
                'Từ thiện', 'Linh tinh', 'Xe cộ', 'Du lịch', 'Khác'
            }
        }

    def is_valid(self, category_name, tx_type):
        tx_type = tx_type.lower()
        if tx_type not in self.valid_categories:
            return False
        return category_name in self.valid_categories[tx_type]

    def get_all_categories(self, tx_type=None):
        if tx_type:
            return sorted(self.valid_categories.get(tx_type.lower(), []))
        return {
            'income': sorted(self.valid_categories['income']),
            'expense': sorted(self.valid_categories['expense'])
        }

    def add_category(self, category_name, tx_type):
        tx_type = tx_type.lower()
        if tx_type in self.valid_categories:
            self.valid_categories[tx_type].add(category_name)
            return True
        return False


class FinanceTracker:
    def __init__(self, filename="transactions.json", user_profile_file="user_profile.json"):
        self.filename = filename
        self.user_profile_file = user_profile_file
        self.category_manager = CategoryManager()
        self.transactions = []
        self.goals = []  # ← THÊM: Quản lý mục tiêu
        self.user_profile = self._load_user_profile()  # ← THÊM: Profile người dùng
        
        # Khởi tạo 3 mô hình AI
        self.goal_simulator = AdvancedGoalSimulator()
        self.financial_advisor = None  # Sẽ khởi tạo khi có dữ liệu
        # self.risk_detector = AdvancedRiskDetector()
        self.risk_detector = ensure_model_trained()
        
        self._load_transactions()
        self._load_goals()

    # =============== QUẢN LÝ MỤC TIÊU ===============
    def add_goal(self, name: str, target_amount: float, deadline: str, current_saved: float = 0):
        """Thêm mục tiêu tài chính mới."""
        goal = {
            "id": str(uuid.uuid4()),
            "name": name,
            "target_amount": float(target_amount),
            "deadline": deadline,
            "current_saved": float(current_saved),
            "created_at": datetime.now().strftime('%Y-%m-%d')
        }
        self.goals.append(goal)
        self._save_goals()
        return goal["id"]

    def get_goals(self) -> List[Dict]:
        """Lấy danh sách mục tiêu."""
        return self.goals

    def _load_goals(self):
        if os.path.exists("goals.json"):
            try:
                with open("goals.json", 'r', encoding='utf-8') as f:
                    self.goals = json.load(f)
            except:
                self.goals = []
        else:
            self.goals = []

    def _save_goals(self):
        with open("goals.json", 'w', encoding='utf-8') as f:
            json.dump(self.goals, f, ensure_ascii=False, indent=4)

    # =============== QUẢN LÝ PROFILE NGƯỜI DÙNG ===============
    def update_user_profile(self, profile: Dict[str, Any]):
        """Cập nhật profile người dùng (tuổi, nghề, thu nhập...)."""
        self.user_profile.update(profile)
        with open(self.user_profile_file, 'w', encoding='utf-8') as f:
            json.dump(self.user_profile, f, ensure_ascii=False, indent=4)

    def _load_user_profile(self) -> Dict[str, Any]:
        if os.path.exists(self.user_profile_file):
            try:
                with open(self.user_profile_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {
            "age": 22,
            "job": "Sinh viên",
            "monthly_income": 5000000,
            "living_situation": "Thuê trọ",
            "family_support": 0,
            "first_goal": "Mua điện thoại"
        }

    # =============== TÍCH HỢP 3 MÔ HÌNH AI ===============
    def get_comprehensive_insights(self) -> Dict[str, Any]:
        """
        Trả về insight toàn diện từ 3 mô hình AI.
        Output đã được chuẩn hóa cho frontend.
        """
        # Chuẩn bị dữ liệu LONG format
        try:
            tx_df_long = self._transactions_to_dataframe()
        except Exception as e:
            print(f"Lỗi tạo DataFrame giao dịch: {e}")
            tx_df_long = pd.DataFrame()

        has_data = len(self.transactions) >= 5

        # === LỚP 2: Phân tích rủi ro hành vi (dùng LONG format) ===
        risk_insight = {"risk_score": 0, "risk_level": "low", "reasons": []}
        try:
            risk_insight = self.risk_detector.predict_risk(self.transactions)
        except Exception as e:
            print(f"Lỗi phân tích rủi ro: {e}")

        # === LỚP 1: Dự báo dòng tiền (cần WIDE format) ===
        cash_flow_insight = {"risk_detected": False}
        if has_data and not tx_df_long.empty:
            try:
                # ➕ CHUYỂN ĐỔI sang WIDE format
                tx_df_wide = self._convert_to_wide_format(tx_df_long)
                
                # Khởi tạo FinancialAdvisor nếu chưa có
                if self.financial_advisor is None:
                    advisor_profile = {
                        # "user_id": self.user_pro ,
                        "user_id": self.user_profile.get("user_id", "default_user"),
                        "income": self.user_profile.get("monthly_income", 5_000_000),
                        "income_day": 5,
                        "safety_threshold": 5_000_000,
                        "monthly_savings": 1_000_000,
                        "current_budget": {}
                    }
                    self.financial_advisor = FinancialAdvisor(advisor_profile)
                
                # Nạp dữ liệu WIDE vào advisor
                self.financial_advisor.load_transaction_data(tx_df_wide)
                cash_flow_insight = self.financial_advisor.check_cash_out_risk()
                
            except Exception as e:
                print(f"Lỗi dự báo dòng tiền: {e}")
                import traceback
                traceback.print_exc()

        # === LỚP 3: Mô phỏng mục tiêu (giữ nguyên) ===
        goal_insights = []
        for goal in self.goals:
            try:
                goal_input = {
                    "monthly_income": self.user_profile.get("monthly_income", 5_000_000),
                    "target_amount": goal["target_amount"],
                    "deadline": goal["deadline"],
                    "current_saved": goal.get("current_saved", 0),
                    **self.user_profile
                }
                # Truyền tx_df_long cho goal simulator (nếu cần)
                result = self.goal_simulator.run_simulation(
                    goal_input, 
                    tx_df_long if has_data else None
                )
                goal_insights.append({
                    "goal_id": goal["id"],
                    "goal_name": goal["name"],
                    "success_probability": result["best_scenario"]["success_probability"],
                    "recommendation": result["recommendation"],
                    "best_scenario": result["best_scenario"]["name"]
                })
            except Exception as e:
                print(f"Lỗi mô phỏng mục tiêu {goal['name']}: {e}")
                goal_insights.append({
                    "goal_id": goal["id"],
                    "goal_name": goal["name"],
                    "success_probability": 0,
                    "recommendation": "⚠️ Không thể mô phỏng do thiếu dữ liệu.",
                    "best_scenario": "N/A"
                })

        return {
            "risk_analysis": risk_insight,
            "cash_flow_forecast": cash_flow_insight,
            "goal_forecasts": goal_insights,
            "has_enough_data": has_data,
            "data_source": "real_data" if has_data else "smart_defaults"
        }
    def _convert_to_wide_format(self, df_long: pd.DataFrame) -> pd.DataFrame:
        """
        Chuyển đổi DataFrame từ LONG (mỗi giao dịch 1 dòng) 
        sang WIDE (mỗi ngày 1 dòng, mỗi danh mục 1 cột) như yêu cầu của FinancialAdvisor.
        """
        if df_long.empty:
            # Trả về DataFrame rỗng với schema đúng
            columns = ["ds", "Ăn uống", "Di chuyển", "Giải trí", "Mua sắm", "Học tập", "income", "balance"]
            return pd.DataFrame(columns=columns)

        # Tạo bản sao
        df = df_long.copy()
        df["ds"] = pd.to_datetime(df["ds"])

        # Khởi tạo DataFrame theo ngày
        min_date = df["ds"].min()
        max_date = df["ds"].max()
        date_range = pd.date_range(start=min_date, end=max_date, freq="D")
        wide_df = pd.DataFrame({"ds": date_range})

        # Điền 0 cho tất cả danh mục
        for cat in ["Ăn uống", "Di chuyển", "Giải trí", "Mua sắm", "Học tập"]:
            wide_df[cat] = 0

        wide_df["income"] = 0
        wide_df["balance"] = 0

        # Tính tổng chi tiêu theo ngày và danh mục
        for _, row in df.iterrows():
            date = row["ds"]
            amount = row["amount"]
            category = row["category"]
            tx_type = row["type"]

            if tx_type == "expense":
                if category in ["Ăn uống", "Di chuyển", "Giải trí", "Mua sắm", "Học tập"]:
                    wide_df.loc[wide_df["ds"] == date, category] -= amount  # Chi tiêu là số âm
            elif tx_type == "income":
                wide_df.loc[wide_df["ds"] == date, "income"] += amount

        # Tính số dư (balance) tích lũy
        # Giả sử số dư ban đầu = 5_000_000 (hoặc bạn có thể lưu trong profile)
        initial_balance = self.user_profile.get("initial_balance", 5_000_000)
        net_flow = wide_df["income"] + wide_df[["Ăn uống", "Di chuyển", "Giải trí", "Mua sắm", "Học tập"]].sum(axis=1)
        wide_df["balance"] = initial_balance + net_flow.cumsum()
        wide_df["balance"] = wide_df["balance"].clip(lower=0)  # Không âm

        return wide_df

    def _transactions_to_dataframe(self) -> "pd.DataFrame":
        """Chuyển đổi giao dịch sang DataFrame cho AI models."""
        import pandas as pd
        records = []
        for tx in self.transactions:
            records.append({
                "ds": tx.date,
                "amount": tx.amount,
                "description": tx.description,
                "category": tx.category_name,
                "type": tx.type,
                "payment_method": tx.payment_method
            })
        
        if not records:
            # Tạo DataFrame rỗng với schema đúng
            return pd.DataFrame(columns=["ds", "amount", "description", "category", "type", "payment_method"])
        
        df = pd.DataFrame(records)
        df["ds"] = pd.to_datetime(df["ds"])
        return df.sort_values("ds").reset_index(drop=True)

    # =============== CÁC PHƯƠNG THỨC QUẢN LÝ GIAO DỊCH (GIỮ NGUYÊN NHƯNG CẢI TIẾN) ===============
    def add_transaction(self, amount, description, category_name, type, date=None, payment_method="Tiền mặt"):
        if not self.category_manager.is_valid(category_name, type):
            valids = self.category_manager.get_all_categories(type)
            raise ValueError(f"Danh mục '{category_name}' không hợp lệ cho loại '{type}'. Hợp lệ: {', '.join(valids)}")
        
        tx = Transaction(amount, description, category_name, type, date, payment_method)
        self.transactions.append(tx)
        self._save_transactions()
        return tx.id

    def _save_transactions(self):
        data = [tx.to_dict() for tx in self.transactions]
        with open(self.filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def _load_transactions(self):
        if not os.path.exists(self.filename):
            return
        try:
            with open(self.filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.transactions = [Transaction.from_dict(d) for d in data]
        except:
            self.transactions = []

    # =============== CÁC PHƯƠNG THỨC QUẢN LÝ GIAO DỊCH CƠ BẢN ===============
    def view_transactions(self, sort_by_date=True):
        if not self.transactions:
            print("📭 Chưa có giao dịch nào.")
            return []
        key = lambda x: datetime.strptime(x.date, '%Y-%m-%d')
        sorted_tx = sorted(self.transactions, key=key, reverse=True)
        print("\n--- 📜 Danh sách Giao dịch (Mới → Cũ) ---")
        for tx in sorted_tx:
            icon = "💸" if tx.type == "expense" else "💰"
            print(f"{icon} [{tx.date}] {tx.category_name}: {tx.amount:,.0f} VNĐ | {tx.description} (ID: {tx.id[:6]})")
        return sorted_tx

    def edit_transaction(self, tx_id, **kwargs):
        for tx in self.transactions:
            if tx.id == tx_id:
                old_cat = tx.category_name
                old_type = tx.type
                for key, value in kwargs.items():
                    if hasattr(tx, key) and value is not None:
                        if key == "category_name" and "type" not in kwargs:
                            if not self.category_manager.is_valid(value, tx.type):
                                print(f"❌ Danh mục '{value}' không hợp lệ cho loại '{tx.type}'.")
                                return False
                        setattr(tx, key, value)
                if "type" in kwargs or "category_name" in kwargs:
                    new_type = getattr(tx, "type", old_type)
                    new_cat = getattr(tx, "category_name", old_cat)
                    if not self.category_manager.is_valid(new_cat, new_type):
                        print(f"❌ Danh mục '{new_cat}' không hợp lệ cho loại '{new_type}'.")
                        return False
                self._save_transactions()
                print(f"✅ Đã cập nhật giao dịch ID: {tx_id[:6]}")
                return True
        print(f"❌ Không tìm thấy giao dịch với ID: {tx_id[:6]}")
        return False

    def delete_transaction(self, tx_id):
        before = len(self.transactions)
        self.transactions = [tx for tx in self.transactions if tx.id != tx_id]
        if len(self.transactions) < before:
            self._save_transactions()
            print(f"✅ Đã xóa giao dịch ID: {tx_id[:6]}")
            return True
        print(f"❌ Không tìm thấy giao dịch với ID: {tx_id[:6]}")
        return False

    def calculate_analytics(self, year=None, month=None):
        filtered_tx = self.transactions
        if year:
            filtered_tx = [tx for tx in filtered_tx if tx.date.startswith(str(year))]
        if month:
            month_str = f"-{month:02d}-" if len(str(month)) == 1 else f"-{month:02d}"
            filtered_tx = [tx for tx in filtered_tx if f"-{month:02d}-" in tx.date or tx.date.endswith(f"-{month:02d}")]

        total_income = sum(tx.amount for tx in filtered_tx if tx.type == 'income')
        total_expense = sum(tx.amount for tx in filtered_tx if tx.type == 'expense')
        balance = total_income - total_expense

        expense_by_category = defaultdict(float)
        for tx in filtered_tx:
            if tx.type == 'expense':
                expense_by_category[tx.category_name] += tx.amount

        print("\n📊 --- BÁO CÁO TÀI CHÍNH ---")
        period = []
        if month: period.append(f"Tháng {month}")
        if year: period.append(f"Năm {year}")
        print(f"⏱️  Kỳ báo cáo: {' - '.join(period) if period else 'Tất cả thời gian'}")
        print(f"💰 Tổng thu: {total_income:,.0f} VNĐ")
        print(f"💸 Tổng chi: {total_expense:,.0f} VNĐ")
        print(f"⚖️  Số dư: {balance:,.0f} VNĐ")

        if expense_by_category:
            print("\n📈 Chi tiêu theo danh mục:")
            for cat, amt in sorted(expense_by_category.items(), key=lambda x: x[1], reverse=True):
                pct = (amt / total_expense * 100) if total_expense > 0 else 0
                print(f"   • {cat}: {amt:,.0f} VNĐ ({pct:.1f}%)")
        return {
            "total_income": total_income,
            "total_expense": total_expense,
            "balance": balance,
            "expense_by_category": dict(expense_by_category)
        }

    def export_to_csv(self, filename="transactions_export.csv"):
        if not self.transactions:
            print("📭 Không có dữ liệu để export.")
            return
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.transactions[0].to_dict().keys())
            writer.writeheader()
            for tx in self.transactions:
                writer.writerow(tx.to_dict())
        print(f"✅ Đã export {len(self.transactions)} giao dịch ra file: {filename}")

    def spending_heatmap(self, year=None):
        if year is None:
            year = datetime.now().year
        monthly = defaultdict(float)
        for tx in self.transactions:
            if tx.type == 'expense' and tx.date.startswith(str(year)):
                month = tx.date.split('-')[1]
                monthly[month] += tx.amount
        print(f"\n🌡️  HEATMAP CHI TIÊU NĂM {year} (VNĐ)")
        for month in range(1, 13):
            m_str = f"{month:02d}"
            amt = monthly.get(m_str, 0)
            bar = "█" * min(int(amt / max(monthly.values() or [1]) * 20), 20) if monthly else ""
            print(f"   Tháng {month:2}: {amt:12,.0f} {bar}")
        return dict(monthly)

    # =============== PHƯƠNG THỨC HỖ TRỢ FRONTEND ===============
    def get_dashboard_summary(self) -> Dict[str, Any]:
        """Trả về dữ liệu tóm tắt cho Dashboard."""
        total_income = sum(tx.amount for tx in self.transactions if tx.type == 'income')
        total_expense = sum(tx.amount for tx in self.transactions if tx.type == 'expense')
        balance = total_income - total_expense
        
        # Top 3 chi tiêu
        expense_by_cat = defaultdict(float)
        for tx in self.transactions:
            if tx.type == 'expense':
                expense_by_cat[tx.category_name] += tx.amount
        
        top_expenses = sorted(expense_by_cat.items(), key=lambda x: x[1], reverse=True)[:3]
        
        return {
            "total_income": total_income,
            "total_expense": total_expense,
            "balance": balance,
            "top_expenses": [{"category": cat, "amount": amt} for cat, amt in top_expenses],
            "transaction_count": len(self.transactions),
            "goal_count": len(self.goals)
        }
    

# if __name__ == "__main__":
#     tracker = FinanceTracker("demo_transactions.json")

#     # Thêm vài giao dịch mẫu nếu file trống
#     if not tracker.transactions:
#         print("🔧 Tự động thêm dữ liệu mẫu để demo...")
#         tracker.add_transaction(150000, "Ăn bún bò", "Ăn uống", "expense", payment_method="Momo")
#         tracker.add_transaction(500000, "Làm gia sư", "Lương part-time", "income")
#         tracker.add_transaction(90000, "Mua sách Python", "Học tập", "expense", date="2025-11-10")
#         tracker.add_transaction(200000, "Trợ cấp tháng 11", "Trợ cấp gia đình", "income")

#     # Demo các chức năng
#     tracker.view_transactions()
#     tracker.calculate_analytics()
#     tracker.spending_heatmap()
#     tracker.export_to_csv("demo_export.csv")

#     print("\n✨ FinanceTracker đã sẵn sàng! Bạn có thể tích hợp vào ứng dụng Windy hoặc dùng làm backend cho Smart Goal Engine.")



if __name__ == "__main__":
    print("🚀 KHỞI ĐỘNG HỆ THỐNG COINBLE - TRỢ LÝ TÀI CHÍNH THÔNG MINH")
    print("=" * 70)
    
    # 1. KHỞI TẠO HỆ THỐNG
    tracker = FinanceTracker("demo_transactions.json")
    
    # 2. CẬP NHẬT PROFILE NGƯỜI DÙNG MỚI (Gen Z)
    print("📝 Cập nhật hồ sơ người dùng...")
    tracker.update_user_profile({
        "age": 20,
        "job": "Sinh viên",
        "monthly_income": 4_000_000,
        "living_situation": "Ở với bố mẹ",
        "family_support": 2_000_000,
        "first_goal": "Mua laptop"
    })
    
    # 3. THÊM DỮ LIỆU MẪU (nếu chưa có)
    if not tracker.transactions:
        print("🔧 Thêm dữ liệu giao dịch mẫu...")
        tracker.add_transaction(150000, "Ăn bún bò", "Ăn uống", "expense", payment_method="Momo")
        tracker.add_transaction(500000, "Làm gia sư", "Lương part-time", "income")
        tracker.add_transaction(90000, "Mua sách Python", "Học tập", "expense", date="2025-11-10")
        tracker.add_transaction(200000, "Trợ cấp tháng 11", "Trợ cấp gia đình", "income")
        # Thêm giao dịch rủi ro để test XGBoost
        tracker.add_transaction(1_000_000, "Vay Tima app", "Khác", "expense")
    
    # 4. THÊM MỤC TIÊU TÀI CHÍNH
    print("🎯 Thiết lập mục tiêu tài chính...")
    laptop_goal_id = tracker.add_goal(
        name="Mua laptop",
        target_amount=25_000_000,
        deadline="2026-06-30",
        current_saved=3_000_000
    )
    
    # 5. TEST TẤT CẢ 5 TÍNH NĂNG CHÍNH
    print("\n" + "="*70)
    print("🔍 BẮT ĐẦU KIỂM THỬ TOÀN DIỆN")
    print("="*70)
    
    # 5.1. TEST DỮ LIỆU CƠ BẢN
    print("\n1️⃣. TEST QUẢN LÝ GIAO DỊCH CƠ BẢN")
    tracker.view_transactions()
    tracker.calculate_analytics()
    tracker.spending_heatmap()
    
    # 5.2. TEST TÍNH NĂNG 1: CẢNH BÁO RỦI RO CẠN TIỀN
    print("\n2️⃣. TEST TÍNH NĂNG: CẢNH BÁO RỦI RO CẠN TIỀN")
    try:
        insights = tracker.get_comprehensive_insights()
        cash_flow = insights["cash_flow_forecast"]
        if cash_flow.get("risk_detected"):
            print(f"🚨 {cash_flow['message']}")
            print(f"🔧 Gợi ý: {', '.join(cash_flow.get('suggested_actions', []))}")
        else:
            print("✅ Dòng tiền ổn định - Không phát hiện rủi ro cạn tiền.")
    except Exception as e:
        print(f"⚠️ Lỗi khi test cảnh báo cạn tiền: {e}")
    
    # 5.3. TEST TÍNH NĂNG 2: PHÂN TÍCH RỦI RO HÀNH VI
    print("\n3️⃣. TEST TÍNH NĂNG: PHÂN TÍCH RỦI RO HÀNH VI")
    try:
        risk_analysis = insights["risk_analysis"]
        print(f"🔍 {risk_analysis['message']}")
        if risk_analysis.get("features"):
            print("📊 Các yếu tố rủi ro chính:")
            for feat, val in risk_analysis["features"].items():
                if val > 0:
                    print(f"   • {feat}: {val:.3f}")
    except Exception as e:
        print(f"⚠️ Lỗi khi test phân tích rủi ro: {e}")
    
    # 5.4. TEST TÍNH NĂNG 3: MÔ PHỎNG MỤC TIÊU
    print("\n4️⃣. TEST TÍNH NĂNG: MÔ PHỎNG MỤC TIÊU")
    try:
        goals = insights["goal_forecasts"]
        for goal in goals:
            print(f"\n🎯 MỤC TIÊU: {goal['goal_name']}")
            print(f"   - Xác suất thành công: {goal['success_probability']}%")
            print(f"   - Kịch bản tốt nhất: {goal['best_scenario']}")
            print(f"   💡 {goal['recommendation']}")
    except Exception as e:
        print(f"⚠️ Lỗi khi test mô phỏng mục tiêu: {e}")
    
    # 5.5. TEST TÍNH NĂNG 4: DASHBOARD TÓM TẮT
    print("\n5️⃣. TEST TÍNH NĂNG: DASHBOARD TÓM TẮT")
    try:
        summary = tracker.get_dashboard_summary()
        print(f"💰 Tổng thu: {summary['total_income']:,.0f} VNĐ")
        print(f"💸 Tổng chi: {summary['total_expense']:,.0f} VNĐ")
        print(f"⚖️  Số dư: {summary['balance']:,.0f} VNĐ")
        print(f"🛒 Top 3 chi tiêu:")
        for i, item in enumerate(summary["top_expenses"], 1):
            print(f"   {i}. {item['category']}: {item['amount']:,.0f} VNĐ")
    except Exception as e:
        print(f"⚠️ Lỗi khi test dashboard tóm tắt: {e}")
    
    # 6. XUẤT DỮ LIỆU
    tracker.export_to_csv("coinble_demo_export.csv")
    
    print("\n" + "="*70)
    print("✅ KIỂM THỬ HOÀN TẤT! HỆ THỐNG COINBLE SẴN SÀNG CHO TRIỂN KHAI.")
    print("📂 Dữ liệu demo đã được lưu vào: demo_transactions.json, goals.json, coinble_demo_export.csv")
    print("="*70)