import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

class AdvancedRiskDetector:
    """
    Sử dụng XGBoost (Supervised Learning) để phân loại người dùng rủi ro.
    Mô hình được huấn luyện trên các đặc trưng hành vi tài chính phức tạp.
    Đã khắc phục lỗi SettingWithCopyWarning và TypeError liên quan đến cột date.
    """
    def __init__(self):
        # Mô hình mạnh mẽ hơn cho Classification
        self.model = XGBClassifier(
            objective='binary:logistic',
            use_label_encoder=False,
            eval_metric='logloss',
            n_estimators=100,
            learning_rate=0.05,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.risky_keywords = {
            'trả góp', 'vay', 'tín dụng', 'tima', 'f88', 'fe', 'home', 
            'momo vay', 'zalopay vay', 'kredivo', 'hd saison', 'mcredit',
            'nợ', 'gốc', 'lãi', 'đáo hạn', 'app vay', 'web vay'
        }
        # Lưu trữ các giá trị trung bình để chuẩn hóa khi predict
        self.proba_mean = 0.5
        self.proba_std = 0.1

    def _to_df(self, transactions):
        """Chuyển đổi giao dịch thành DataFrame và tiền xử lý cơ bản."""
        if not transactions:
            return None
        tx_dicts = transactions if isinstance(transactions[0], dict) else [tx.to_dict() for tx in transactions]
        df = pd.DataFrame(tx_dicts)
        
        # Xử lý lỗi: Đảm bảo tất cả các cột cần thiết tồn tại trước khi truy cập
        if 'date' not in df.columns or 'amount' not in df.columns:
             print("LỖI DỮ LIỆU: Thiếu cột 'date' hoặc 'amount'.")
             return None
             
        # Chuyển đổi date sang datetime object
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df['amount'] = df['amount'].astype(float)
        df = df.sort_values('date').reset_index(drop=True)
        return df

    def _extract_features(self, df: pd.DataFrame):
        """Trích xuất 10 đặc trưng hành vi và tài chính nâng cao."""
        if df is None or df.empty:
            return np.array([[0.0] * 10])

        # FIX 1: Tạo bản sao tường minh để tránh SettingWithCopyWarning
        df = df.copy() 
        
        # FIX 2: Đảm bảo cột 'date' là datetime object để tính toán, khắc phục TypeError
        # (Bước này cần thiết vì khi slicing từ DF lớn, kiểu dữ liệu có thể bị mất)
        if df['date'].dtype != '<M8[ns]': # Kiểm tra nếu chưa phải datetime
             df['date'] = pd.to_datetime(df['date'], errors='coerce')

        # Loại bỏ các hàng có ngày không hợp lệ sau khi chuyển đổi
        df = df.dropna(subset=['date'])

        if df.empty:
             return np.array([[0.0] * 10])

        total_tx = len(df)
        
        # 1. Tỷ lệ giao dịch RỦI RO (từ khóa)
        def is_risky_tx(row):
            # Thận trọng với các giá trị bị thiếu (None/NaN)
            text = f"{row.get('description', '') or ''} {row.get('category', '') or ''}".lower()
            return any(keyword in text for keyword in self.risky_keywords)
        
        # FIX: Sử dụng .loc để gán giá trị cho cột mới
        df.loc[:, 'is_risky'] = df.apply(is_risky_tx, axis=1)
        risky_ratio = df['is_risky'].sum() / total_tx if total_tx > 0 else 0.0

        # 2. Chi tiêu / Thu nhập
        total_income = df[df['type'].str.lower() == 'income']['amount'].sum()
        total_expense = df[df['type'].str.lower() == 'expense']['amount'].sum()
        expense_to_income = total_expense / (total_income + 1) # +1 tránh chia cho 0
        
        # 3. Biến động Số dư (Sử dụng CV - Hệ số biến thiên để chuẩn hóa)
        # FIX: Sử dụng .loc để gán giá trị cho cột mới
        df.loc[:, 'net_flow'] = df.apply(
            lambda row: row['amount'] if row['type'].lower() == 'income' else -row['amount'], 
            axis=1
        )
        # FIX: Sử dụng .loc để gán giá trị cho cột mới
        df.loc[:, 'balance'] = df['net_flow'].cumsum()
        
        balance_mean = df['balance'].mean()
        balance_std = df['balance'].std() if len(df) > 1 else 0.0
        # Tránh lỗi chia cho 0 nếu tất cả số dư là 0
        balance_cv = balance_std / (abs(balance_mean) + 1) 
        
        # 4. Tần suất giao dịch
        days = (df['date'].max() - df['date'].min()).days + 1
        avg_tx_per_day = total_tx / days if days > 0 else 0.0
        
        # 5. Mức độ phụ thuộc Momo (Chỉ tiêu)
        momo_expense = df[(df['payment_method'].str.lower() == 'momo') & (df['type'].str.lower() == 'expense')]['amount'].sum()
        momo_ratio_expense = momo_expense / (total_expense + 1)
        
        # 6. Mức độ chi tiêu giải trí
        entertainment_expense = df[(df['category'].str.lower() == 'giải trí') & (df['type'].str.lower() == 'expense')]['amount'].sum()
        entertainment_ratio = entertainment_expense / (total_expense + 1)
        
        # 7. Tỷ lệ giao dịch lớn (Outliers)
        Q1 = df['amount'].quantile(0.25)
        Q3 = df['amount'].quantile(0.75)
        IQR = Q3 - Q1
        upper_bound = Q3 + 1.5 * IQR
        large_tx_count = len(df[df['amount'] > upper_bound])
        large_tx_ratio = large_tx_count / total_tx if total_tx > 0 else 0.0

        # 8. Mức độ Tiết kiệm/Đầu tư (Tỷ lệ chi vào category "Tiết kiệm")
        saving_expense = df[(df['category'].str.lower() == 'tiết kiệm') & (df['type'].str.lower() == 'expense')]['amount'].sum()
        saving_ratio = saving_expense / (total_expense + 1)
        
        # 9. Số dư cuối cùng (Dấu hiệu của quỹ khẩn cấp)
        final_balance = df['balance'].iloc[-1] if not df.empty else 0.0
        
        # 10. Tổng số giao dịch
        
        features = np.array([[
            risky_ratio,            # 1
            expense_to_income,      # 2
            balance_cv,             # 3
            avg_tx_per_day,         # 4
            momo_ratio_expense,     # 5
            entertainment_ratio,    # 6
            large_tx_ratio,         # 7
            saving_ratio,           # 8
            final_balance,          # 9 
            float(total_tx)         # 10
        ]])
        
        return features

    def fit(self, transactions_df: pd.DataFrame, risk_labels_df: pd.DataFrame):
        """Huấn luyện mô hình XGBoost."""
        
        all_features = []
        # Đảm bảo chỉ lấy các user_id có nhãn rủi ro (để khớp X và Y)
        user_ids = risk_labels_df['user_id'].unique().tolist()
        
        for user_id in user_ids:
            # Lấy slice dữ liệu
            user_tx = transactions_df[transactions_df['user_id'] == user_id]
            # _extract_features sẽ tự động xử lý DateType và tạo copy
            feat = self._extract_features(user_tx) 
            all_features.append(feat[0])
            
        X = np.array(all_features)
        y = risk_labels_df.set_index('user_id').loc[user_ids]['is_risky'].values.astype(int)

        # Chuẩn hóa (Scaling) dữ liệu
        # Chỉ scale nếu có đủ dữ liệu (tránh lỗi khi X chỉ có 1 hàng)
        if len(X) > 1:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = X
        
        # Huấn luyện mô hình
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Lưu trữ điểm trung bình và độ lệch chuẩn của xác suất cho chuẩn hóa điểm rủi ro
        probas = self.model.predict_proba(X_scaled)[:, 1]
        self.proba_mean = np.mean(probas)
        self.proba_std = np.std(probas)
        
        print(f"✅ AdvancedRiskDetector (XGBoost) đã được huấn luyện trên {len(X)} người dùng.")

    def predict_risk(self, transactions):
        """Dự đoán rủi ro cho 1 người dùng."""
        df = self._to_df(transactions)
        
        if df is None or df.empty:
             return {
                "risk_score": 0.0,
                "is_risky": False,
                "message": "📭 Chưa có dữ liệu giao dịch.",
                "model_used": "none"
            }

        # Trích xuất đặc trưng và chuẩn hóa
        feat = self._extract_features(df)
        
        # Nếu chưa huấn luyện, quay về Rule-Based mạnh
        if not self.is_fitted:
            risky_ratio = feat[0][0]
            if risky_ratio > 0.01:
                message = (
                    "⚠️ **Cảnh báo rủi ro tài chính**\n"
                    f"Phát hiện {round(risky_ratio*100, 1)}% giao dịch liên quan đến **tín dụng/tạm ứng**.\n"
                    "Cần kiểm soát chi tiêu và tránh vay nóng!"
                )
                return {
                    "risk_score": 75.0,
                    "is_risky": True,
                    "message": message,
                    "model_used": "rule_based_enhanced"
                }
            else:
                 return {
                    "risk_score": 10.0,
                    "is_risky": False,
                    "message": "✅ Không phát hiện hành vi rủi ro. Tiếp tục duy trì!",
                    "model_used": "rule_based_enhanced"
                }

        X_scaled = self.scaler.transform(feat)
        
        # Dự đoán xác suất rủi ro (0 đến 1)
        risk_proba = self.model.predict_proba(X_scaled)[0, 1]
        is_risky = self.model.predict(X_scaled)[0] == 1
        
        # Chuẩn hóa điểm rủi ro (0-100)
        risk_score = 100 / (1 + np.exp(-10 * (risk_proba - 0.5)))
        
        final_score = float(round(risk_score, 1))
        
        # Thông báo cá nhân hóa dựa trên đặc trưng mạnh nhất
        features_dict = {
            "risky_ratio": feat[0][0],
            "expense_to_income": feat[0][1],
            "balance_cv": feat[0][2],
            "momo_ratio_expense": feat[0][4],
            "entertainment_ratio": feat[0][5],
            "saving_ratio": feat[0][7],
        }
        
        reasons = []
        if features_dict['risky_ratio'] > 0.01:
             reasons.append(f"• **{round(features_dict['risky_ratio']*100, 1)}%** giao dịch liên quan đến **tín dụng/vay nóng**.")
        if features_dict['expense_to_income'] > 1.2:
             reasons.append(f"• **Chi tiêu cao hơn thu nhập** ({round(features_dict['expense_to_income']*100)}% thu nhập bị chi).")
        if features_dict['balance_cv'] > 500: # Ngưỡng CV hợp lý (dựa trên dữ liệu đã tạo)
             reasons.append("• **Số dư tài khoản dao động quá mạnh** (thiếu ổn định).")
        if features_dict['momo_ratio_expense'] > 0.6:
             reasons.append(f"• Mức độ **phụ thuộc cao vào ví điện tử** ({round(features_dict['momo_ratio_expense']*100)}% chi tiêu qua Momo).")
        if features_dict['entertainment_ratio'] > 0.3:
             reasons.append(f"• **Chi tiêu Giải trí quá cao** ({round(features_dict['entertainment_ratio']*100)}% tổng chi tiêu).")
        
        # Luôn có lý do nếu rủi ro
        if is_risky and not reasons:
             reasons.append("• Hành vi bất thường không nằm trong các yếu tố chính, có thể là sự kết hợp tinh vi của các đặc trưng khác.")

        if is_risky:
            message = (
                f"⚠️ **CẢNH BÁO RỦI RO CÁ NHÂN** (Điểm: {final_score})\n"
                "Mô hình phát hiện **HÀNH VI TÀI CHÍNH BẤT ỔN** dựa trên các yếu tố:\n"
                f"{'\n'.join(reasons)}\n\n"
                "💡 **Hành động khuyên dùng**:\n"
                "- Ưu tiên trả nợ và giảm chi tiêu không thiết yếu.\n"
                "- Tăng cường khoản tiết kiệm hàng tháng."
            )
        else:
            message = (
                f"✅ **TÌNH HÌNH TÀI CHÍNH LÀNH MẠNH** (Điểm: {final_score})\n"
                "Bạn đang duy trì thói quen chi tiêu ổn định. Hãy tiếp tục phát huy!\n\n"
                "💡 **Gợi ý**:\n"
                "- Tối ưu hóa đầu tư nếu có thể.\n"
                "- Duy trì tỷ lệ tiết kiệm cao hơn."
            )

        return {
            "risk_score": final_score,
            "is_risky": is_risky,
            "message": message,
            "model_used": "XGBoost_Classifier",
            "features": {k: float(v) for k, v in features_dict.items()}
        }
    

# =============== CHẠY THỬ (TEST HARNESS) ===============
if __name__ == "__main__":
    # Đọc dữ liệu đã tạo từ data_generator.py (cần chạy file đó trước)
    try:
        transactions_df = pd.read_csv('transactions.csv')
        risk_labels_df = pd.read_csv('risk_labels.csv')
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'transactions.csv' hoặc 'risk_labels.csv'. Vui lòng chạy script data_generator trước.")
        exit()

    detector = AdvancedRiskDetector()
    
    # BƯỚC 1: Huấn luyện mô hình trên toàn bộ 50 người dùng
    detector.fit(transactions_df, risk_labels_df)
    
    print("\n--- KẾT QUẢ DỰ ĐOÁN ---")
    
    # BƯỚC 2: Dự đoán cho 1 người dùng bình thường (User 001)
    user_normal = transactions_df[transactions_df['user_id'] == 'user_001'].to_dict('records')
    result_normal = detector.predict_risk(user_normal)
    print(f"\n[USER 001 - BÌNH THƯỜNG] (Ground Truth: {risk_labels_df[risk_labels_df['user_id'] == 'user_001']['is_risky'].iloc[0]})")
    print(result_normal['message'])
    
    # BƯỚC 3: Dự đoán cho 1 người dùng RỦI RO (User 045)
    user_risky = transactions_df[transactions_df['user_id'] == 'user_045'].to_dict('records')
    result_risky = detector.predict_risk(user_risky)
    print(f"\n[USER 045 - RỦI RO] (Ground Truth: {risk_labels_df[risk_labels_df['user_id'] == 'user_045']['is_risky'].iloc[0]})")
    print(result_risky['message'])

    # BƯỚC 4: Dự đoán cho 1 người dùng không có giao dịch (Fall back Test)
    user_empty = []
    result_empty = detector.predict_risk(user_empty)
    print(f"\n[USER RỖNG]")
    print(result_empty['message'])
