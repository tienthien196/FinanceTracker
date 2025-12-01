# model/risk_model_manager.py
import os
import joblib
import pandas as pd
from ai.risk_detector import AdvancedRiskDetector

MODEL_PATH = "models/risk_detector_model.joblib"
DEFAULT_TRANSACTIONS_CSV = r"E:\__main__\lam_lai_do_an\transactions.csv"
DEFAULT_LABELS_CSV = r"E:\__main__\lam_lai_do_an\risk_labels.csv"

def ensure_model_trained(
    transactions_csv: str = DEFAULT_TRANSACTIONS_CSV,
    labels_csv: str = DEFAULT_LABELS_CSV
) -> AdvancedRiskDetector:
    """
    Đảm bảo mô hình đã được huấn luyện:
    - Nếu file mô hình tồn tại → load và trả về.
    - Nếu KHÔNG → tự động huấn luyện từ dữ liệu mặc định và lưu lại.
    """
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    if os.path.exists(MODEL_PATH):
        print("🔄 Đang tải mô hình rủi ro đã huấn luyện...")
        data = joblib.load(MODEL_PATH)
        detector = AdvancedRiskDetector()
        detector.model = data['model']
        detector.scaler = data['scaler']
        detector.is_fitted = True
        detector.proba_mean = data['proba_mean']
        detector.proba_std = data['proba_std']
        detector.risky_keywords = data['risky_keywords']
        print("✅ Mô hình XGBoost đã sẵn sàng cho dự đoán!")
        return detector

    # ------- TỰ ĐỘNG HUẤN LUYỆN NẾU CHƯA CÓ -------
    print("⚠️  Chưa tìm thấy mô hình đã huấn luyện. Bắt đầu huấn luyện tự động...")
    
    if not os.path.exists(transactions_csv) or not os.path.exists(labels_csv):
        print("❌ LỖI: Không tìm thấy file dữ liệu huấn luyện!")
        print(f"👉 Vui lòng đảm bảo các file tồn tại:\n - {transactions_csv}\n - {labels_csv}")
        print("⚠️  Sẽ sử dụng rule-based fallback.")
        return AdvancedRiskDetector()  # fallback

    try:
        # Tải dữ liệu
        print("📦 Đang tải dữ liệu huấn luyện...")
        transactions_df = pd.read_csv(transactions_csv)
        risk_labels_df = pd.read_csv(labels_csv)
        risk_labels_df['is_risky'] = risk_labels_df['is_risky'].astype(int)

        # Huấn luyện
        print("🧠 Đang huấn luyện AdvancedRiskDetector (XGBoost)...")
        detector = AdvancedRiskDetector()
        detector.fit(transactions_df, risk_labels_df)

        # Lưu mô hình
        joblib.dump({
            'model': detector.model,
            'scaler': detector.scaler,
            'is_fitted': True,
            'proba_mean': detector.proba_mean,
            'proba_std': detector.proba_std,
            'risky_keywords': detector.risky_keywords
        }, MODEL_PATH)

        print(f"✅ Huấn luyện thành công! Mô hình đã được lưu tại: {MODEL_PATH}")
        return detector

    except Exception as e:
        print(f"❌ LỖI khi huấn luyện mô hình: {e}")
        print("⚠️  Sẽ sử dụng rule-based fallback.")
        import traceback
        traceback.print_exc()
        return AdvancedRiskDetector()