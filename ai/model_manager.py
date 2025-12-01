# ai/model_manager.py
"""
Model Manager cho CoinBle – Quản lý lifecycle mô hình AI theo từng người dùng.
- Lưu/truy xuất model Prophet theo user_id và danh mục
- Tự động retrain khi có dữ liệu mới đáng kể
- Fallback an toàn nếu model chưa tồn tại
"""

import os
import pickle
import pandas as pd
from datetime import datetime
from prophet import Prophet
from typing import Optional, Dict, Any

from .modelv3 import CATEGORIES


class ModelManager:
    def __init__(
        self,
        user_id: str,
        base_model_dir: str = "ai/models"
    ):
        """
        Khởi tạo quản lý model cho một người dùng cụ thể.
        :param user_id: ID duy nhất của người dùng
        :param base_model_dir: Thư mục gốc lưu model (mặc định: ai/models)
        """
        self.user_id = str(user_id)
        self.model_dir = os.path.join(base_model_dir, self.user_id)
        self.metadata_path = os.path.join(self.model_dir, "metadata.pkl")
        os.makedirs(self.model_dir, exist_ok=True)

        # Tải metadata nếu có (lưu ngày train cuối, số giao dịch)
        self.metadata: Dict[str, Any] = self._load_metadata()

    def _load_metadata(self) -> Dict[str, Any]:
        """Tải metadata (ngày train, số giao dịch) để quyết định retrain."""
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return {}
        return {}

    def _save_metadata(self, data: Dict[str, Any]):
        """Lưu metadata sau khi train."""
        try:
            with open(self.metadata_path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"[ModelManager] Warning: Không lưu được metadata: {e}")

    def _get_model_path(self, category: str) -> str:
        """Trả về đường dẫn file model cho danh mục."""
        if category not in CATEGORIES:
            raise ValueError(f"Danh mục '{category}' không hợp lệ. Phải thuộc: {CATEGORIES}")
        return os.path.join(self.model_dir, f"{category.replace(' ', '_')}.pkl")

    def _should_retrain(self, current_tx_count: int, last_tx_count: int = 0) -> bool:
        """
        Quyết định có nên retrain model không.
        Hiện tại: retrain nếu thêm ≥10 giao dịch mới.
        (Bạn có thể mở rộng: theo thời gian, độ lệch dự báo, v.v.)
        """
        return (current_tx_count - last_tx_count) >= 10

    def _fit_prophet_model(self, df: pd.DataFrame, category: str) -> Prophet:
        """
        Huấn luyện Prophet model cho một danh mục.
        Logic tương tự forecast_category_spend nhưng chỉ fit, không predict.
        """
        df_cat = df[["ds", category]].copy().rename(columns={category: "y"})
        df_cat["y"] = -df_cat["y"]  # Chuyển chi tiêu thành số dương

        # Loại bỏ dòng NaN hoặc y <= 0
        df_cat = df_cat[(df_cat["y"] > 0) & (df_cat["y"].notna())]

        if df_cat.empty:
            raise ValueError(f"Không có dữ liệu hợp lệ để huấn luyện cho danh mục '{category}'")

        m = Prophet(
            growth="flat",
            weekly_seasonality=True,
            yearly_seasonality=len(df_cat) >= 300,
            seasonality_mode="additive",
            interval_width=0.85
        )
        m.add_country_holidays(country_name='VN')
        m.fit(df_cat)
        return m

    def get_or_train_model(
        self,
        category: str,
        transaction_df: pd.DataFrame
    ) -> Optional[Prophet]:
        """
        Lấy model đã lưu hoặc huấn luyện mới nếu cần.
        :param category: Danh mục chi tiêu (phải thuộc CATEGORIES)
        :param transaction_df: DataFrame giao dịch đầy đủ
        :return: Prophet model hoặc None (nếu không đủ dữ liệu)
        """
        model_path = self._get_model_path(category)
        current_tx_count = len(transaction_df)

        # Kiểm tra xem có model cũ không
        model_exists = os.path.exists(model_path)
        last_tx_count = self.metadata.get(f"{category}_tx_count", 0)

        # Quyết định retrain
        need_retrain = (
            not model_exists or
            self._should_retrain(current_tx_count, last_tx_count)
        )

        if need_retrain:
            try:
                print(f"[ModelManager] Đang huấn luyện model cho user '{self.user_id}', danh mục '{category}'...")
                model = self._fit_prophet_model(transaction_df, category)

                # Lưu model
                with open(model_path, "wb") as f:
                    pickle.dump(model, f)

                # Cập nhật metadata
                self.metadata[f"{category}_tx_count"] = current_tx_count
                self.metadata[f"{category}_last_trained"] = datetime.now().isoformat()
                self._save_metadata(self.metadata)

                return model

            except Exception as e:
                print(f"[ModelManager] Lỗi khi huấn luyện model cho '{category}': {e}")
                # Fallback: nếu không train được → thử load model cũ (nếu có)
                if model_exists:
                    try:
                        with open(model_path, "rb") as f:
                            return pickle.load(f)
                    except:
                        return None
                return None

        else:
            # Tải model đã có
            try:
                with open(model_path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"[ModelManager] Lỗi khi tải model '{category}': {e}")
                return None

    def predict_category(
        self,
        category: str,
        transaction_df: pd.DataFrame,
        horizon_days: int = 30
    ) -> pd.DataFrame:
        """
        Dự báo chi tiêu cho một danh mục (sử dụng model đã quản lý).
        Tự động train nếu cần.
        """
        model = self.get_or_train_model(category, transaction_df)
        if model is None:
            # Fallback: dùng trung bình lịch sử nếu không có model
            avg_spend = -transaction_df[category].mean()
            avg_spend = max(0, avg_spend)
            dates = pd.date_range(
                start=transaction_df["ds"].max() + pd.Timedelta(days=1),
                periods=horizon_days,
                freq="D"
            )
            return pd.DataFrame({
                "ds": dates,
                "yhat": [avg_spend] * horizon_days,
                "yhat_lower": [avg_spend * 0.7] * horizon_days,
                "yhat_upper": [avg_spend * 1.3] * horizon_days
            })

        # Dự báo bình thường
        future = model.make_future_dataframe(periods=horizon_days)
        forecast = model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon_days)