# ==============================
# DỰ ĐOÁN NHU CẦU CAO HÀNG LOẠT
# Dành cho dữ liệu mới từ file CSV
# ==============================

import pandas as pd
import joblib
import os

# -----------------------------
# BƯỚC 1: TẢI MÔ HÌNH VÀ SCALER
# -----------------------------
try:
    model = joblib.load("high_demand_model.pkl")
    scaler = joblib.load("scaler.pkl")
    print("✅ Đã tải thành công model và scaler.")
except FileNotFoundError:
    print("❌ Không tìm thấy file .pkl. Vui lòng chắc chắn rằng 'high_demand_model.pkl' và 'scaler.pkl' nằm cùng thư mục.")
    exit()

# -----------------------------
# BƯỚC 2: ĐỌC DỮ LIỆU MỚI
# -----------------------------
try:
    input_file = "final_dataset_with_features.csv"  # <- bạn có thể đổi tên file ở đây
    df_new = pd.read_csv(input_file)
    print(f"📂 Đã đọc dữ liệu từ '{input_file}'.")
except FileNotFoundError:
    print(f"❌ Không tìm thấy file '{input_file}'. Vui lòng kiểm tra lại tên và đường dẫn.")
    exit()

# -----------------------------
# BƯỚC 3: TIỀN XỬ LÝ DỮ LIỆU MỚI (One-hot encoding)
# -----------------------------
# Mã hóa biến phân loại (TempCategory)
df_new_encoded = pd.get_dummies(df_new, columns=['TempCategory'], drop_first=True)

# Danh sách các cột được dùng để huấn luyện
feature_cols = ['Temperature', 'Rainfall', 'Stock', 'CampaignActive', 'IsWeekend'] + \
               [col for col in df_new_encoded.columns if col.startswith('TempCategory_')]

# Kiểm tra xem các cột cần thiết có đủ không
missing_cols = [col for col in feature_cols if col not in df_new_encoded.columns]
if missing_cols:
    print(f"❌ Thiếu cột đầu vào: {missing_cols}")
    exit()

# Đảm bảo thứ tự cột giống lúc huấn luyện
X_new = df_new_encoded[feature_cols]

# -----------------------------
# BƯỚC 4: CHUẨN HÓA & DỰ ĐOÁN
# -----------------------------
X_scaled = scaler.transform(X_new)
df_new['PredictedHighDemand'] = model.predict(X_scaled)
df_new['HighDemandProbability'] = model.predict_proba(X_scaled)[:, 1]

# -----------------------------
# BƯỚC 5: LƯU KẾT QUẢ
# -----------------------------
output_file = "new_data_with_predictions.csv"
df_new.to_csv(output_file, index=False)
print(f"✅ Kết quả đã được lưu vào '{output_file}'.")
