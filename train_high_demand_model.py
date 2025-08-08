# ==============================
# MÔ HÌNH DỰ ĐOÁN NHU CẦU CAO
# Tác giả: Tran Tien Hung
# Dữ liệu đầu vào: final_dataset_with_features.csv
# ==============================

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# -----------------------------
# BƯỚC 1: ĐỌC DỮ LIỆU
# -----------------------------
# Đảm bảo file đã được tạo từ các bước xử lý trước đó
df = pd.read_csv("final_dataset_with_features.csv")

# -----------------------------
# BƯỚC 2: CHỌN CÁC CỘT SỬ DỤNG ĐỂ HUẤN LUYỆN (CÓ MỞ RỘNG)
# -----------------------------
# Mã hóa cột phân loại TempCategory sang biến số (One-hot encoding)
df_encoded = pd.get_dummies(df, columns=['TempCategory'], drop_first=True)

# Danh sách cột đầu vào sau mã hóa
feature_cols = ['Temperature', 'Rainfall', 'Stock', 'CampaignActive', 'IsWeekend'] + \
               [col for col in df_encoded.columns if col.startswith('TempCategory_')]

X = df_encoded[feature_cols]

# Biến mục tiêu
y = df_encoded['HighDemand'].astype(int)


# -----------------------------
# BƯỚC 3: CHIA TẬP TRAIN/TEST
# -----------------------------
# 80% huấn luyện, 20% kiểm tra, phân phối class đều
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# BƯỚC 4: CHUẨN HÓA DỮ LIỆU
# -----------------------------
# Giúp mô hình hoạt động ổn định hơn
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# BƯỚC 5: TINH CHỈNH SIÊU THAM SỐ VÀ HUẤN LUYỆN MÔ HÌNH
# -----------------------------
from sklearn.model_selection import GridSearchCV

# Định nghĩa lưới tham số để tìm kiếm
param_grid = {
    'n_estimators': [100, 150, 200],  # Số lượng cây
    'max_depth': [None, 10, 20],  # Độ sâu tối đa của cây
    'min_samples_split': [2, 5], # Số mẫu tối thiểu để chia nhánh
    'min_samples_leaf': [1, 2] # Số mẫu tối thiểu ở mỗi lá
}

# Khởi tạo mô hình
rf = RandomForestClassifier(random_state=42)

# Sử dụng GridSearchCV để tìm tham số tốt nhất với 5-fold cross-validation
# Scoring='roc_auc' tập trung vào khả năng phân loại tổng thể
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2, scoring='roc_auc')
grid_search.fit(X_train_scaled, y_train)

# Lấy ra mô hình tốt nhất
model = grid_search.best_estimator_

print("THAM SỐ TỐT NHẤT ĐƯỢC TÌM THẤY")
print(grid_search.best_params_)

# -----------------------------
# BƯỚC 6: ĐÁNH GIÁ MÔ HÌNH TỐT NHẤT
# -----------------------------
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print("=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("\n=== ROC-AUC SCORE ===")
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

# -----------------------------
# BƯỚC 6.1: HIỂN THỊ FEATURE IMPORTANCE
# -----------------------------
import matplotlib.pyplot as plt
import seaborn as sns

# Lấy importance từ model
importances = model.feature_importances_
feature_names = feature_cols

# Tạo DataFrame để dễ xử lý và sắp xếp
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by="Importance", ascending=True)

# Vẽ biểu đồ thanh
plt.figure(figsize=(8, 5))
sns.barplot(x="Importance", y="Feature", data=importance_df, palette="Blues_d")
plt.title("Mức độ quan trọng của các đặc trưng đầu vào")
plt.xlabel("Độ quan trọng (Gini Importance)")
plt.ylabel("Đặc trưng")
plt.tight_layout()
plt.show()


# -----------------------------
# BƯỚC 7: LƯU MÔ HÌNH VÀ SCALER
# -----------------------------
# Dùng cho API, tái sử dụng, hoặc nhúng vào hệ thống BI
joblib.dump(model, "high_demand_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\n✅ Mô hình và scaler đã được lưu thành công!")
