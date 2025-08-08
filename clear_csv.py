import pandas as pd
import numpy as np
import os

# Lấy đường dẫn tuyệt đối tới thư mục chứa script
script_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------
# BƯỚC 1: ĐỌC DỮ LIỆU TỪ CÁC FILE CSV
# ---------------------------------------------------
# Dùng parse_dates để tự động chuyển cột ngày thành kiểu datetime
sales = pd.read_csv(os.path.join(script_dir, "sales_history_messy.csv"), parse_dates=["Date"])
inventory = pd.read_csv(os.path.join(script_dir, "inventory_levels_messy.csv"), parse_dates=["LastUpdated"])
weather = pd.read_csv(os.path.join(script_dir, "weather_data_messy.csv"), parse_dates=["Date"])
marketing = pd.read_csv(os.path.join(script_dir, "marketing_campaigns_messy.csv"), parse_dates=["StartDate", "EndDate"])

# ---------------------------------------------------
# BƯỚC 2: KHÁM PHÁ VÀ KIỂM TRA DỮ LIỆU THÔ
# ---------------------------------------------------
print(sales.info())      # Xem thông tin cấu trúc dataframe sales
print(inventory.info())
print(weather.info())
print(marketing.info())

print(sales.isnull().sum())     # Đếm số lượng giá trị thiếu trong mỗi cột
print(inventory.isnull().sum())

# ---------------------------------------------------
# BƯỚC 3: LÀM SẠCH DỮ LIỆU SALES
# ---------------------------------------------------

# Chuẩn hóa định dạng chuỗi (bỏ khoảng trắng, viết hoa)
sales['ProductID'] = sales['ProductID'].str.strip().str.upper()
sales['StoreID'] = sales['StoreID'].str.strip().str.upper()
sales['Category'] = sales['Category'].str.strip().str.capitalize()

# Đảm bảo UnitsSold là kiểu số (nếu lỗi thì chuyển thành NaN)
sales['UnitsSold'] = pd.to_numeric(sales['UnitsSold'], errors='coerce')

# Điền giá trị thiếu cho Category bằng 'Unknown'
sales['Category'].fillna('Unknown', inplace=True)

# Điền giá trị thiếu cho UnitsSold bằng trung vị
sales['UnitsSold'].fillna(sales['UnitsSold'].median(), inplace=True)

# Loại bỏ các bản ghi có doanh số âm hoặc quá lớn (giả định > 500 là lỗi)
sales = sales[(sales['UnitsSold'] >= 0) & (sales['UnitsSold'] < 500)]

# Loại bỏ dòng trùng lặp hoàn toàn
sales.drop_duplicates(inplace=True)

# ---------------------------------------------------
# BƯỚC 4: LÀM SẠCH DỮ LIỆU INVENTORY
# ---------------------------------------------------
inventory['ProductID'] = inventory['ProductID'].str.strip().str.upper()
inventory['StoreID'] = inventory['StoreID'].str.strip().str.upper()

# Chuyển Stock thành số, lỗi thì NaN
inventory['Stock'] = pd.to_numeric(inventory['Stock'], errors='coerce')

# Chỉ giữ lại những bản ghi có tồn kho không âm
inventory = inventory[inventory['Stock'] >= 0]

# Điền giá trị thiếu cho Stock bằng trung vị
inventory['Stock'].fillna(inventory['Stock'].median(), inplace=True)

# Chuẩn hóa lại cột ngày
inventory['LastUpdated'] = pd.to_datetime(inventory['LastUpdated'], errors='coerce')

inventory.drop_duplicates(inplace=True)

# ---------------------------------------------------
# BƯỚC 5: LÀM SẠCH DỮ LIỆU WEATHER
# ---------------------------------------------------

# Loại bỏ các bản ghi có nhiệt độ bất hợp lý (< -30 hoặc > 60 độ C)
weather = weather[(weather['Temperature'] > -30) & (weather['Temperature'] < 60)]

# Điền nhiệt độ thiếu bằng trung vị
weather['Temperature'].fillna(weather['Temperature'].median(), inplace=True)

# Điền lượng mưa thiếu bằng 0
weather['Rainfall'].fillna(0, inplace=True)

weather.drop_duplicates(inplace=True)

# ---------------------------------------------------
# BƯỚC 6: LÀM SẠCH DỮ LIỆU MARKETING
# ---------------------------------------------------
marketing['ProductID'] = marketing['ProductID'].str.strip().str.upper()
marketing['Channel'] = marketing['Channel'].str.strip().str.title()

# Điền ngân sách thiếu bằng trung vị
marketing['Budget'].fillna(marketing['Budget'].median(), inplace=True)

marketing.drop_duplicates(inplace=True)

# ---------------------------------------------------
# BƯỚC 7: LƯU CÁC DỮ LIỆU ĐÃ LÀM SẠCH
# ---------------------------------------------------
sales.to_csv("sales_clean.csv", index=False)
inventory.to_csv("inventory_clean.csv", index=False)
weather.to_csv("weather_clean.csv", index=False)
marketing.to_csv("marketing_clean.csv", index=False)

# ---------------------------------------------------
# BƯỚC 8: GỘP DỮ LIỆU (MERGING)
# ---------------------------------------------------

# Gộp dữ liệu sales với weather theo cột Date
merged = pd.merge(sales, weather, on="Date", how="left")

# Gộp thêm dữ liệu inventory theo ProductID và StoreID
merged = pd.merge(merged, inventory, on=["ProductID", "StoreID"], how="left")

# ---------------------------------------------------
# BƯỚC 9: THÊM CỘT CHIẾN DỊCH ĐANG HOẠT ĐỘNG (MARKETING)
# ---------------------------------------------------

def is_campaign_active(row, campaign_df):
    # Kiểm tra xem vào ngày đó, sản phẩm có nằm trong chiến dịch nào không
    active = campaign_df[
        (campaign_df['ProductID'] == row['ProductID']) &
        (campaign_df['StartDate'] <= row['Date']) &
        (campaign_df['EndDate'] >= row['Date'])
    ]
    return 1 if not active.empty else 0

# Áp dụng cho từng dòng
merged['CampaignActive'] = merged.apply(lambda row: is_campaign_active(row, marketing), axis=1)

# Lưu bản dataset đã gộp nhưng chưa thêm đặc trưng
merged.to_csv("final_dataset.csv", index=False)

# ---------------------------------------------------
# BƯỚC 10: TẠO THÊM CÁC ĐẶC TRƯNG (FEATURES)
# ---------------------------------------------------

# Tên ngày trong tuần (Monday, Tuesday, ...)
merged['DayOfWeek'] = merged['Date'].dt.day_name()

# Tháng
merged['Month'] = merged['Date'].dt.month

# Có phải cuối tuần không (Saturday = 5, Sunday = 6)
merged['IsWeekend'] = merged['Date'].dt.dayofweek >= 5

# Cờ "Nhu cầu cao" nếu UnitsSold > phân vị 75%
threshold = merged['UnitsSold'].quantile(0.75)
merged['HighDemand'] = merged['UnitsSold'] > threshold

# Phân loại nhiệt độ
def temp_category(temp):
    if temp < 20:
        return 'Cold'
    elif temp <= 30:
        return 'Moderate'
    else:
        return 'Hot'

merged['TempCategory'] = merged['Temperature'].apply(temp_category)

# Đo lường tác động của marketing: doanh số khi có chiến dịch
merged['PromoEffect'] = merged['CampaignActive'] * merged['UnitsSold']

# ---------------------------------------------------
# BƯỚC 11: LƯU FILE CUỐI CÙNG ĐÃ XỬ LÝ VÀ CÓ FEATURE
# ---------------------------------------------------
merged.to_csv("final_dataset_with_features.csv", index=False)

# ---------------------------------------------------
# BƯỚC 12: IN MỘT VÀI DÒNG ĐỂ KIỂM TRA
# ---------------------------------------------------
print(sales.head())
print(weather.head())
