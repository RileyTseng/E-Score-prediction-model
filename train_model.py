import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. 讀取資料 (改回原本的 0~1 檔案)
csv_name = '合併結果_含資產與強度_保留缺失值.csv'
long_csv_name = '合併結果_含資產與強度_保留缺失值.xlsx - 合併結果_含資產與強度_保留缺失值.csv'
target_csv = csv_name if os.path.exists(csv_name) else long_csv_name

try:
    df = pd.read_csv(target_csv)
except FileNotFoundError:
    print(f"❌ 錯誤：找不到資料檔案！請確認資料夾內有 {csv_name}。")
    exit()

# 2. 定義 X 與 Y (原始檔案已經有這 5 個強度與數值欄位)
FEATURE_NAMES = ['water_consumption','carbon_emissions','total_assets','water_intensity','carbon_intensity']
X = df[FEATURE_NAMES]
y = df['E_score']

# 3. 切割訓練集與測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 預處理步驟 ---
# A. 處理缺失值 (使用訓練集平均值填補)
for col in X_train.columns:
    mean_val = X_train[col].mean()
    X_train[col] = X_train[col].fillna(mean_val)

# C. 特徵標準化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 建立模型
model = RandomForestRegressor(n_estimators=200, 
                              max_depth=10,
                              max_features='sqrt',
                              bootstrap=True,
                              min_samples_split=10, 
                              min_samples_leaf=3, 
                              random_state=42)
model.fit(X_train_scaled, y_train)

# 5. 進行預測與評估
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"模型均方誤差 (MSE): {mse:.2f}")
print(f"模型解釋力 (R-squared): {r2:.2f}")

# 6. 檢查特徵重要性
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\n特徵重要性排名:")
print(importance_df)

# ===================================================
# 7. 儲存模型大腦與轉換器
# ===================================================
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\n🎉 模型與轉換器已成功打包匯出為 rf_model.pkl 與 scaler.pkl！")