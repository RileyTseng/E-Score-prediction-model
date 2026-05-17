import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

# 1. 網頁基本配置
st.set_page_config(page_title="E_score 智能預測系統", page_icon="🌱", layout="wide")

st.title("🌱 環境得分 (E_score) 智能預測系統")
st.markdown("本網頁已成功連接 `rf.py` 訓練完成之隨機森林模型，填入數據即可進行即時預測。")
st.write("---")

FEATURE_NAMES = ['water_consumption', 'carbon_emissions', 'total_assets', 'water_intensity', 'carbon_intensity']

# ========================================================
# 核心機制：載入已訓練完成的模型與轉換器 (免去重複訓練時間)
# ========================================================
@st.cache_resource
def load_trained_brain():
    model_path = 'rf_model.pkl'
    scaler_path = 'scaler.pkl'
    csv_path = '合併結果_平均值填補.csv'
    long_csv_path = '合併結果_平均值填補.xlsx - 合併結果_平均值填補.csv'
    
    # 檢查 pkl 檔是否存在
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("❌ 找不到 `rf_model.pkl` 或 `scaler.pkl`！請先去終端機執行 `python rf.py` 生成模型檔案。")
        st.stop()
        
    # 載入模型大腦與轉換器
    with open(model_path, 'rb') as f:
        loaded_model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        loaded_scaler = pickle.load(f)
        
    # 讀取 CSV 僅為了拿 data_stats 顯示在前端當範圍參考
    target_csv = csv_path if os.path.exists(csv_path) else long_csv_path
    try:
        df = pd.read_csv(target_csv)
        # 後台幫忙算一下強度以便對齊特徵
        df['water_intensity'] = df['water_consumption'] / df['total_assets']
        df['carbon_intensity'] = df['carbon_emissions'] / df['total_assets']
        data_stats = df[FEATURE_NAMES].describe().loc[['mean', 'min', 'max']]
    except Exception:
        data_stats = None
        
    return loaded_model, loaded_scaler, data_stats

# 初始化網頁大腦
model, scaler, data_stats = load_trained_brain()


# ========================================================
# 2. 側邊欄：使用者數據輸入介面
# ========================================================
st.sidebar.header("📝 輸入企業真實數據")
st.sidebar.write("請輸入真實的業務指標，系統會自動幫您換算強度：")

water_consumption = st.sidebar.number_input(
    "真實用水量 [單位: 公噸]", 
    min_value=0.0, max_value=10000000.0, value=76952.0, step=1000.0
)

carbon_emissions = st.sidebar.number_input(
    "真實碳排放量 [單位: 公噸 CO2e]", 
    min_value=0.0, max_value=500000.0, value=12462.0, step=100.0
)

total_assets = st.sidebar.number_input(
    "真實總資產 [單位: 新台幣元]", 
    min_value=1.0, max_value=100000000.0, value=3813518.0, step=10000.0
)

# 💡 安全機制：自動衍生強度特徵
computed_water_intensity = water_consumption / total_assets
computed_carbon_intensity = carbon_emissions / total_assets

# 打包成 DataFrame，準備送入模型
input_df = pd.DataFrame([{
    'water_consumption': water_consumption,
    'carbon_emissions': carbon_emissions,
    'total_assets': total_assets,
    'water_intensity': computed_water_intensity,
    'carbon_intensity': computed_carbon_intensity
}])

st.sidebar.write("---")
st.sidebar.subheader("⚙️ 後台即時計算之強度")
st.sidebar.json({
    '自動計算 - 用水強度': f"{computed_water_intensity:.6f}",
    '自動計算 - 碳排強度': f"{computed_carbon_intensity:.6f}"
})

if data_stats is not None:
    st.sidebar.subheader("📊 資料庫真實數值範圍參考")
    st.sidebar.dataframe(data_stats)


# ========================================================
# 3. 主要區塊 layout
# ========================================================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🔮 即時預測結果")
    if st.button("開始計算 E_score", type="primary"):
        # 直接使用從 rf.py 載入進來的 scaler 與 model 做預測
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        st.success("✨ 計算成功！")
        st.metric(label="📊 預估之 E_score 結果", value=f"{prediction:.4f}")
    else:
        st.info("💡 提示：請點擊「開始計算 E_score」按鈕查看結果。")

with col2:
    st.subheader("📈 模型特徵重要性分析")
    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': FEATURE_NAMES,
        'Importance': importance
    }).sort_values(by='Importance', ascending=True)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(importance_df['Feature'], importance_df['Importance'], color='#2ca02c')
    ax.set_xlabel('Importance Weight')
    ax.set_title('Random Forest Feature Importance')
    plt.tight_layout()
    
    st.pyplot(fig)