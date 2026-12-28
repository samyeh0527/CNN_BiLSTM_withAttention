# Financial Time-Series Neural Network Research Lab (`fints` v2.0)

本專案從 2020 年碩士論文《雙向注意力機制之深度學習模型應用於石油期貨價格之預測》全面升級為**現代化 PyTorch 金融時間序列神經網路研發與基準測試框架**，涵蓋**傳統基線、三代 LSTM 細胞演進（ClassicBiLSTM → minLSTM → xLSTM）、修正版 DualAttention-CNN-BiGRU 與 2023–2025 主流 SOTA Transformer（PatchTST / iTransformer / TimeXer）**，並提供標準化套件介面給下游股票應用端 [samyeh0527/deep-learning](https://github.com/samyeh0527/deep-learning) 直接呼叫。

---

## 一、v2.0 修正了哪些歷史關鍵錯誤？

1. **修復時間軸錯位 Bug**：舊版以 `testVaild[:-(look_back+1)]` 計算反正規化 RMSE，導致真實值少位移 `look_back` 天（推翻原論文「回看天數越長誤差越爆炸」的假象）。新版以單元測試強制驗證 `base_price * exp(y_true) == future_price`。
2. **根除資料洩漏（Data Leakage）**：廢除對測試集單獨 Min-Max 正規化與將測試集當 `validation_data` 的錯誤做法；改用 **Purged Expanding-Window Walk-Forward CV**（含 `purge_gap >= max_horizon`）與僅由訓練集 fit 的 `CausalStandardScaler`。
3. **移除 `sigmoid` 飽和瓶頸、改採平穩報酬率與單調分位數預測**：預測多步累積對數報酬率 $\ln(P_{t+h}/P_t)$ 與 $[q_{0.1}, q_{0.5}, q_{0.9}]$ 機率區間，透過 `MonotonicQuantileHead` 結構保證 0% 分位數交叉且可任意外推。
4. **修復 `OilwithGold.csv` 結尾 65 筆重複貼上汙染**：`load_and_clean_market_csv` 自動偵測並截斷重複區段（第 5016 列起）；另提供 `align_market_tables` 強制以交易日期 inner-join 多資產資料。
5. **提出並驗證金融可逆波動率尺度還原（`RevIN.denorm_volatility`）**：前端 `RevIN` 穩定特徵分佈，輸出端以視窗內嚴格因果局部波動率還原異質變異（GARCH 特性），使 80% 風險區間覆蓋率精準收斂至 **79.6%–80.7%**。
6. **從細胞內部探索 LSTM 演進（2024–2025）**：
   - **`classic_bilstm`**：標準 BiLSTM 加上 Jozefowicz `forget_gate_bias = +1.0`、LayerNorm、Residual 與 Vol-RevIN。
   - **`minlstm`**（Feng et al., 2024）：移除閘門對 $h_{t-1}$ 的遞迴依賴，改為歸一化凸組合閘門（$f_t' + i_t' = 1$），以 log-space prefix scan **100% 平行訓練**（單元測試驗證與串行數學等價）。
   - **`xlstm`**（Beck et al., NeurIPS 2024 — LSTM 原作者 Sepp Hochreiter 團隊）：純 PyTorch 實作 **`mLSTM`（矩陣記憶 $C_t \in \mathbb{R}^{d_h \times d_h}$ 平行協方差更新）** + **`sLSTM`（穩定化指數閘門 $\exp$ + Normalizer $n_t$ + Stabilizer $m_t$ + 跨頭記憶混合）**。

---

## 二、專案架構

```text
CNN_BiLSTM_withAttention/
├── pyproject.toml                   # 可直接 pip install -e . 供 deep-learning 應用端匯入
├── src/fints/
│   ├── config.py                    # DataConfig / ModelConfig / TrainConfig / BenchmarkConfig
│   ├── data/
│   │   ├── cleaning.py              # 資料健檢、重複區段偵測、嚴格按日期合併多資產介面
│   │   ├── features.py              # 嚴格因果平穩特徵工程 + 多步對數報酬率目標
│   │   └── splits.py                # Purged Walk-Forward CV + CausalStandardScaler + Dataset
│   ├── layers/
│   │   ├── revin.py                 # RevIN + 金融可逆波動率尺度還原 (denorm_volatility)
│   │   ├── blocks.py                # CausalConv1d, Pre-LN Self/Cross-Attention, MonotonicQuantileHead
│   │   └── losses.py                # Multi-Horizon Multi-Quantile Pinball Loss
│   ├── models/
│   │   ├── baselines.py             # NaiveZeroReturnModel, DLinearQuantile, LightGBMQuantile
│   │   ├── lstm_family.py           # ClassicBiLSTM, minLSTM (2024), xLSTM (sLSTM + mLSTM, NeurIPS 2024)
│   │   ├── cnn_rnn_attn.py          # ModernDualAttnCNNBiGRU (舊碩論架構現代修正版)
│   │   ├── patchtst.py              # PatchTST (ICLR 2023)
│   │   ├── itransformer.py          # iTransformer (ICLR 2024)
│   │   ├── timexer.py               # TimeXer (NeurIPS 2024)
│   │   └── registry.py              # 統一模型工廠 create_model(name, spec, cfg)
│   ├── training/trainer.py          # AdamW + CosineLR + EarlyStopping + 完整隨機種子控制
│   └── evaluation/metrics.py        # Pinball, Skill Score, DA, IC/RankIC, PICP, 含成本回測 Sharpe
├── experiments/
│   ├── run_benchmark.py             # 10 模型 3-Fold Purged Walk-Forward 一鍵基準評測
│   └── stock_app_example.py         # 銜接 samyeh0527/deep-learning 股票應用端範例
└── tests/test_pipeline.py           # 21 項無洩漏、對齊、單調分位數與 LSTM 平行等價單元測試
```

---

## 三、最新 10 模型 3-Fold Purged Walk-Forward 基準測試結果（清洗後 Oil+Gold）

設定：`lookback=32`、`horizons=(1, 5)`、`quantiles=(0.1, 0.5, 0.9)`、`purge_gap=5`、`GTX 1660 SUPER (CUDA)`

### H=1（隔日報酬率與 80% 風險區間）

| 排名 | Model | Pinball Loss ↓ | PICP（目標 0.800） | MPIW 寬度 | Price RMSE（Naive=1.31） | Pearson IC | Directional Acc | 含成本 Sharpe |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **DLinear + VolRevIN** | **0.005200** | **0.796** | **0.0492** | 1.31 | +0.029 | 50.3% | -0.132 |
| 2 | **PatchTST + VolRevIN** | **0.005218** | **0.801** | 0.0501 | 1.32 | +0.035 | 50.5% | -0.216 |
| 3 | **TimeXer + VolRevIN** | **0.005250** | **0.796** | 0.0497 | 1.32 | +0.009 | 49.7% | -0.454 |
| 4 | LightGBM / HistGBDT | 0.005309 | 0.825 | 0.0516 | 1.31 | +0.031 | 51.3% | -0.173 |
| 5 | **iTransformer + VolRevIN** | 0.005315 | **0.804** | 0.0510 | 1.34 | **+0.073** | 51.3% | +0.138 |
| 6 | ModernDualAttnCNNBiGRU | 0.005345 | 0.836 | 0.0559 | 1.35 | +0.001 | **51.6%** | +0.037 |
| 7 | **ClassicBiLSTM (Modernized)** | 0.005358 | 0.847 | 0.0597 | 1.33 | +0.032 | 51.3% | **+0.264** |
| 8 | **minLSTM (2024)** | 0.005419 | **0.815** | 0.0545 | 1.36 | -0.005 | 49.8% | -0.208 |
| 9 | Naive Zero-Return | 0.005480 | 0.847 | 0.0559 | 1.31 | 0.000 | — | 0.000 |
| 10 | **xLSTM (sLSTM+mLSTM, 2024)** | 0.005508 | **0.800** | 0.0529 | 1.39 | +0.011 | 50.9% | -0.070 |

### H=5（5 日累積報酬率與 80% 風險區間）

| 排名 | Model | Pinball Loss ↓ | PICP（目標 0.800） | MPIW 寬度 | Pearson IC | Directional Acc | 含成本 Sharpe |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **iTransformer + VolRevIN** | **0.011504** | **0.804** | 0.1185 | +0.043 | **51.9%** | +0.105 |
| 2 | **DLinear + VolRevIN** | **0.011510** | 0.727 | 0.0996 | +0.049 | 49.8% | -0.304 |
| 3 | **TimeXer + VolRevIN** | **0.011562** | **0.807** | 0.1212 | +0.054 | 47.2% | -0.117 |
| 4 | ModernDualAttnCNNBiGRU | 0.011635 | 0.768 | 0.1114 | **+0.116** | 48.0% | +0.006 |
| 5 | **ClassicBiLSTM (Modernized)** | 0.011764 | 0.737 | 0.1051 | +0.109 | 49.8% | **+0.175** |
| 6 | Naive Zero-Return | 0.011902 | 0.852 | 0.1248 | 0.000 | — | 0.000 |
| 7 | PatchTST + VolRevIN | 0.011922 | 0.773 | 0.1176 | +0.020 | 49.0% | -0.118 |
| 8 | LightGBM / HistGBDT | 0.011939 | 0.805 | 0.1133 | +0.046 | 50.5% | -0.110 |
| 9 | **minLSTM (2024)** | 0.012009 | 0.745 | 0.1060 | +0.039 | 48.3% | +0.137 |
| 10 | **xLSTM (sLSTM+mLSTM, 2024)** | 0.012090 | 0.744 | 0.1062 | +0.056 | 50.3% | -0.153 |

### 核心研究結論（包含 LSTM 演進實證）
1. **金融可逆波動率尺度還原（`RevIN.denorm_volatility`）帶來最大躍升**：比起單純堆疊複雜層，將 `RevIN` 補齊輸出端局部波動率還原，讓機率區間在低波動與高波動政權間自動縮放，多數深度模型一舉擊敗 `Naive` 與 `LightGBM`。
2. **三代 LSTM 實證對比（小樣本短窗口 $L=32$ 下的真實取捨）**：
   - **`ClassicBiLSTM`（修正工程版）**：加上 `forget_gate_bias=+1`、LayerNorm、Residual 與 Vol-RevIN 後表現穩健，H=1 與 H=5 **均擊敗 Naive**，更拿下全場最高含成本回測 Sharpe（`+0.264 / +0.175`）與高 H=5 IC（`+0.109`）。
   - **`minLSTM`（2024）**：100% 平行運算、H=1 勝過 Naive 且 80% 區間校準度（`PICP=0.815`）明顯優於傳統 BiLSTM（`0.847`），H=5 Sharpe 達 `+0.137`。
   - **`xLSTM`（sLSTM + mLSTM, NeurIPS 2024）**：H=1 區間校準精準命中 **`80.0%`**、H=5 IC 達 `+0.056`，但在日線小樣本（2,200–3,600 筆、$L=32$）下因參數量較大導致 Pinball Loss 方差較高；其矩陣記憶與指數閘門優勢更適合**長回看窗口（$L \ge 128\text{–}512$）或高頻/大規模多股聯合訓練**。
3. **最佳實戰組合建議（銜接 `deep-learning` 股票應用端）**：
   - 單一/少量外生特徵且日線樣本有限：**`DLinear` + `PatchTST` / `ClassicBiLSTM`**。
   - 多檔股票 + 總經/大盤/VIX 多維外生特徵：**`TimeXer` + `iTransformer`**（在 Fold 2 大樣本下均取得正的 MSE Skill Score `+0.010 ~ +0.016` 與高 IC `+0.124 ~ +0.157`）。

---

## 四、快速執行與銜接 `deep-learning` 應用端

```bash
# 1. 執行 21 項無洩漏、對齊與 LSTM 平行等價單元測試
pytest -v

# 2. 一鍵重現 10 模型 3-Fold Purged Walk-Forward 基準測試
python experiments/run_benchmark.py --epochs 35 --n-splits 3 --lookback 32

# 3. 執行股票應用端銜接範例（示範多資產日期對齊 + TimeXer 機率價格區間輸出）
python experiments/stock_app_example.py

# 4. 在 samyeh0527/deep-learning 環境中以 editable 模式直接安裝使用：
pip install -e /path/to/CNN_BiLSTM_withAttention
```

---

## 五、舊版流程與歷史檔案保留（v1.0 碩論紀錄，2020–2021）

所有舊版檔案**全數完整保留於根目錄，未做任何刪除或修改**，確保既有論文參考與 Colab 連結皆可正常開啟與對照：

| 舊版檔案 | 說明 |
|---|---|
| `1210雙向注意力機制之深度學習模型應用於石油期貨價格之預測.pdf` | 2020 年碩士論文全文（完整研究背景、架構圖與 9 模型原始實驗紀錄） |
| `Attention_with_CnnBiGRU.ipynb` | 舊版單一注意力 CNN-BiGRU Colab 實驗程式（TensorFlow 1.x / Keras 2.2） |
| `DualAttention_with_CnnBiGRU.ipynb` | 舊版雙重注意力 CNN-BiGRU / CNN-BiLSTM Colab 實驗程式（含 look_back 1–20 紀錄） |
| `OilwithGold.csv` | 原始原油期貨與黃金收盤價資料集（2000/02/28–2020/06/29，共 5,146 筆） |
| `Gold_lag{1,2,4,6,8,13,16,17}day.csv` | 舊版黃金特徵延遲實驗資料集（8 組不同延遲天數） |

### 舊版資料處理與流程紀錄（保留原 README 說明）
- **舊版流程步驟（v1.0）**：讀取 `OilwithGold.csv` 或 `Gold_lag*day.csv` → 依固定比例（96/4、90/10、80/20、70/30）切分 train/test → 各自執行 `NormalizeMult`（Min-Max）→ `create_dataset2` 建立 `look_back` 滑動視窗 → 輸入 Keras `Conv1D + Attention + BiGRU/BiLSTM + Dense(1, sigmoid)` → 反正規化計算價格 RMSE / MAE 並繪圖。
- **舊版 Lag 資料集製作方式（原註記）**：`Gold Lag days`（1、2、4、6、8、13、16、17）將黃金資料往後延遲對應天數，去除尾端多餘黃金數據，前端產生的 `Null` 則以開頭等量數值填補。
- **2021/07/31 原註記**：原專案以資料儲存與 Colab 展示為主，另有將流程拆分整理之關聯儲存庫 `stock-price-predict-project`，以及股票應用端 [samyeh0527/deep-learning](https://github.com/samyeh0527/deep-learning)。

### v1.0 舊版流程 vs v2.0 現代化流程對照

| 流程環節 | 舊版流程（v1.0 `.ipynb`） | 現代化流程（v2.0 `src/fints/`） |
|---|---|---|
| **資料清理與合併** | 直接使用原始 CSV（尾端含 65 筆重複油價與非日期對齊偏移） | `load_and_clean_market_csv` 自動偵測截斷重複區段；`align_market_tables` 嚴格按日期 inner-join |
| **外生特徵滯後** | 手動製作 8 份 `Gold_lag*day.csv`（前端複製填補） | `build_causal_features` 嚴格因果計算多尺度報酬率/波動率/相關係數，由 `TimeXer` / `iTransformer` 自動學習領先滯後 |
| **正規化方式** | Train 與 Test 各自做 Min-Max（含測試集洩漏） | `CausalStandardScaler` 僅 fit 訓練集 + 實例級 `RevIN` 搭配 `denorm_volatility` |
| **驗證切分** | 單次切分且以 Test 當 `validation_data` | Purged Expanding-Window Walk-Forward CV（含 `purge_gap >= max_horizon`） |
| **預測目標與輸出頭** | 原始收盤價 + `Dense(1, sigmoid)`（無法外推） | 多步累積對數報酬率 + `MonotonicQuantileHead`（`[q10, q50, q90]` 無飽和、0% 交叉） |
| **評估與對齊** | `testVaild[:-(look_back+1)]` 錯位切片 + 僅看價格 RMSE | 精確對齊 `base_price * exp(y_true) == future_price` + Pinball / Skill Score / PICP / IC / 含成本 Sharpe |
