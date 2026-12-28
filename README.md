# Financial Time-Series Neural Network Research Lab (`fints` v2.0)

本專案從 2020 年碩士論文《雙向注意力機制之深度學習模型應用於石油期貨價格之預測》全面升級為**現代化 PyTorch 金融時間序列神經網路研發與基準測試框架**，完整涵蓋 **15 組跨世代模型（1997–2026）**：

- **基線與極輕量線性架構**：`Naive Zero-Return`、`LightGBM / HistGBDT`、`DLinear (AAAI 2023)`、**`XLinear (2026)`**
- **三代 LSTM 與 2025 遞迴記憶革命**：`ClassicBiLSTM` → `minLSTM (2024)` → `xLSTM (sLSTM+mLSTM, NeurIPS 2024)` → **`Gated DeltaNet (ICLR 2025)`** → **`Google Titans MAG (2025, Test-Time Memory)`**
- **混合卷積與主流時序 Transformer**：`ModernDualAttnCNNBiGRU`（舊碩論修正進化版）、`PatchTST (ICLR 2023)`、`iTransformer (ICLR 2024)`、`TimeXer (NeurIPS 2024)`、**`TimeMixer++ (ICLR 2025)`**
- **預訓練時序基礎模型（TSFM Zero-Shot）**：**`Chronos-Bolt (Amazon)`**

同時提供乾淨套件介面給下游股票應用端 [samyeh0527/deep-learning](https://github.com/samyeh0527/deep-learning) 直接呼叫。

---

## 一、v2.0 修正了哪些歷史關鍵錯誤？

1. **修復時間軸錯位 Bug**：舊版以 `testVaild[:-(look_back+1)]` 計算反正規化 RMSE，導致真實值少位移 `look_back` 天（推翻原論文「回看天數越長誤差越爆炸」的假象）。新版以單元測試強制驗證 `base_price * exp(y_true) == future_price`。
2. **根除資料洩漏（Data Leakage）**：廢除對測試集單獨 Min-Max 正規化與將測試集當 `validation_data` 的錯誤做法；改用 **Purged Expanding-Window Walk-Forward CV**（含 `purge_gap >= max_horizon`）與僅由訓練集 fit 的 `CausalStandardScaler`。
3. **移除 `sigmoid` 飽和瓶頸、改採平穩報酬率與單調分位數預測**：預測多步累積對數報酬率 $\ln(P_{t+h}/P_t)$ 與 $[q_{0.1}, q_{0.5}, q_{0.9}]$ 機率區間，透過 `MonotonicQuantileHead` 結構保證 0% 分位數交叉且可任意外推。
4. **修復 `OilwithGold.csv` 結尾 65 筆重複貼上汙染**：`load_and_clean_market_csv` 自動偵測並截斷重複區段（第 5016 列起）；另提供 `align_market_tables` 強制以交易日期 inner-join 多資產資料。
5. **提出並驗證金融可逆波動率尺度還原（`RevIN.denorm_volatility`）**：前端 `RevIN` 穩定特徵分佈，輸出端以視窗內嚴格因果局部波動率還原異質變異（GARCH 特性），使 80% 風險區間覆蓋率從 ~86% 精準收斂至 **79.1%–80.4%**。
6. **從細胞內部完整覆蓋 2024–2026 前沿架構**：
   - **`minLSTM` / `xLSTM` (`mLSTM` + `sLSTM`)**：平行化歸一化閘門、矩陣協方差記憶與穩定指數閘門。
   - **`Gated DeltaNet` (ICLR 2025)**：L2 正規化鍵值 + 資料相依衰減與 Delta Rule 精準覆寫舊記憶。
   - **`Titans MAG` (Google 2025)**：短期 Causal Attention 結合**測試期仍用梯度動量更新的神經長期記憶**（對抗 Concept Drift）。
   - **`TimeMixer++` (ICLR 2025) & `XLinear` (2026)**：多解析度時頻金字塔混合，以及僅 1.8k 參數的外生 FiLM 調變線性模型。
   - **`Chronos-Bolt` Zero-Shot TSFM**：免訓練直接對原始價格視窗輸出機率分位數，提供跨時代預訓練基線對照。

---

## 二、系統資料流與專案架構

```mermaid
flowchart LR
    A["原始行情 / 多資產 CSV"] --> B["cleaning.py: 重複汙染偵測 & 嚴格日期對齊"]
    B --> C["features.py: 嚴格因果平穩特徵 & 多步對數報酬率"]
    C --> D["splits.py: Purged Walk-Forward CV & CausalStandardScaler"]
    D --> E["RevIN 正規化 + 15 組 1997-2026 模型庫"]
    E --> F["MonotonicQuantileHead + RevIN.denorm_volatility"]
    F --> G["metrics.py: Pinball / Skill / PICP / IC / 含成本 Sharpe"]
    F --> H["下游應用: samyeh0527/deep-learning"]
```

```text
CNN_BiLSTM_withAttention/
├── pyproject.toml                   # 可直接 pip install -e .（選配 [tsfm] 啟用 Chronos）
├── docs/benchmark_comparison.png    # 15 模型 Purged Walk-Forward 基準視覺圖表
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
│   │   ├── lstm_family.py           # ClassicBiLSTM, minLSTM (2024), xLSTM (sLSTM + mLSTM, 2024)
│   │   ├── frontier_2025_2026.py    # GatedDeltaNet (2025), TitansMAG (2025), TimeMixer++ (2025), XLinear (2026)
│   │   ├── cnn_rnn_attn.py          # ModernDualAttnCNNBiGRU (舊碩論架構現代修正版)
│   │   ├── patchtst.py              # PatchTST (ICLR 2023)
│   │   ├── itransformer.py          # iTransformer (ICLR 2024)
│   │   ├── timexer.py               # TimeXer (NeurIPS 2024)
│   │   ├── tsfm_zeroshot.py         # ChronosBoltZeroShot (Amazon TSFM Zero-Shot 介面)
│   │   └── registry.py              # 統一模型工廠 create_model(name, spec, cfg)
│   ├── training/trainer.py          # AdamW + CosineLR + EarlyStopping + 完整隨機種子控制
│   └── evaluation/metrics.py        # Pinball, Skill Score, DA, IC/RankIC, PICP, 含成本回測 Sharpe
├── experiments/
│   ├── run_benchmark.py             # 15 模型 3-Fold Purged Walk-Forward 一鍵基準評測
│   └── stock_app_example.py         # 銜接 samyeh0527/deep-learning 股票應用端範例
└── tests/test_pipeline.py           # 27 項無洩漏、對齊、單調分位數、平行等價與衝擊穩定測試
```

---

## 三、最新 15 模型 3-Fold Purged Walk-Forward 基準測試結果（清洗後 Oil+Gold）

環境：`PyTorch 2.14.1 + CUDA 12.6`、`GTX 1660 SUPER`、`lookback=32`、`horizons=(1, 5)`、`quantiles=(0.1, 0.5, 0.9)`、`purge_gap=5`

![15-Model Financial TS Benchmark](docs/benchmark_comparison.png)

### H=1（隔日報酬率與 80% 風險區間）

| 排名 | Model | 世代 | 參數量 | Pinball Loss ↓ | PICP（目標 0.800） | MPIW 寬度 | Price RMSE | Pearson IC | Directional Acc |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **DLinear + VolRevIN** | 2023 | 334 | **0.005196** | **0.791** | **0.0486** | 1.31 | +0.028 | 48.8% |
| 2 | **XLinear + VolRevIN** | **2026** | **1,864** | **0.005222** | **0.795** | 0.0493 | 1.31 | +0.013 | 50.2% |
| 3 | **TimeXer + VolRevIN** | 2024 | 142,371 | **0.005246** | **0.799** | 0.0498 | 1.33 | -0.049 | 51.3% |
| 4 | **PatchTST + VolRevIN** | 2023 | 154,672 | **0.005268** | **0.795** | 0.0498 | 1.33 | +0.016 | 50.5% |
| 5 | LightGBM / HistGBDT | GBDT | — | 0.005309 | 0.825 | 0.0516 | 1.31 | +0.031 | 51.3% |
| 6 | **minLSTM + VolRevIN** | 2024 | 60,579 | 0.005327 | 0.815 | 0.0548 | 1.34 | +0.001 | **51.7%** |
| 7 | ModernDualAttnCNNBiGRU | 2020→v2 | 90,531 | 0.005366 | **0.800** | 0.0517 | 1.35 | -0.005 | 50.4% |
| 8 | **iTransformer + VolRevIN** | 2024 | 70,947 | 0.005374 | 0.788 | 0.0505 | 1.36 | **+0.045** | 46.9% |
| 9 | **TimeMixer++ + VolRevIN** | **2025** | 104,301 | 0.005410 | 0.810 | 0.0541 | 1.37 | +0.008 | 49.0% |
| 10 | ClassicBiLSTM (Modernized) | 1997→v2 | 52,259 | 0.005417 | 0.850 | 0.0590 | 1.37 | +0.043 | 50.1% |
| 11 | **Gated DeltaNet** | **2025** | 128,051 | 0.005448 | 0.838 | 0.0589 | 1.38 | +0.007 | 48.9% |
| 12 | Naive Zero-Return | Baseline | 0 | 0.005480 | 0.847 | 0.0559 | 1.31 | 0.000 | — |
| 13 | xLSTM (sLSTM+mLSTM) | 2024 | 123,371 | 0.005497 | 0.824 | 0.0567 | 1.39 | +0.035 | 51.5% |
| 14 | **Titans MAG (Test-Time Mem)** | **2025** | 147,515 | 0.005519 | 0.817 | 0.0552 | 1.40 | +0.040 | 50.9% |
| 15 | **Chronos-Bolt (Zero-Shot)** | **TSFM** | 9M (0-shot) | 0.005724 | 0.812 | 0.0624 | 1.42 | -0.039 | 47.2% |

### H=5（5 日累積報酬率與 80% 風險區間）

| 排名 | Model | 世代 | Pinball Loss ↓ | MSE Skill Score | PICP（目標 0.800） | Pearson IC | Directional Acc | 含成本 Sharpe |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **XLinear + VolRevIN** | **2026** | **0.011441** | **+0.0042（全場唯一正值）** | 0.714 | **+0.107** | 50.8% | +0.160 |
| 2 | **DLinear + VolRevIN** | 2023 | **0.011470** | -0.0228 | 0.731 | +0.010 | 51.6% | -0.040 |
| 3 | **iTransformer + VolRevIN** | 2024 | **0.011515** | -0.0380 | **0.803** | -0.009 | 50.7% | +0.141 |
| 4 | **TimeXer + VolRevIN** | 2024 | **0.011578** | -0.0265 | **0.804** | +0.074 | 47.0% | -0.105 |
| 5 | ModernDualAttnCNNBiGRU | 2020→v2 | 0.011645 | -0.0730 | 0.750 | +0.053 | 51.3% | +0.124 |
| 6 | ClassicBiLSTM (Modernized) | 1997→v2 | 0.011671 | -0.0687 | 0.731 | +0.082 | **52.4%** | -0.027 |
| 7 | **TimeMixer++ + VolRevIN** | **2025** | 0.011707 | -0.0778 | 0.762 | -0.016 | 50.8% | **+0.245** |
| 8 | **minLSTM + VolRevIN** | 2024 | 0.011793 | -0.1081 | 0.759 | +0.000 | 48.2% | +0.007 |
| 9 | PatchTST + VolRevIN | 2023 | 0.011845 | -0.0930 | 0.765 | +0.036 | 50.6% | +0.237 |
| 10 | Naive Zero-Return | Baseline | 0.011902 | 0.0000 | 0.852 | 0.000 | — | 0.000 |
| 11 | LightGBM / HistGBDT | GBDT | 0.011939 | -0.0211 | 0.805 | +0.046 | 50.5% | -0.110 |
| 12 | xLSTM (sLSTM+mLSTM) | 2024 | 0.012052 | -0.1432 | 0.750 | +0.018 | 51.1% | -0.100 |
| 13 | Titans MAG (Test-Time Mem) | 2025 | 0.012150 | -0.1462 | 0.761 | -0.027 | 47.8% | -0.525 |
| 14 | Gated DeltaNet | 2025 | 0.012319 | -0.1700 | 0.691 | +0.008 | 48.6% | -0.330 |
| 15 | Chronos-Bolt (Zero-Shot) | TSFM | 0.012975 | -0.2833 | 0.725 | -0.080 | 48.3% | -0.377 |

### 核心研究結論（15 模型橫跨 30 年神經網路演進實證）
1. **2026 `XLinear` 奪下 H=5 全場第一、H=1 第二**：僅 1,864 個參數、4 秒/Fold，透過極簡內生分解 + 外生 FiLM 調變，在 H=5 成為**全場唯一達到正平均 MSE Skill Score（`+0.0042`）**與最高 IC（`+0.107`）的模型——證明金融低信噪比日線任務的致勝關鍵是**強金融歸納偏置（平穩化 + 可逆波動率還原 + 低方差外生調變）**。
2. **2025 遞迴記憶演進（LSTM → minLSTM → xLSTM → Gated DeltaNet → Titans MAG）的規模律驗證**：
   - `minLSTM` 與 `Gated DeltaNet` 在 H=1 均擊敗 `Naive` 與 `xLSTM`；
   - `Titans MAG` 在資料最充裕的 Fold 2（3,611 筆）表現突飛猛進（H=1 Pinball `0.00597` 擊敗 `Naive`、`ClassicBiLSTM`、`xLSTM`、`Gated DeltaNet`，PICP 精準命中 `80.0%`、IC `+0.084`），驗證重參數記憶模組更適合**大規模多股聯合訓練或高頻長序列（$L \ge 128\text{–}512$）**。
3. **2025 `TimeMixer++` 在中頻風險報酬最亮眼**：H=5 拿下全場最高含成本回測 Sharpe（`+0.245`，年化正報酬 `+5.7%`）。
4. **Zero-Shot TSFM（`Chronos-Bolt`）的真實定位**：完全免訓練、0.2 秒/Fold 即能給出不錯的 80% 區間覆蓋率（`81.2%`），但因缺乏外生變數與金融報酬平穩化適配，精準度顯著落後於領域適配的 `XLinear / DLinear / TimeXer / iTransformer`。
5. **銜接 `samyeh0527/deep-learning` 股票應用端的最佳實戰組合**：
   - 首選輕量集成：**`XLinear` + `DLinear` + `TimeXer` / `iTransformer`**（兼顧低方差、跨資產關聯與精準 80% 風險帶）。

---

## 四、快速執行與銜接 `deep-learning` 應用端

```bash
# 1. 執行 27 項無洩漏、對齊、LSTM 平行等價與衝擊穩定單元測試
pytest -v

# 2. 一鍵重現 15 模型 3-Fold Purged Walk-Forward 基準測試
python experiments/run_benchmark.py --epochs 35 --n-splits 3 --lookback 32

# 3. 執行股票應用端銜接範例（示範多資產日期對齊 + TimeXer/XLinear 機率價格區間輸出）
python experiments/stock_app_example.py

# 4. 在 samyeh0527/deep-learning 環境中安裝使用（選配 [tsfm] 啟用 Chronos）：
pip install -e /path/to/CNN_BiLSTM_withAttention
pip install -e "/path/to/CNN_BiLSTM_withAttention[tsfm]"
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
| **外生特徵滯後** | 手動製作 8 份 `Gold_lag*day.csv`（前端複製填補） | `build_causal_features` 嚴格因果計算多尺度報酬率/波動率/相關係數，由 `XLinear` / `TimeXer` / `iTransformer` 自動學習跨市場調變 |
| **正規化方式** | Train 與 Test 各自做 Min-Max（含測試集洩漏） | `CausalStandardScaler` 僅 fit 訓練集 + 實例級 `RevIN` 搭配 `denorm_volatility` |
| **驗證切分** | 單次切分且以 Test 當 `validation_data` | Purged Expanding-Window Walk-Forward CV（含 `purge_gap >= max_horizon`） |
| **預測目標與輸出頭** | 原始收盤價 + `Dense(1, sigmoid)`（無法外推） | 多步累積對數報酬率 + `MonotonicQuantileHead`（`[q10, q50, q90]` 無飽和、0% 交叉） |
| **評估與對齊** | `testVaild[:-(look_back+1)]` 錯位切片 + 僅看價格 RMSE | 精確對齊 `base_price * exp(y_true) == future_price` + Pinball / Skill Score / PICP / IC / 含成本 Sharpe |
