# YOLOP 結構輕量化期末專題

專題目標是把 YOLOP 的模型參數減少超過 **50%**，並在固定的 500 張 BDD100K 驗證圖（`val500`）上，讓五項指標各自保留原版至少 **95%**。以原版 epoch 5 的 **7,940,846** 個參數為基準，減參目標為少於 **3,970,423** 個參數。

## 主要實驗結果

目前的 **P5 CSP 投影版**有 **3,950,318** 個參數，比原版少 **50.25%**。在 val500 上，五項指標有四項保留原版至少 95%。車道線 IoU 從第一版低秩模型的 **0.22181** 提升到 **0.23574**，距離 **0.24889** 的門檻還差 **0.01316**。

| val500 指標 | 同場原版 | 95% 門檻 | 第一版低秩 | P5 CSP 投影版（校正後） | 保留原版比例 |
|---|---:|---:|---:|---:|---:|
| 車輛 mAP@0.5 | 0.76467 | 0.72643 | 0.76069 | 0.76166 | 99.61% |
| 車輛 mAP@0.5:0.95 | 0.43758 | 0.41570 | 0.42330 | 0.41837 | 95.61% |
| 小車召回 | 54.05% | 51.35% | 53.30% | 54.32% | 100.49% |
| 可行駛區域 IoU | 0.84988 | 0.80739 | 0.83748 | 0.83791 | 98.59% |
| 車道線 IoU | 0.26199 | 0.24889 | 0.22181 | 0.23574 | **89.98%（未達標）** |

## 從原版到目前的輕量化模型

### 1. 固定原版與測量方式

以原版 YOLOP 架構在 2,000 張固定 BDD100K 圖片上微調五輪，得到 epoch 5 基準。偵測頭接收 P3、P4、P5，兩個分割分支分別輸出可行駛區域與車道線。第 16 層把上採樣後的特徵和第 4 層的高解析度特徵拼接，再送往偵測與分割。這條拼接路徑在兩代低秩模型都保留。參數量以載入 checkpoint 後的完整模型計數，精度則用相同的 val500、Conv–BN 融合和 FP16 評估。

### 2. 第一版低秩分解

早期嘗試剪除 CSP 內部通道、把第 25 和 34 層的 3×3 卷積各換成 Depthwise＋Pointwise，以及縮窄深層 SPP／CSP。第 25、34 層替換版降到 7.421M 參數，車道線 IoU 為 0.23328；深層剪枝版降到 7.144M，車道線 IoU 為 0.17830。整網 0.5× 通道縮窄把參數降到 1.996M，但蒸餾後的 mAP@0.5 只有 0.02666，車道線 IoU 為 0。接著採用原版 epoch 5 權重做低秩初始化，保留各層原有的輸入與輸出通道、步幅以及三個任務的輸出形狀。

把 12 個大卷積各拆成兩段線性卷積。原本的 `k×k` 卷積先輸出 `r` 個通道，接著用 `1×1` 卷積輸出原有通道數，中間沒有額外的激活函數。原本的 BatchNorm 和激活函數都接在第二段之後。卷積核的參數從 `k² × C_in × C_out` 降為 `k² × C_in × r + r × C_out`。`r` 是秩，也就是兩段之間的通道數。程式依各層降低秩所損失的權重能量分配預算，再用截斷 SVD 的等價特徵分解初始化。

| 區域 | 第一版低秩處理位置及秩 |
|---|---|
| 共用骨幹與特徵融合 | 第 5 層 32、第 7 層 64、`8.cv2` 282、`9.cv4` 64、`9.m.0.cv2` 32、第 10 層 32 |
| P5 偵測路徑 | 第 21 層 32、`23.cv1` 32、`23.cv4` 64、`23.m.0.cv2` 32 |
| 分割入口 | 可行駛區域第 25 層 16、車道線第 34 層 16 |

以固定原版作為教師，讓學生學習中間特徵與三個任務的預測，搭配修正後的分割 loss，在同一批 2,000 張圖上微調八輪。模型降至 **3,958,510** 個參數（減少 **50.15%**），640×384 為 12.53 GFLOPs。只校正既有車道線前景偏置，車道線 IoU 從 0.21670 變為 0.22181。另一組把第 34 層的秩由 16 加到 20，再單獨微調車道線四輪，IoU 為 0.20543。

### 3. 將參數預算從 P5 移給車道線

從第一版低秩模型**未校正偏置的第八輪權重**出發。第 21 至 23 層所在的 P5 路徑只送往第 24 層偵測頭，兩個分割分支在第 16 層分出。因此兩組實驗都從 P5 移除 **147,456** 個參數，將其中 **139,264** 個加回下列位置。

| 位置 | 秩的變化 | 參數變化 | 用途 |
|---|---:|---:|---|
| 共用第 5 層 | 32 → 48 | +22,528 | 增加形成後續融合特徵的容量 |
| 車道線入口第 34 層 | 16 → 64 | +116,736 | 增加車道線分支從第 16 層取用特徵的容量 |

擴秩時保留學生已有的因子，新增方向取自原版權重與學生重建卷積核的殘差。兩組差異在於 P5 減參位置。

| 配置 | P5 的改動 | 微調 | val500 mAP@0.5:0.95 | val500 車道線 IoU |
|---|---|---:|---:|---:|
| 壓縮 P5 3×3 路徑 | 第 21 層與 `23.m.0.cv2` 的秩 32 → 12，`23.cv1` 32 → 16，`23.cv4` 64 → 32 | 6 輪 | 0.38468 | 0.23049 |
| P5 CSP 投影版 | 保留第 21 層與 `23.m.0.cv2` 原有的低秩設定。把 1×1 的 `23.cv2`、`23.cv3` 由完整卷積分解為秩 64，並把 `23.cv4` 的秩從 64 降到 32 | 4 輪 | 0.41833 | 0.23022 |

投影版的三項 P5 改動分別減少 81,920、32,768 和 32,768 個參數。相對於第一版低秩模型，重分配後淨少 **8,192** 個參數，兩組都得到 **3,950,318** 個參數。投影版使用原版特徵和輸出蒸餾，另外比較車道線前景與背景的分數差。最後用 160 張訓練圖選擇車道線前景偏置，val500 的車道線 IoU 從 0.23022 提高到 0.23574。偏置校正使用既有參數，權重檔為 15.33 MiB，640×384 計算量為 13.40 GFLOPs。

[第一版的原始量測](results/low_rank_half_95/raw/) · [P5 重分配 CSV](results/p5_lane_rank_rebalance/comparison.csv) · [逐層秩、訓練和 val500 原始紀錄](results/p5_lane_rank_rebalance/raw/)

### 4. 重跑目前的 P5 投影版

下載 [原版 epoch 5](https://github.com/xianyummy/yolo_implement/releases/tag/yolop-baseline-v0.1) 及 [P5 投影版 Release](https://github.com/xianyummy/yolo_implement/releases/tag/yolop-p5-lane-v0.1) 的權重到 `release/`。Release 包含重分配前的未校正第八輪 `yolop-low-rank-e8.pth`，以及完成校正的 `yolop-p5-projection-lane-e4-calibrated.pth`。後者的 SHA256 為 `7980eda44aa7ff2782b2c317bc51f028b2c230ac91d15b38d37a96667c59f135`。

```powershell
# 從原版重訓第一版低秩模型時，可用產生的 epoch-8.pth 取代 Release 中的中繼權重
python scripts/train_baseline.py --cfg configs/low_rank.yaml --weights release/yolop_baseline_bdd2k_e5.pth --epochs 8 --corrected-seg-loss --distill-weight 0.75 --low-rank-budget 3960000 --out runs/low-rank-half-95/train
python scripts/rebalance_p5_lane.py --student release/yolop-low-rank-e8.pth --teacher release/yolop_baseline_bdd2k_e5.pth --p5-projections --out runs/p5-lane/init.pth
python scripts/train_baseline.py --weights runs/p5-lane/init.pth --teacher-weights release/yolop_baseline_bdd2k_e5.pth --epochs 4 --corrected-seg-loss --distill-weight 0.75 --warmup-iters 20 --out runs/p5-lane/train
python scripts/calibrate_lane_bias.py --weights runs/p5-lane/train/epoch-4.pth --out runs/p5-lane/calibrated.pth

# 載入已發布權重，量測參數並重跑 val500
python scripts/model_complexity.py --weights release/yolop-p5-projection-lane-e4-calibrated.pth
python scripts/train_baseline.py --weights release/yolop-p5-projection-lane-e4-calibrated.pth --eval-only --test-set val500 --fuse-conv-bn --half
python scripts/small_vehicle_recall.py --weights release/yolop-p5-projection-lane-e4-calibrated.pth --out runs/p5-lane/small-vehicle-recall.json
```

## 期末報告對照表

下表整理各實驗的參數量與固定 `val500` 精度，並列出已實測的 GFLOPs 和端到端延遲作為補充資料。

| 實驗 | 版本 | 推論設定 | 車輛 mAP@0.5 | 車輛 mAP@0.5:0.95 | 小車召回（命中／2,270） | 可行駛區域 IoU | 車道線 IoU | 參數（M） | GFLOPs（640×640） | 端到端延遲（ms） |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 精度基準 | 原版 epoch 5 | FP32 | 0.76499 | 0.43757 | 53.92%（1,224） | 0.84975 | 0.26155 | 7.941 | 30.82 | 22.45 |
| 精度基準 | 原版 epoch 5 | 融合 FP32 | 0.76490 | 0.43777 | 53.92%（1,224） | 0.84974 | 0.26154 | 7.941 | 30.82 | 19.22 |
| 精度基準 | 原版 epoch 5 | 融合 FP16 | 0.76498 | 0.43757 | 54.05%（1,227） | 0.84988 | 0.26200 | 7.941 | 30.82 | 17.65 |
| CSP 剪枝 | 原架構微調 3 輪 | FP32 | 0.76493 | 0.43753 | 54.05%（1,227） | 0.84984 | 0.26151 | 7.941 | 30.82 | 21.91 |
| CSP 剪枝 | CSP 內部通道 −12.5% | FP32 | 0.71499 | 0.36216 | 43.17%（980） | 0.82969 | 0.25102 | 7.533 | 29.58 | 21.99 |
| CSP 剪枝 | CSP 內部通道 −25% | FP32 | 0.63194 | 0.30592 | 32.03%（727） | 0.77368 | 0.22723 | 7.167 | 28.47 | 21.90 |
| DW＋PW | 第 25、34 層換成 DW＋PW | FP32 | 0.76503 | 0.43749 | 54.05%（1,227） | 0.83917 | 0.23328 | 7.421 | 24.17 | 21.87 |
| DW＋PW | 第 25、34 層換成 DW＋PW | 融合 FP32 | 0.76490 | 0.43752 | 54.10%（1,228） | 0.83918 | 0.23328 | 7.421 | 24.17 | 18.99 |
| 全網縮窄 | 0.5× 無蒸餾 | 融合 FP16 | 0.02316 | 0.00402 | 0.00%（0） | 0.00003 | 0.00000 | 1.996 | 7.95 | 16.38 |
| 全網縮窄 | 0.5× 有蒸餾 | 融合 FP16 | 0.02666 | 0.00485 | 0.00%（0） | 0.51316 | 0.00000 | 1.996 | 7.95 | 16.88 |
| 低秩分解 | 結構減參 50.15%，含車道線偏置校正 | 融合 FP16 | 0.76069 | 0.42330 | 53.30%（1,210） | 0.83748 | 0.22181 | 3.959 | 20.89 | — |
| P5 重分配 | 壓縮 P5 3×3 路徑 | 融合 FP16 | 0.74511 | 0.38468 | 54.45%（1,236） | 0.83946 | 0.23049 | 3.950 | 22.34 | — |
| P5 重分配 | P5 CSP 投影版，含車道線偏置校正 | 融合 FP16 | 0.76166 | 0.41837 | 54.32%（1,233） | 0.83791 | 0.23574 | 3.950 | 22.34 | — |
| 深層剪枝 | SPP＋CSP 剪枝（總參數 −10.03%） | 融合 FP16 | 0.74655 | 0.37150 | 51.81%（1,176） | 0.84203 | 0.17830 | 7.144 | 30.18 | 16.29 |
| P5 注意力 | 原架構對照 | 融合 FP16 | 0.76513 | 0.43739 | 54.05%（1,227） | 0.84998 | 0.26187 | 7.941 | 30.82 | 15.77 |
| P5 注意力 | P5 輕量注意力 | 融合 FP16 | 0.76539 | 0.43735 | 54.05%（1,227） | 0.84999 | 0.26187 | 8.020 | 30.88 | 16.26 |
| 可變形注意力 | 原架構對照（沿用 P5 對照權重） | 融合 FP16 | 0.76490 | 0.43740 | 54.05%（1,227） | 0.84998 | 0.26187 | 7.941 | 30.82 | 17.06 |
| 可變形注意力 | P3 從 P3／P4／P5 取樣 | 融合 FP16 | 0.76454 | 0.43689 | 54.10%（1,228） | 0.85002 | 0.26191 | 8.000 | 31.16 | 18.43 |
| 偵測頭比較 | 原 YOLOP Detect head | 融合 FP16 | 0.76541 | 0.43713 | 54.27%（1,232） | 0.84988 | 0.26200 | 7.941 | 30.82 | 15.68 |
| 偵測頭比較 | RT-DETR 風格單層 Decoder | 融合 FP16 | 0.48762 | 0.23769 | 52.56%（1,193） | 0.84988 | 0.26200 | 8.054 | 31.02 | 17.97 |

### 讀表方式

- 小車定義為原圖 GT 車框面積小於 1,024 px²。固定信心門檻 0.25，按信心順序做一對一配對，IoU ≥0.50。原 YOLOP 路徑使用 NMS（IoU 0.45），RT-DETR 風格 Decoder 用 query 分數篩選。早期版本以各自原有推論精度補測召回。
- 參數及 GFLOPs 採 checkpoint 架構量測，GFLOPs 一次乘加算兩次。PyTorch 計數器涵蓋支援的算子，取樣或部分 Transformer 算子的成本另反映在實測延遲。
- 端到端延遲使用 RTX 3060 Ti、640×640、batch 1，每輪暖機 30 次、計時 300 次，表中取三輪中位數的中位數，排除 JPEG 解碼。不同實驗場次只用同場對照判斷加速；原版未融合 FP32 在 CSP 場次重測為 22.45 ms，首次單輪驗證是 21.60 ms。
- `—` 表示該版本尚無同規格的端到端測速。
- 同一份原版 epoch 5 權重在其他場次也有重測。DW＋PW 的融合 FP32 對照為 19.17 ms；全網縮窄與深層剪枝的融合 FP16 對照分別為 17.62 與 16.59 ms。這些是相同模型的重複量測。

### 期末結論

- P5 CSP 投影版減少 50.25% 參數，五項指標有四項保留原版至少 95%。相同參數量下，壓縮 1×1 投影的 mAP@0.5:0.95 比壓縮 3×3 路徑高 0.03365（兩組校正前測量）。
- 極致壓縮的 0.5× 蒸餾版降至 1.996M 參數與 7.95 GFLOPs，可行駛區域 IoU 回升到 0.51316，但車輛偵測及車道線仍遠低於原版。
- P5 注意力的小車召回持平；多尺度可變形注意力只多命中 1 個小車框，端到端多 1.37 ms。RT-DETR 風格偵測頭的兩項分割精度維持，但兩種 mAP、小車召回與延遲均落後同場原偵測頭。

[下載完整比較 CSV](results/endterm_comparison/yolop-final-comparison.csv) · [原始精度、複雜度與逐輪測速 JSON](results/endterm_comparison/measurements.json)

## 比較基準與固定資料集

使用原版架構與固定的 BDD100K 子集建立比較基準。後續的結構輕量化實驗使用相同資料與驗證方式，比較實際參數量和各任務的精度。

**YOLOP 是什麼**：一個自駕車用的影像模型，輸入一張行車畫面，**一次**輸出三種結果：

```
          行車畫面（1280×720）
                  │
                YOLOP
     ┌────────────┼────────────┐
     ▼            ▼            ▼
  車輛框框    可以開的路面     車道線
 （物件偵測）（可行駛區域分割）（車道線分割）
```

**我們做了什麼**：
1. 從 BDD100K 行車資料集中，用固定的亂數種子（seed 42）抽出 **2000 張訓練圖**，以及兩組驗證圖：**500 張（主要用這組）**和其中的 **50 張（快速檢查用）**。清單存在 `splits/`，**每個人用的都是同一批圖**。
2. 拿作者訓練好的 YOLOP 權重，在這 2000 張圖上再訓練（微調）5 輪，得到新權重 `yolop_baseline_bdd2k_e5.pth`。
3. 用固定的驗證圖測量三個任務的準確度，並量測推論速度，數字都記錄在下面的[實測結果](#實測結果)。

**模型架構完全沒改**。這份 baseline 的價值不在於分數更高（分數和作者原版差不多），而是提供一套**固定、可重跑**的比較基準：同樣的資料、同樣的權重、同樣的量測腳本。

> ⚠️ 這是**小型子集 baseline**，請用在組內前後比較。500 張驗證集的數字已經和論文（10,000 張）很接近，
> 但仍不是完整驗證集；50 張驗證集的數字波動較大（同一份權重在 50 張和 500 張上，車道線 IoU 可以差到 0.01 以上），只適合用來快速確認流程沒壞。

### 你需要知道的 baseline 數字（以 500 張驗證集為準）

| 任務 | 指標 | baseline | 意思 |
|---|---|---|---|
| 車輛偵測 | mAP@0.5 | **0.765** | 框得準不準，越高越好（0–1） |
| 可行駛區域 | IoU | **0.850** | 預測的路面和真實路面重疊多少，越高越好 |
| 車道線 | IoU | **0.262** | 同上。車道線很細，所以分數本來就低，論文也是 0.262 |
| 模型大小 | 參數量 | **7.94 M** | 越少越好（剪枝的目標） |
| 計算量 | GFLOPs | **18.49**（640×384） | 越少越好 |
| 速度 | 端到端延遲 | **16.8 ms**（約 59 FPS） | RTX 4060 Ti、FP32、batch 1、640×640，越低越好 |

和論文逐項比較見[與論文對照](#與論文對照)：準確度幾乎都對得上。

---

## 你拿到之後要做什麼？（照著做就好）

整個流程大約 **30 分鐘**，大部分時間在下載。指令都在 PowerShell 裡、從專案資料夾執行。

| 步驟 | 做什麼 | 時間 |
|---|---|---|
| 0 | 確認環境：Windows、**NVIDIA 顯卡**、Python 3.11、Git | — |
| 1 | 下載本專案和原版 YOLOP 程式碼 | 1 分鐘 |
| 2 | 建立 Python 環境、安裝 PyTorch | 約 10 分鐘 |
| 3 | 下載標註，抓同一批圖（2000 訓練 + 500 驗證） | 約 5–10 分鐘 |
| 4 | 放好新權重，檢查檔案有沒有壞 | 1 分鐘 |
| 5 | 跑 val500 並比較兩種推論精度 | 約 2 分鐘 |

**資料夾要長這樣**（`yolop-original` 和這個專案放在同一層）：

```
某個資料夾/
├── yolop-original/     ← 步驟 1 下載的原版 YOLOP
└── yolop-baseline/     ← 這個專案（步驟 1 clone 下來的，在這裡執行所有指令）
```

**步驟 1：下載本專案和原版 YOLOP（固定版本）**

先在你想放專案的位置（例如 `D:\project`）打開 PowerShell，下載本專案。選取含融合 FP16 程式的 `yolop-fused-fp16` 分支。
```powershell
git clone -b yolop-fused-fp16 https://github.com/xianyummy/yolo_implement.git yolop-baseline
cd yolop-baseline
```
接著在專案資料夾裡下載原版 YOLOP，它會放在專案旁邊：
```powershell
git clone https://github.com/hustvl/YOLOP ..\yolop-original
git -C ..\yolop-original checkout 8d8f68df318c71f01d6f813c024df646c7d1978f
```

**步驟 2：建立環境**
```powershell
py -3.11 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements-cuda.txt gdown
.\.venv-cuda\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
最後一行要印出 `True` 和你的顯卡名稱。

**步驟 3：下載標註，建立同一批資料**
```powershell
.\.venv-cuda\Scripts\python.exe -m gdown 1Ge-R8NTxG1eqd4zbryFo-1Uonuh0Nxyl -O data\raw\det_annotations.zip
.\.venv-cuda\Scripts\python.exe -m gdown 1xy_DhUZRHR8yrZG3OwTQAHhYTnXn7URv -O data\raw\da_seg_annotations.zip
.\.venv-cuda\Scripts\python.exe -m gdown 1lDNTPIQj_YLNZVkksKM25CvCHuquJ8AP -O data\raw\ll_seg_annotations.zip
.\.venv-cuda\Scripts\python.exe scripts\prepare_subset.py
```
最後會印出 `done -> ...\data\bdd_subset`。圖片只會抓需要的 2500 張（2000 + 500，約 250 MB），不用下載整包 5 GB。
`data\bdd_subset\images\` 底下會有 `train`（2000）、`val`（50）、`val500`（500）三個資料夾。

> **備案：組員提供的資料包**
> 如果 gdown 被限流、BDD 鏡像站連不上，可以改用組員放在 **Google Drive（只分享給組員）** 的
> `yolop_bdd_subset_seed42.zip`（約 185 MB，2550 張圖 + 三種標註 + BDD100K 授權檔）。
> 下載後在專案資料夾解壓，檔案會自動放到 `data\bdd_subset\`，就可以**跳過步驟 3** 直接做步驟 4。
> ```powershell
> Expand-Archive yolop_bdd_subset_seed42.zip -DestinationPath .
> (Get-FileHash yolop_bdd_subset_seed42.zip -Algorithm SHA256).Hash.ToLower()
> ```
> SHA256 應為 `ec12d338b2d5c394dd3c020fa64880c36efabbb9227a1e4ddac796d4ed369b46`。
> 這份資料只能在課程組內使用，**請勿公開分享或上傳到 GitHub**。

**步驟 4：放好新權重**
從 [GitHub Release `yolop-baseline-v0.1`](https://github.com/xianyummy/yolo_implement/releases/tag/yolop-baseline-v0.1)（或組員傳給你的 Google Drive 連結）下載 `yolop_baseline_bdd2k_e5.pth`，放進專案的 `release\` 資料夾（沒有這個資料夾就自己建一個），然後檢查：
```powershell
(Get-FileHash release\yolop_baseline_bdd2k_e5.pth -Algorithm SHA256).Hash.ToLower()
```
要印出 `eb8575274168705a6112a1c326fcfc8bd0356f19bdf4570acc6c0f2a01d96358`，不一樣代表檔案下載不完整。

**步驟 5：驗證、測速**

先用同一份權重驗證融合 FP32 與 FP16。正式比較請保留 `--test-set val500`。

```powershell
$python = '.\.venv-cuda\Scripts\python.exe'
$weights = 'release\yolop_baseline_bdd2k_e5.pth'
& $python scripts\train_baseline.py --eval-only --test-set val500 --weights $weights --fuse-conv-bn --out runs\eval-fused-fp32
& $python scripts\train_baseline.py --eval-only --test-set val500 --weights $weights --fuse-conv-bn --half --out runs\eval-fused-fp16
& $python scripts\summarize_results.py runs\eval-fused-fp32 runs\eval-fused-fp16
```

在同一台機器交錯測三輪。

```powershell
$orders = @(@('fp32', 'fp16'), @('fp16', 'fp32'), @('fp32', 'fp16'))
for ($round = 0; $round -lt $orders.Count; $round++) {
    foreach ($mode in $orders[$round]) {
        $precision = @()
        if ($mode -eq 'fp16') { $precision += '--half' }
        & $python scripts\benchmark_latency.py --weights $weights --fuse-conv-bn @precision --out "runs\latency-fused-$mode-$($round + 1).json"
    }
}
```

只想快速確認流程時，可以拿掉 `--test-set val500`，改用預設 50 張。要重測下方的原始 FP32 baseline，驗證與測速都省略 `--fuse-conv-bn` 和 `--half`。

### 怎麼知道你做對了？

- **準確度（500 張）**：`summarize_results.py` 印出的 mAP@0.5 約 **0.765**、DA IoU 約 **0.850**、LL IoU 約 **0.262**。
  如果用 50 張，則約 0.763 / 0.852 / 0.272。小數第 3–4 位有一點差異是正常的（GPU 運算有微小的隨機性）。
- **速度**：會跟顯卡有關，**不用跟我們一樣**。但之後比較剪枝或量化效果時，前後一定要**在同一台電腦**上量。

### 常見問題

| 狀況 | 原因 / 解法 |
|---|---|
| `YOLOP source not found at ...` | 步驟 1 的 `yolop-original` 沒放在專案旁邊。可以搬過去，或設定 `$env:YOLOP_ROOT = "YOLOP 的完整路徑"` |
| `CUDA not available` | 沒有 NVIDIA 顯卡，或步驟 2 裝成 CPU 版的 torch。重新執行步驟 2 的 `--index-url` 那一行 |
| gdown 說檔案下載次數過多，或 `prepare_subset.py` 連不上 `dl.yf.io` | Google Drive 限流或鏡像站故障。隔幾個小時再試，或改用步驟 3 的「備案：組員提供的資料包」 |
| `CUDA out of memory`，但顯卡明明有空間 | 通常是 Windows 記憶體被其他程式吃光了。重新開機時要選「**重新啟動**」（不是「關機」），或把 `configs/baseline.yaml` 的 `WORKERS` 改成 0 |
| 數字跟 README 差很多（例如差 0.05 以上） | 檢查步驟 4 的 SHA256，並確認 `splits/` 沒有被改過 |

---

## 你的部分怎麼接上來？（剪枝 / 量化 / 優化）

1. 修改模型後，存成和 baseline **同樣格式**的權重：
   ```python
   torch.save({"epoch": 0, "model": "YOLOP", "state_dict": model.state_dict()}, "release/my_pruned.pth")
   ```
2. 用**同樣的指令**量測：步驟 5 的指令（**準確度一律用 `--test-set val500`**），把 `--weights` 換成你的檔案。
   參數量和 GFLOPs 用：
   ```powershell
   .\.venv-cuda\Scripts\python.exe scripts\model_complexity.py --weights release\my_pruned.pth
   ```
   會印出參數量、非零參數量（非結構化剪枝時看這個）、權重檔大小，以及 640×384 / 640×640 的 GFLOPs。
3. 在報告裡**並排比較**（準確度為 500 張驗證集）：

   | 版本 | mAP@0.5 | DA IoU | LL IoU | 參數量 | GFLOPs（640×384） | 端到端延遲 | 權重大小 |
   |---|---|---|---|---|---|---|---|
   | baseline（本專案） | 0.765 | 0.850 | 0.262 | 7.94 M | 18.49 | 16.8 ms | 30.6 MB |
   | 你的版本 | ? | ? | ? | ? | ? | ? | ? |

   > 注意：GFLOPs 減少**不一定**等比例變快。我們實測 640×384 比 640×640 少了 40% 的計算量，
   > 但 forward 只從 10.2 ms 降到 9.6 ms（batch 1 時 GPU 主要受每一層的啟動開銷限制）。所以速度一定要實際量測。

   500 張驗證集還是有抽樣誤差（我們沒有正式估計過範圍）。差距很小時（例如 0.01 以下），報告裡最好註明「可能在誤差範圍內」。

4. 想重新訓練的話：`scripts\train_baseline.py --test-set val500 --out runs\我的實驗`，會用同一批 2000 張圖訓練，每個 epoch 在 500 張上驗證（每次約 30 秒）。不加 `--test-set` 則用 50 張驗證，比較快。

> 註：`train_baseline.py`、`benchmark_latency.py`、`model_complexity.py` 目前都用原版 YOLOP 架構建立模型（`get_net`）。如果剪枝改變了層的形狀，需要在腳本裡改成載入你自己的模型。
> 另外，延遲腳本預設是 FP32，量化（例如 FP16）可以加 `--half`。

---

以下是技術細節，照著上面的步驟做的話可以不用看。

## 模型用途

YOLOP（You Only Look Once for Panoptic Driving Perception）是一個多任務的駕駛感知網路，用一個共享 encoder、三個 head，
同時完成：

| 任務 | 輸出 | 本專案評估指標 |
|---|---|---|
| 交通物件偵測（車輛，單一類別） | bounding box | mAP@0.5 |
| 可行駛區域分割（drivable area） | 二元 mask | IoU |
| 車道線分割（lane line） | 二元 mask | IoU |

## 論文與上游程式碼

- 論文：Wu et al., *YOLOP: You Only Look Once for Panoptic Driving Perception*, Machine Intelligence Research, 2022.
  [arXiv:2108.11250](https://arxiv.org/abs/2108.11250)
- 上游程式碼與權重：[hustvl/YOLOP](https://github.com/hustvl/YOLOP)（MIT License）。本專案**不修改上游任何檔案**，
  只在外面包一層訓練 wrapper（見 [已處理的上游問題](#已處理的上游問題)）。

```bibtex
@article{wu2022yolop,
  title={Yolop: You only look once for panoptic driving perception},
  author={Wu, Dong and Liao, Man-Wen and Zhang, Wei-Tian and Wang, Xing-Gang and Bai, Xiang and Cheng, Wen-Qing and Liu, Wen-Yu},
  journal={Machine Intelligence Research},
  pages={1--13},
  year={2022},
  publisher={Springer}
}
```

## 資料來源

| 檔案 | 來源 | 大小 |
|---|---|---|
| `bdd100k_images_100k.zip`（圖片） | BDD100K 官方。官方站 `bdd-data.berkeley.edu` 在 2026-12 無法使用（403 / 憑證錯誤，見 [bdd100k#369](https://github.com/bdd100k/bdd100k/issues/369)），改用 Berkeley 鏡像 `http://dl.yf.io/bdd100k/bdd100k_images_100k.zip` | 5,669,071,832 bytes |
| `det_annotations.zip` | YOLOP 作者 Google Drive，id `1Ge-R8NTxG1eqd4zbryFo-1Uonuh0Nxyl` | 149 MB |
| `da_seg_annotations.zip` | YOLOP 作者 Google Drive，id `1xy_DhUZRHR8yrZG3OwTQAHhYTnXn7URv` | 321 MB |
| `ll_seg_annotations.zip` | YOLOP 作者 Google Drive，id `1lDNTPIQj_YLNZVkksKM25CvCHuquJ8AP` | 248 MB |

**授權**：BDD100K 由 UC Berkeley 以「教育、研究、非營利用途」授權（鏡像站的 `LICENSE.txt`）。
**請勿把圖片或標註上傳到 GitHub**，`data/` 已在 `.gitignore` 中；repo 只保存抽樣清單（圖片 id）。

### 固定子集（所有組員共用）

- 抽樣方法：分別對 train / val 取「圖片、det json、da png、ll png 四者都存在」的 id 交集，排序後以
  `random.Random(42).sample(...)` 抽出，清單存在：
  - [`splits/train_ids.txt`](splits/train_ids.txt)（2000 張，交集 70,000 張）
  - [`splits/val500_ids.txt`](splits/val500_ids.txt)（500 張，交集 10,000 張；**主要比較用**）
  - [`splits/val_ids.txt`](splits/val_ids.txt)（50 張；快速檢查用，**是 val500 的子集**）
  - [`splits/split_meta.json`](splits/split_meta.json)（seed、方法、各 zip 的檔案數、`val500_contains_val: true`）
- val500 用同一個 seed 抽 500 張；`random.sample` 前 50 個抽樣結果和抽 50 張時相同，所以 val500 一定包含原本的 50 張（腳本會檢查）。
  兩組都來自 BDD 官方 val split，和訓練的 2000 張不重疊。
- `prepare_subset.py` 若發現 `splits/*.txt` 已存在就**直接沿用**，因此組員重跑一定拿到同一批圖片
  （要重新抽樣才加 `--resample`）。已經存在且大小正確的檔案不會重抓。
- 子集目錄結構與作者相同：`data/bdd_subset/{images,det_annotations,da_seg_annotations,ll_seg_annotations}/{train,val,val500}`。
  訓練 / 驗證時用 `--test-set` 選擇驗證資料夾（預設 `val`）。
- 圖片 zip 不必整包下載：若 `data/raw/` 中沒有 `bdd100k_images_100k.zip`，腳本會用 HTTP Range 只讀取 zip 目錄與
  抽中的圖片（2000 + 500，約 250 MB），並逐檔驗證 CRC。

## 環境與重跑（補充）

安裝和驗證的步驟見最前面的[「你拿到之後要做什麼？」](#你拿到之後要做什麼照著做就好)。這裡只補充其他用法：

- 環境需求：Python 3.11、支援 CUDA 12.4 的 NVIDIA 驅動。`numpy<2` 是刻意固定的，上游 2021 年的程式碼與 NumPy 2 不相容。
- 上游 YOLOP 不放在專案旁邊時，設定 `$env:YOLOP_ROOT = "YOLOP 的完整路徑"`。

```powershell
# 從作者權重重新訓練出這份 baseline（約 5 分鐘：先驗證作者權重 = epoch 0，之後每個 epoch 驗證一次並存 checkpoint）
.\.venv-cuda\Scripts\python.exe scripts\train_baseline.py --out runs\baseline_2000x5

# 把某次訓練的每個 epoch 結果印成表格
.\.venv-cuda\Scripts\python.exe scripts\summarize_results.py runs\baseline_2000x5

# 快速檢查流程是否正常（約 1 分鐘，只用 32 / 16 張圖）
.\.venv-cuda\Scripts\python.exe scripts\train_baseline.py --subset-train 32 --subset-val 16 --epochs 1 --warmup-iters 1 --out runs\smoke

# FP16 延遲
.\.venv-cuda\Scripts\python.exe scripts\benchmark_latency.py --weights release\yolop_baseline_bdd2k_e5.pth --half --out runs\latency_fp16.json
```

## 訓練設定

| 項目 | 設定 | 說明 |
|---|---|---|
| 初始化 | 作者 `End-to-end.pth` 的 `state_dict` | 不還原 checkpoint 裡的 epoch（109）與 optimizer |
| 資料 | 2000 train，seed 42；訓練時每個 epoch 在 50 張 val 上驗證 | 見 `splits/`；訓練後另以 500 張 val500 評估所有 epoch |
| 輸入尺寸 | 長邊 640，上游 `letterbox(auto=True)` 只補到 32 的倍數 → BDD 1280×720 實際是 **640×384** | 上游預設（訓練與驗證相同） |
| 資料增強 | 上游預設（random perspective、HSV、左右翻轉） | |
| Epoch | 5（從 epoch 1 開始） | |
| Batch size | 16（單 GPU，`GPUS: [0]`） | 上游預設 `(0,1)` 會讓 batch 變兩倍 |
| Optimizer | Adam，lr 1e-4，β1 0.937 | 上游 lr 1e-3 是從頭訓練用 |
| Warmup | 線性 50 iterations（0 → 1e-4） | 上游 `max(3*num_batch, 1000)` 會讓小資料集整段都停在 warmup |
| LR schedule | cosine，每個 epoch 衰減，最後到 lr×0.2 | 上游 `LambdaLR` |
| AMP | 開啟（`torch.cuda.amp`） | |
| 驗證 | NMS conf 0.001 / IoU 0.6，`TEST.PLOTS: false` | 上游預設 |
| DataLoader | `WORKERS: 2`、`PIN_MEMORY: false` | Windows spawn worker |

完整設定見 [`configs/baseline.yaml`](configs/baseline.yaml)；每次訓練實際使用的設定會存在 `runs/<run>/config_used.yaml`。

## 實測結果

> 測量日期 2026-12-08。**小型子集 baseline**：訓練 2000 張；準確度以 **500 張驗證集**（`splits/val500_ids.txt`）為主，
> 50 張（`splits/val_ids.txt`）的結果也一併列出。作者權重在 50 張和 500 張上的 mAP@0.5 差了 0.006、LL IoU 差了 0.013，
> 可見 50 張的數字波動較大，只適合用來快速檢查。

### 硬體與軟體

| 項目 | 規格 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti 16 GB（驅動 560.94） |
| CPU / RAM | AMD Ryzen 5 8500G / 32 GB |
| OS | Windows 10 Pro 19045 |
| 軟體 | Python 3.11.9、PyTorch 2.6.0+cu124、NumPy 1.26.4 |
| 上游 | hustvl/YOLOP @ `8d8f68d` |

### 與論文對照

準確度用 500 張驗證集；參數量與 GFLOPs 用 `scripts/model_complexity.py`（[`results/complexity_e5.json`](results/complexity_e5.json)）。

| 評估類別 | Metric | 論文 | **本 baseline（epoch 5）** | 差距 | 作者權重（同 500 張） |
|---|---|---|---|---|---|
| Object Detection | mAP@0.5 | 76.50% | **76.50%** | 0.00 | 75.91% |
| Drivable Area Segmentation | mIoU | 91.50% | **90.76%** | −0.74 | 90.81% |
| Lane Line Segmentation | Accuracy | 70.50% | **69.28%** | −1.22 | 69.97% |
| Lane Line Segmentation | IoU | 26.20% | **26.15%** | −0.05 | 26.07% |
| Model Complexity | Parameters | — | **7.94 M** | | 7.94 M |
| Computational Cost | GFLOPs | — | **18.49**（640×384）／30.82（640×640） | | 同左 |
| Inference Speed | Inference Time | 24.40 ms（41 FPS） | **9.6 ms** forward／**16.4 ms** 端到端（640×384） | 硬體不同，不能直接比 | 同左 |

- **準確度基本重現論文**：mAP@0.5 和車道線 IoU 幾乎完全一樣。DA mIoU 和 LL Accuracy 略低，但作者原始權重在同樣 500 張上也是這個水準，
  所以差距來自「500 張 vs 論文 10,000 張」的抽樣差異，不是微調造成的。
- **車道線 Accuracy**：上游 README 的表頭寫成 mIOU，但論文的消融實驗表格標示為 Accuracy，數值對應上游的 `lineAccuracy`。
- **GFLOPs**：用 torch 的 `FlopCounterMode` 計算，1 次乘加算 2 FLOPs（= 2 × MACs）。有些論文報的是 MACs，數字會少一半，比較前要確認。
  驗證時 BDD 的 1280×720 會被 letterbox 成 640×384，所以 **18.49** 是實際使用的計算量；延遲測試預設的 640×640 則是 30.82。
- **推論時間**：論文的 24.4 ms 就是表中的 41 FPS，在作者當時的 GPU 上量測；本專案用的是 RTX 4060 Ti，硬體不同，數字不能直接比較。
  兩次量測的中位數：forward 9.7／9.6 ms，端到端 15.9／16.4 ms（[`results/latency_e5_fp32_640x384_run*.json`](results/)）。

### 500 張驗證集上的指標（主要結果）

每個 checkpoint 都用 `--eval-only --test-set val500` 跑同一批 500 張（[`results/val500_*.json`](results/)）：

| 權重 | Det mAP@0.5 | Det mAP@0.5:0.95 | Det Recall | DA IoU | DA mIoU | LL IoU | LL Acc |
|---|---|---|---|---|---|---|---|
| 作者 `End-to-end.pth`（微調前） | 0.7591 | 0.4333 | 0.8925 | 0.8507 | 0.9081 | 0.2607 | 0.6997 |
| epoch 1 | 0.7626 | 0.4365 | 0.8925 | 0.8489 | 0.9069 | 0.2614 | 0.6905 |
| epoch 2 | 0.7640 | 0.4369 | 0.8962 | 0.8496 | 0.9074 | 0.2614 | 0.6891 |
| epoch 3 | 0.7652 | 0.4378 | 0.8947 | 0.8504 | 0.9080 | 0.2610 | 0.6937 |
| epoch 4 | 0.7650 | 0.4391 | 0.8945 | 0.8508 | 0.9083 | 0.2621 | 0.6886 |
| **本 baseline（epoch 5）** | **0.7650** | **0.4377** | **0.8945** | **0.8498** | **0.9076** | **0.2615** | **0.6928** |
| 參考：論文（完整 val 10,000 張） | 0.765 | — | 0.892 | — | 0.915 | 0.262 | 0.705 |

- **作者權重在這 500 張上的數字和論文很接近**（Recall 0.8925 vs 0.892、LL IoU 0.261 vs 0.262、DA mIoU 0.908 vs 0.915），代表這組驗證集具有代表性。
- **微調的效果**：偵測 mAP@0.5 從 0.759 小幅上升到 0.765（+0.006），mAP@0.5:0.95 +0.004；可行駛區域和車道線基本持平。
  作者權重本來就是用完整的 7 萬張訓練集訓練的，本子集的 2000 張也包含在內，所以只有很小的變化是合理的。
  這份 baseline 的用途是提供**固定、可重跑的比較基準**，不是用來提升準確度。
- **可行駛區域 IoU**：前景類別（可行駛）的 IoU；**DA mIoU** 是前景/背景兩類平均，對應論文的 mIoU。
- **車道線 IoU**：前景類別（車道線）的 IoU，對應論文的 IoU；LL Acc 是上游的 `lineAccuracy`。
- 偵測指標使用上游的評估方式（NMS conf 0.001、IoU 0.6、單一類別 vehicle）。Precision 偏低（約 0.09）是因為 conf 門檻只有 0.001，這是上游計算 mAP 的慣例，不代表模型很差。

### 50 張驗證集上的指標（快速檢查用）

最終權重以 `--eval-only` 獨立重跑（[`results/eval_release_e5.json`](results/eval_release_e5.json)）：

| 權重 | Det mAP@0.5 | Det mAP@0.5:0.95 | Det Recall | DA IoU | DA mIoU | LL IoU | LL Acc |
|---|---|---|---|---|---|---|---|
| 作者 `End-to-end.pth`（微調前） | 0.7651 | 0.4232 | 0.9064 | 0.8562 | 0.9123 | 0.2733 | 0.7244 |
| 本 baseline（epoch 5） | 0.7632 | 0.4242 | 0.9011 | 0.8522 | 0.9098 | 0.2719 | 0.7150 |

在 50 張上，微調後的 mAP@0.5 反而比作者權重低（0.763 vs 0.765），500 張上則是較高（0.765 vs 0.759）。
這正是 50 張數字不穩定的例子，所以**比較時請用 500 張**。

### 訓練紀錄（訓練過程中每個 epoch 結束後驗證同一批 50 張）

完整紀錄：[`results/train_metrics_2000x5.json`](results/train_metrics_2000x5.json)、[`results/train_2000x5.log`](results/train_2000x5.log)

| Epoch | Train loss | Val loss | Det mAP@0.5 | Det mAP@0.5:0.95 | DA IoU | LL IoU | 該 epoch 結束時的 LR | 訓練秒數 |
|---|---|---|---|---|---|---|---|---|
| 0（作者權重） | — | 0.5040 | 0.7651 | 0.4232 | 0.8562 | 0.2733 | — | — |
| 1 | 0.4507 | 0.5039 | 0.7662 | 0.4195 | 0.8517 | 0.2722 | 9.05e-05 | 64 |
| 2 | 0.4500 | 0.5035 | 0.7677 | 0.4246 | 0.8536 | 0.2722 | 9.24e-05 | 54 |
| 3 | 0.4500 | 0.5041 | 0.7681 | 0.4255 | 0.8513 | 0.2710 | 7.24e-05 | 54 |
| 4 | 0.4499 | 0.5034 | 0.7680 | 0.4272 | 0.8528 | 0.2727 | 4.76e-05 | 54 |
| 5 | 0.4489 | 0.5037 | 0.7632 | 0.4242 | 0.8522 | 0.2719 | 2.76e-05 | 54 |

訓練加驗證合計 313 秒（每個 epoch 125 iterations，約 37 張/秒，瓶頸在 CPU 資料增強，`WORKERS: 2`）。
Epoch 1 的 LR 是 warmup 結束後的值，之後由 cosine schedule 每個 epoch 遞減。

### 推論延遲

原版 epoch 5 的融合精度對照使用 RTX 3060 Ti、640×640、batch 1。FP32 與 FP16 交錯量測三輪，取各輪端到端中位數的中位數，分別為 19.22 ms 和 17.65 ms。 [逐輪數據與實驗設定](results/fused_fp16/)

`scripts/benchmark_latency.py`，權重 `yolop_baseline_bdd2k_e5.pth`，**FP32、batch size 1、輸入 1×3×640×640**
（由 1280×720 letterbox 而來）。暖機 30 次後計時 300 次，每次前後都呼叫 `torch.cuda.synchronize()`。
以**中位數**為準，跑兩次確認穩定（[`results/latency_e5_fp32.json`](results/latency_e5_fp32.json)、[`run2`](results/latency_e5_fp32_run2.json)）：

| 量測方式 | 包含 | 中位數 | 平均 | p90 | FPS（依中位數） |
|---|---|---|---|---|---|
| 純模型 forward | 只有 `model(x)`，輸入已在 GPU | **10.2 ms**（run2：10.1） | 10.9 ms | 12.6 ms | 97.8 |
| 端到端 | letterbox + normalize、上傳 GPU、forward、NMS（conf 0.25 / IoU 0.45）、分割 argmax 並縮放回 1280×720、下載回 CPU | **16.8 ms**（run2：16.9） | 16.5 ms | 18.6 ms | 59.4 |

**輸入 640×384**（和驗證時實際使用的尺寸相同，`--height 384`）：

| 量測方式 | 中位數（run1 / run2） | 平均（run1 / run2） | p90（run1 / run2） | FPS（run1 依中位數） |
|---|---|---|---|---|
| 純模型 forward | **9.7 / 9.6 ms** | 10.4 / 10.2 ms | 13.4 / 12.5 ms | 103.1 |
| 端到端 | **15.9 / 16.4 ms** | 15.5 / 16.0 ms | 17.2 / 18.0 ms | 62.8 |

640×384 的計算量比 640×640 少 40%（18.49 vs 30.82 GFLOPs），forward 卻只快了約 0.6 ms：batch 1 時 GPU 主要受每一層的
kernel 啟動開銷限制，而不是計算量。

- 端到端**不含** JPEG 從硬碟解碼的時間（圖片事先讀進記憶體）。
- 與上游 `validate()` 印出的時間不同：上游是 batch 16、640×384 且不含前處理，不能直接比較。
- 組員比較剪枝 / 量化時，請用同一支腳本、同樣參數（輸入尺寸、batch 1）在同一台機器上量測。

## 新權重的位置

權重**不放在 git repo 裡**（`*.pth` 已加入 `.gitignore`），請到 [GitHub Release `yolop-baseline-v0.1`](https://github.com/xianyummy/yolo_implement/releases/tag/yolop-baseline-v0.1) 下載：

| 檔案 | 大小 | SHA256 |
|---|---|---|
| `yolop_baseline_bdd2k_e5.pth` | 32,039,798 bytes | `eb8575274168705a6112a1c326fcfc8bd0356f19bdf4570acc6c0f2a01d96358` |

- 格式和作者的 checkpoint 相同：`{"epoch": 5, "model": "YOLOP", "state_dict": ...}`，可直接給上游的
  `tools/demo.py --weights` 或本專案的腳本使用。不含 optimizer 狀態。
- 下載後放到 `release\`，用以下指令驗證：

```powershell
(Get-FileHash release\yolop_baseline_bdd2k_e5.pth -Algorithm SHA256).Hash.ToLower()
```

- 本機產生位置：`runs/baseline_2000x5/epoch-5.pth`（複製到 `release/`）；每個 epoch 的 checkpoint 和含 optimizer 的
  `last_full.pth` 也在 `runs/baseline_2000x5/`，需要從這裡續訓時再使用。

## 專案結構

```
yolop-baseline/
├── README.md
├── requirements-cuda.txt
├── configs/baseline.yaml          # 覆寫上游 default.py 的設定
├── scripts/
│   ├── prepare_subset.py          # 固定 seed 抽樣 + 只取需要的檔案
│   ├── train_baseline.py          # 訓練/驗證 wrapper（不改上游檔案）
│   ├── compat.py                  # 新版 PyTorch 相容修正（runtime patch）
│   ├── benchmark_latency.py       # forward / 端到端延遲
│   ├── model_complexity.py        # 參數量 / GFLOPs
│   ├── summarize_results.py       # 把 metrics.json 印成表格
│   └── pack_subset.py             # 把子集打包成資料包（組內私下分享用）
├── splits/                        # 固定子集清單（train 2000 / val500 500 / val 50, seed 42）
├── results/                       # 本次實測的 metrics / latency / 訓練紀錄
├── data/        (gitignored)      # 原始 zip 與子集
├── runs/        (gitignored)      # 訓練輸出
└── release/     (gitignored)      # 要上傳到 GitHub Release 的權重 + SHA256
```

## 已處理的上游問題

全部在 wrapper 裡處理，**沒有修改上游檔案**：

1. `MODEL.PRETRAINED` 會連同 `epoch`、`optimizer` 一起還原 → 只載入 `state_dict`，epoch 從 1 開始。
2. `num_warmup = max(round(3*num_batch), 1000)` → 改由 `--warmup-iters`（預設 50）指定。
3. `GPUS` 預設 `(0,1)`、`WORKERS` 預設 8 → 改成 `[0]`、2。
4. `TEST.PLOTS=True` 的畫圖迴圈假設第一個 batch 是滿的 → 設為 `false`。
5. `BddDataset` 以 `da_seg_annotations/<split>` 資料夾建立清單 → 子集資料夾只放抽中的檔案。
6. PyTorch ≥ 2.6 的 `torch.load` 預設 `weights_only=True` → 載入作者權重時用 `weights_only=False`。
7. `torch.cuda.amp` 棄用警告 → 照用。
8. **（額外）** `BddDataset` 保留了 `Path.iterdir()` 的 generator，Windows 的 DataLoader worker 無法 pickle → 建好資料集後清掉。
9. **（額外）** Windows worker 是重新 spawn 的，看不到 wrapper 加的 `sys.path` → 透過 `PYTHONPATH` 傳給 worker。
10. **（額外）** `build_targets` 對 int tensor 用 float 上下限做 `clamp_`，新版 PyTorch 會報錯 → `scripts/compat.py` 在 runtime 換成修正版（只改型別轉換）。
11. **（額外）** 中文 Windows 預設編碼是 cp950 → config 用 UTF-8 讀取。
