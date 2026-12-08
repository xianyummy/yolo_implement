# YOLO26n 物件偵測 Baseline

使用 Ultralytics 官方預訓練的 YOLO26n 偵測圖片中的物件。模型輸出物件類別、邊界框與信心分數。這個專案在固定的 COCO128 子集上量測偵測準確度與 CPU 推論時間。

## 主要功能

執行 `baseline.py` 會用官方 YOLO26n 權重偵測 COCO128 固定切分中的 32 張驗證影像，並將預測框與標註比對。輸入尺寸固定為 160，在 CPU 上執行。此指令的用途是重現基準評估。

## 結果輸出

### 終端機

驗證結束會輸出一行摘要。以下為首次本機量測範例。

```text
mAP50-95=0.2125 | inference=105.34 ms/image | checkpoint=5.29 MiB
```

`mAP50-95` 是偵測準確度指標，`inference` 是每張影像的平均純推論時間，`checkpoint` 是權重檔大小。

### 驗證檔案

首次執行會在 `runs/baseline/` 產生下列檔案，重跑時 Ultralytics 會自動遞增目錄名稱。

| 檔案 | 內容 |
| --- | --- |
| `val_batch*_pred.jpg` | 驗證批次的預測框範例 |
| `val_batch*_labels.jpg` | 同一批影像的原始標註框 |
| `confusion_matrix.png`、`confusion_matrix_normalized.png` | 類別混淆矩陣及其正規化版本 |
| `BoxPR_curve.png` | Precision–Recall 曲線 |
## 安裝與執行

用 Python 3.13 建立虛擬環境。Windows PowerShell 指令如下。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe baseline.py
```

macOS 或 Linux 使用 `.venv/bin/python` 執行相同的安裝與驗證指令。

首次執行會從 Ultralytics 官方發行頁下載權重與資料集到 `assets/`。

## 基準設定與結果

| 項目 | 設定或數值 |
| --- | --- |
| 模型 | 官方預訓練 `yolo26n.pt` |
| 資料集 | COCO128，以 seed 42 固定切為 96 / 32，本專案使用 32 張驗證影像 |
| 輸入尺寸、batch | 160、4 |
| 裝置 | CPU（本機 AMD Ryzen 5 8500G） |
| mAP50–95 | 21.25% |
| 純推論時間 | 105.34 ms／張 |
| 權重大小 | 5.29 MiB |

速度會隨硬體與執行環境變化。COCO128 取自 COCO 訓練集，這組分數用於本專案的流程比較。

## GitHub 協作

將解壓後的專案內容放到 GitHub 儲存庫根目錄。模型、資料集、虛擬環境和執行輸出已列入 `.gitignore`。提交變更時，以 Pull Request 記錄改動與重跑結果，並保留相同的驗證切分以利比較。

上游來源與授權請參見 [Ultralytics 專案](https://github.com/ultralytics/ultralytics)、[YOLO26 權重發布](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 與 [COCO128 資料集](https://docs.ultralytics.com/datasets/detect/coco128)。
