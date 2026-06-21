# Hướng dẫn Train Local và Deploy 4 Model Traffic Sign Detection

Project hỗ trợ bốn model:

1. YOLO11s
2. YOLO11m
3. RT-DETR-L
4. Faster R-CNN ResNet50 FPN

Workflow được tách thành hai phần:

- **Windows PC + Visual Studio Code:** train model và xuất weight.
- **Google Colab:** load weight, evaluation, benchmark, demo ảnh/video và so sánh model.

Google Colab **không train lại model**.

---

## 1. Các file chính

### Train local

`train_all_models_local.py`

Script này:

- Tải hoặc tìm dataset `pkdarabi/cardetection`.
- Train từng model được bật trong config.
- Evaluation sau khi train.
- Xuất weight deploy-ready.
- Ghi summary, manifest và trace.

### Deploy và so sánh trên Colab

`Deploy_Traffic_Signs_All_Models_Comparison.ipynb`

Notebook này:

- Mount Google Drive.
- Tải dataset Kaggle.
- Tìm và load tối đa bốn weight.
- Evaluation tất cả model load thành công.
- Benchmark inference speed trên cùng tập ảnh.
- Demo prediction trên ảnh và video.
- Tạo bảng, biểu đồ và nhận xét dựa trên kết quả thực tế.
- Xuất toàn bộ artifact thành file ZIP.

### Notebook cũ

- `Final_Project_DL_CV_Traffic.ipynb`
- `Deploy_Traffic_Signs_YOLO11s.ipynb`

Hai notebook cũ được giữ lại để tham khảo.

---

## 2. Chuẩn bị môi trường train trên Windows

Mở project bằng Visual Studio Code, sau đó mở PowerShell tại thư mục project.

Ví dụ:

```powershell
cd E:\Project
```

### Tạo virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn activate script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Cập nhật pip

```powershell
python -m pip install --upgrade pip
```

### Cài PyTorch

Nếu máy có NVIDIA GPU, nên cài bản PyTorch phù hợp với CUDA theo hướng dẫn tại:

https://pytorch.org/get-started/locally/

Sau đó kiểm tra:

```powershell
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Nếu kết quả `CUDA: False`, script vẫn có thể chạy bằng CPU nhưng training sẽ rất chậm.

### Cài các dependency còn lại

```powershell
pip install ultralytics kagglehub torchmetrics torchvision pandas tqdm pycocotools pyyaml pillow
```

---

## 3. Cấu hình model cần train

Mở file `train_all_models_local.py` và chỉnh các flag:

```python
RUN_YOLO11S = True
RUN_YOLO11M = True
RUN_RTDETR = True
RUN_FASTER_RCNN = True
```

Đặt `False` nếu chưa muốn train model tương ứng.

Các cấu hình quan trọng khác:

```python
IMG_SIZE = 640
EPOCHS_ULTRALYTICS = 60
EPOCHS_FASTER_RCNN = 20

BATCH_YOLO = 16
BATCH_RTDETR = 4
BATCH_FASTER_RCNN = 4
```

Nếu GPU thiếu VRAM:

- Giảm `BATCH_YOLO` từ `16` xuống `8`, `4` hoặc `2`.
- Giảm `BATCH_RTDETR` từ `4` xuống `2` hoặc `1`.
- Giảm `BATCH_FASTER_RCNN` từ `4` xuống `2` hoặc `1`.
- Có thể giảm `IMG_SIZE`, nhưng nên dùng cùng kích thước khi evaluation để so sánh công bằng.

---

## 4. Dataset

Mặc định script sử dụng:

```python
DATASET_ID = "pkdarabi/cardetection"
```

Script sẽ:

1. Tìm YAML phù hợp trong project.
2. Nếu chưa có, tải dataset bằng `kagglehub`.
3. Tìm YAML có các key `train`, `val` hoặc `valid`, và `names`.
4. Sửa đường dẫn dataset thành đường dẫn local tuyệt đối.

Nếu muốn dùng YAML local cụ thể:

```python
DATA_YAML_OVERRIDE = r"E:\duong_dan_dataset\data.yaml"
```

Nếu dùng workflow mặc định:

```python
DATA_YAML_OVERRIDE = None
```

Dataset cần theo YOLO detection format:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

Mỗi file label có format:

```text
class_id x_center y_center width height
```

Các tọa độ YOLO phải được chuẩn hóa trong khoảng `0–1`.

---

## 5. Chạy train local

Đảm bảo virtual environment đã được activate:

```powershell
.\.venv\Scripts\Activate.ps1
```

Chạy:

```powershell
python train_all_models_local.py
```

Không nên chạy đồng thời cả bốn model nếu GPU yếu. Có thể train lần lượt bằng cách chỉ bật một flag `RUN_*`.

Ví dụ chỉ train YOLO11s:

```python
RUN_YOLO11S = True
RUN_YOLO11M = False
RUN_RTDETR = False
RUN_FASTER_RCNN = False
```

Sau khi YOLO11s hoàn tất, đổi flag để train model tiếp theo. Các weight đã tạo trong `saved_models` không bị xóa.

---

## 6. Kết quả train local

Các weight deploy-ready được lưu trong:

```text
saved_models/
├── traffic_yolo11s_best.pt
├── traffic_yolo11m_best.pt
├── traffic_rtdetr_l_best.pt
└── fasterrcnn_resnet50_fpn_best.pt
```

Các file metadata:

```text
saved_models/
├── cardetection_yolo_data.yaml
├── deploy_weights_manifest.json
├── local_train_summary.csv
└── local_train_trace.jsonl
```

Ý nghĩa:

- `cardetection_yolo_data.yaml`: YAML dataset đã được resolve cho lần train local.
- `deploy_weights_manifest.json`: danh sách weight và trạng thái từng model.
- `local_train_summary.csv`: kết quả tổng hợp của quá trình train.
- `local_train_trace.jsonl`: log theo từng event, dùng để tìm lỗi.

Các output chi tiết của training nằm trong:

```text
runs_local/
```

---

## 7. Upload weight lên Google Drive

Tạo folder:

```text
MyDrive/
└── traffic_model_comparison/
    └── saved_models/
```

Upload các file vào đúng vị trí:

```text
/content/drive/MyDrive/traffic_model_comparison/saved_models/traffic_yolo11s_best.pt
/content/drive/MyDrive/traffic_model_comparison/saved_models/traffic_yolo11m_best.pt
/content/drive/MyDrive/traffic_model_comparison/saved_models/traffic_rtdetr_l_best.pt
/content/drive/MyDrive/traffic_model_comparison/saved_models/fasterrcnn_resnet50_fpn_best.pt
```

Nên upload thêm:

```text
/content/drive/MyDrive/traffic_model_comparison/saved_models/cardetection_yolo_data.yaml
/content/drive/MyDrive/traffic_model_comparison/saved_models/deploy_weights_manifest.json
```

Không đổi tên các file weight nếu không đồng thời cập nhật `MODEL_CONFIGS` trong notebook Colab.

---

## 8. Chạy notebook trên Google Colab

Upload hoặc mở file:

```text
Deploy_Traffic_Signs_All_Models_Comparison.ipynb
```

### Bật GPU

Trong Colab:

```text
Runtime → Change runtime type → Hardware accelerator → GPU
```

Sau đó chạy các cell từ trên xuống.

Notebook sẽ:

1. Cài dependency.
2. Mount Google Drive.
3. Tải dataset Kaggle.
4. Resolve YAML và class names.
5. Tìm bốn weight.
6. Load các model có weight.
7. Evaluation.
8. Benchmark tốc độ.
9. Demo ảnh.
10. Demo video.
11. Tạo trace.
12. Tạo bảng và biểu đồ.
13. Xuất artifact.

---

## 9. Vị trí tìm weight trong notebook Colab

Notebook tìm weight theo thứ tự ưu tiên:

```text
/content/drive/MyDrive/traffic_model_comparison/saved_models/
/content/drive/MyDrive/traffic_model_comparison/deploy_weights/
/content/drive/MyDrive/traffic_sign_yolo11s/
/content/saved_models/
/content/
```

Nếu thiếu một weight:

- Notebook không dừng toàn bộ.
- Model được đánh dấu `missing_weight`.
- Evaluation, benchmark và demo của model đó được bỏ qua.
- Các model còn lại vẫn tiếp tục chạy.

---

## 10. Các cấu hình quan trọng trên Colab

Trong section **Define paths and config**:

```python
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
EVAL_SPLIT = "val"
SPEED_TEST_NUM_IMAGES = 50
PREDICT_NUM_IMAGES = 10
FASTER_RCNN_EVAL_MAX_IMAGES = None
VIDEO_MAX_FRAMES = 300
```

### Khi Colab yếu hoặc chạy quá lâu

Có thể dùng:

```python
SPEED_TEST_NUM_IMAGES = 20
PREDICT_NUM_IMAGES = 5
FASTER_RCNN_EVAL_MAX_IMAGES = 100
VIDEO_MAX_FRAMES = 100
```

Lưu ý:

- `FASTER_RCNN_EVAL_MAX_IMAGES = None`: evaluation toàn bộ validation set.
- Đặt một số nguyên để giới hạn số ảnh Faster R-CNN.
- `VIDEO_MAX_FRAMES = None`: xử lý toàn bộ video.
- Video của cả bốn model có thể mất nhiều thời gian, đặc biệt với Faster R-CNN.

---

## 11. Demo video

Notebook ưu tiên tìm `video.mp4` trong Kaggle dataset.

Nếu dataset không có video:

1. Upload video lên Colab với tên:

   ```text
   /content/video.mp4
   ```

2. Hoặc đặt:

   ```python
   UPLOAD_VIDEO_IF_MISSING = True
   ```

3. Chạy lại section video.

Video output:

```text
/content/model_comparison_outputs/videos/
├── yolo11s_annotated.mp4
├── yolo11m_annotated.mp4
├── rtdetr_l_annotated.mp4
└── fasterrcnn_resnet50_fpn_annotated.mp4
```

Notebook dùng FFmpeg để chuyển video sang H264 nhằm tương thích với trình phát của Colab.

---

## 12. Kết quả được xuất bởi notebook Colab

Folder chính:

```text
/content/model_comparison_outputs/
```

Cấu trúc:

```text
model_comparison_outputs/
├── experiment_summary.csv
├── experiment_summary.json
├── inference_speed.csv
├── per_class_metrics.csv
├── traffic_all_models_deploy_trace.jsonl
├── input_artifacts/
├── charts/
├── predictions/
└── videos/
```

### Biểu đồ

```text
charts/
├── map50_comparison.png
├── map50_95_comparison.png
├── precision_recall_comparison.png
├── fps_comparison.png
├── inference_time_comparison.png
├── model_size_comparison.png
└── balanced_score_comparison.png
```

### Prediction ảnh

```text
predictions/
├── yolo11s/
├── yolo11m/
├── rtdetr_l/
└── fasterrcnn_resnet50_fpn/
```

### File ZIP

```text
/content/traffic_all_models_deploy_outputs.zip
```

Nếu Google Drive đã mount, ZIP được copy tới:

```text
/content/drive/MyDrive/traffic_model_comparison/traffic_all_models_deploy_outputs.zip
```

---

## 13. Ý nghĩa bảng comparison

`experiment_summary.csv` có các cột chính:

- `status`: trạng thái model.
- `precision`, `recall`, `f1_score`: chất lượng detection.
- `mAP50`: mAP tại IoU 0.50.
- `mAP50_95`: mAP trung bình từ IoU 0.50 đến 0.95.
- `mAP75`: mAP tại IoU 0.75.
- `fps`: số ảnh xử lý mỗi giây.
- `inference_time_ms`: thời gian inference trung bình mỗi ảnh.
- `eval_time_sec`: tổng thời gian evaluation.
- `model_load_time_sec`: thời gian load model.
- `model_size_mb`: kích thước file weight.
- `num_params`: số parameter.
- `balanced_score`: điểm cân bằng accuracy và tốc độ.

Công thức:

```text
normalized_mAP = mAP50_95 / max_mAP50_95
normalized_fps = fps / max_fps

balanced_score = 0.7 × normalized_mAP + 0.3 × normalized_fps
```

`balanced_score` chỉ được tính cho model có `status = success`.

---

## 14. Tracing và tìm lỗi

### Local training trace

```text
saved_models/local_train_trace.jsonl
```

### Colab deployment trace

```text
/content/model_comparison_outputs/traffic_all_models_deploy_trace.jsonl
```

Mỗi dòng là một JSON event, ví dụ:

```json
{
  "timestamp": "2026-01-01T00:00:00+00:00",
  "stage": "model_load_end",
  "model_name": "yolo11s",
  "status": "ok",
  "duration_sec": 1.25,
  "details": {}
}
```

Khi notebook lỗi, tìm event có:

```json
"status": "failed"
```

hoặc:

```json
"stage": "error"
```

---

## 15. Lỗi thường gặp

### CUDA out of memory

Giảm batch size trong `train_all_models_local.py`.

Nếu đang chạy Colab:

- Giảm số ảnh benchmark.
- Giới hạn evaluation Faster R-CNN.
- Giảm số frame video.
- Restart runtime trước khi chạy lại.

### Không tìm thấy weight

Kiểm tra:

- Tên file có đúng không.
- File có nằm trong `saved_models` trên Drive không.
- Google Drive đã mount thành công chưa.
- File có bị thêm hậu tố như `(1)` khi upload không.

### Faster R-CNN load checkpoint thất bại

Weight nên được tạo bởi `train_all_models_local.py` hoặc notebook train cũ với một trong các format:

- Dictionary có key `model_state_dict`.
- Dictionary có key `state_dict`.
- State dictionary trực tiếp.

Checkpoint phải sử dụng cùng số class với dataset.

### Không tìm thấy label

Kiểm tra cấu trúc:

```text
images/example.jpg
labels/example.txt
```

Tên ảnh và label phải giống nhau, chỉ khác extension.

### KaggleHub không tải được dataset

Kiểm tra kết nối mạng và quyền truy cập Kaggle. Nếu cần, tải dataset thủ công rồi đặt:

```python
DATA_YAML_OVERRIDE = r"E:\dataset\data.yaml"
```

### Video không hiển thị trong Colab

Kiểm tra file H264 trong:

```text
/content/model_comparison_outputs/videos/
```

Nếu file quá lớn, notebook không embed trực tiếp; tải file hoặc mở từ Google Drive.

---

## 16. Workflow khuyến nghị

1. Train thử YOLO11s với ít epoch để kiểm tra toàn bộ pipeline.
2. Xác nhận `traffic_yolo11s_best.pt` được tạo.
3. Chạy thử notebook Colab với một weight.
4. Khi pipeline ổn định, train lần lượt YOLO11m, RT-DETR-L và Faster R-CNN.
5. Upload đủ bốn weight lên Google Drive.
6. Chạy notebook Colab từ đầu với GPU.
7. Tải `traffic_all_models_deploy_outputs.zip`.
8. Dùng `mAP50_95`, FPS, model size và `balanced_score` để chọn model deploy.

Không nên chọn model chỉ dựa trên một metric. Model tốt nhất cho deploy thường là model đạt cân bằng phù hợp giữa accuracy, tốc độ, kích thước weight và tài nguyên phần cứng.
