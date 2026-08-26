# DCVC-RT VCM — One Model / Random QP → Interpolated λ

Bản này là phần **training machine base-layer** được làm sạch lại từ repo
`uetot1/bla`. Mục tiêu là giữ đúng hai ý tưởng cốt lõi đang cần:

1. **SVC machine objective**: tối ưu bitrate và feature của YOLO, không dùng pixel
   reconstruction loss để train base task.
2. **DCVC-RT variable-rate**: một model duy nhất, mỗi global batch lấy ngẫu nhiên
   một base QP trong `0..63`, sau đó nội suy λ theo QP và dùng QP phân cấp cho các
   P-frame.

```text
RGB clip (Vimeo-90K)
  |
  |-- frame 0 --> DMCI frozen --> decoded reference --> DMC DPB
  |
  `-- P1..P5 --------------------------------------------------------.
       |                                                            |
       |                    random base QP q ~ U{0..63}              |
       |                    lambda(q) = geometric interpolation       |
       |                    P-QP offsets = [8,0,4,0,4]                |
       v                                                            |
  DMC / DCVC-RT (trainable, recurrent temporal graph)                |
       |                                                            |
       +--> estimated BPP ---------------------------------------.    |
       |                                                         |    |
       `--> reconstructed RGB --> YOLO clone 0..4 (trainable)    |    |
                                  |                              |    |
  original RGB --> YOLO teacher 0..4 (frozen) --> target feature |    |
                                  |                              |    |
                                  `--> Feature MSE --------------'    |
                                                                    |
            loss = mean_t [BPP_t + lambda(q) * w_t * FeatureMSE_t] <-'
```

## Những điểm đã sửa so với source trước

- `--epochs` mặc định **30** thay vì 10.
- Thêm **early stopping** theo hai trường hợp:
  - validation loss bão hòa (`validation_plateau`);
  - train loss tiếp tục tốt lên nhưng validation loss xấu đi rõ rệt
    (`overfit_divergence`).
- Luôn lưu `best.pth`, `best_train_state.pth.tar` và `last.pth.tar`.
- Log **từng global batch** vào `batch_log.csv`: QP, λ, loss, BPP, Feature MSE,
  feature similarity, gradient norm, learning rate.
- Vẽ curve sau **mỗi epoch**: loss, BPP, Feature MSE và feature-similarity.
- Có validation deterministic trên một subset cố định của `sep_testlist.txt`; **mỗi clip validation được chạy ở toàn bộ QP `0,21,42,63`**, nên early-stop không phụ thuộc việc clip nào vô tình được gán cho QP nào.
- YOLO cloned front-end vẫn trainable, nhưng mặc định giữ **BatchNorm running
  mean/variance** ở pretrained state. Gamma/beta vẫn có gradient. Mục đích là
  tránh running-stat drift khi batch codec nhỏ.
- DDP lấy **một QP chung cho toàn bộ global batch**, không để mỗi GPU tối ưu một λ
  khác nhau trong cùng optimizer step.
- Temporal feature trong DPB **không detach** giữa P1..P5, nên gradient của frame
  sau vẫn back-propagate qua reference của các frame trước trong clip.
- Training dùng 5 loss-bearing P-frame (`N=5`) để bám sát cấu hình training của
  SVC paper hơn; frame đầu chỉ là frozen-DMCI reference.
- **DCVC-RT architecture source đã được bundle trực tiếp trong `dcvc_rt/`**, nên repo sau khi push lên GitHub không cần clone DCVC để train. YOLOv5 v7.0 vẫn được pin và bootstrap riêng. Differentiable STE/rate-estimation forward nằm ở `vcm_training/training_extensions.py`.
- Trainer **bắt buộc dùng PyTorch autograd-safe path** khi train. Bundled `dcvc_rt/` không phụ thuộc fused inference proxy; `vcm_training/upstream.py` vẫn có guard để tránh vô tình bật inference-only path.
- Entropy-rate calculation được ép về **FP32 bên trong AMP**, tránh CDF probability underflow thành `0 -> inf loss` khi dùng `--amp`.
- Resume epoch-boundary có sample order + crop/window deterministic theo epoch/index và lưu cả **GradScaler state** khi AMP bật.

## Về “accuracy curve”

Vimeo-90K không có object-detection ground-truth. Vì vậy **không thể gọi mAP là
training accuracy** nếu không đưa thêm dataset có label vào vòng train/val.

Bản này log `feature_similarity_pct` = cosine similarity giữa feature YOLO clone
và feature YOLO teacher. Đây là **accuracy-like proxy**, không phải mAP và không
tham gia loss. Curve được ghi rõ tên `curve_accuracy_proxy.png` để tránh nhầm
với mAP thật. mAP/BD-rate-mAP nên tiếp tục đo trên dataset VCM có label ở bước
đánh giá sau training.

## λ(QP)

Mặc định giữ mapping của source variable-rate hiện tại:

```text
lambda_min = 1
lambda_max = 64
lambda(q) = 1 * (64/1)^(q/63)

q=0  -> 1
q=21 -> 4
q=42 -> 16
q=63 -> 64
```

Đây là **geometric interpolation**. Có thể đổi range bằng CLI mà không đổi code,
ví dụ `--lambda_max 32`. Không nên lấy `1..768` của DCVC-RT pixel-distortion
paper rồi áp trực tiếp vào Feature MSE, vì scale của hai distortion khác nhau.

## Cài đặt

Khuyến nghị Python 3.10–3.12 và PyTorch phù hợp CUDA của máy/Kaggle.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
bash scripts/bootstrap_upstream.sh
```

DCVC-RT source đã có sẵn trong repo. Sau bootstrap YOLO, đặt hai checkpoint DCVC-RT chính thức vào:

```text
weights/cvpr2025_image.pth.tar
weights/cvpr2025_video.pth.tar
```

`weights/yolov5s.pt` được bootstrap tự tải nếu Internet khả dụng.

Vimeo-90K cần layout:

```text
vimeo_septuplet/
├── sep_trainlist.txt
├── sep_testlist.txt
└── sequences/
    └── 00001/0001/im1.png ... im7.png
```

## Kiểm tra trước train

```bash
python train_base.py --self_check
python train_base.py --dataset /path/to/vimeo_septuplet --check_dataset
```

Unit test:

```bash
python -m pytest -q tests/test_training_core.py
```

## Train 2 GPU — tối đa 30 epoch

```bash
torchrun --standalone --nproc_per_node=2 train_base.py \
  --dataset /path/to/vimeo_septuplet \
  --epochs 30 \
  --batch_size 4 \
  --learning_rate 1e-6 \
  --lambda_min 1 \
  --lambda_max 64 \
  --min_epochs 10 \
  --patience 5 \
  --overfit_patience 3 \
  --output_dir runs/random_qp_lambda_1_64
```

`--batch_size 4` là **global batch**. Với 2 GPU, mỗi GPU nhận batch 2.

Nếu T4 thiếu VRAM, thử `--batch_size 2` hoặc bật `--amp`. Rate estimation trong bản này vẫn chạy FP32 ở bên trong AMP để tránh underflow. Không nên giảm `p_frames=5` nếu mục tiêu là bám sát luồng training đang chọn.

## Early stopping

Default:

```text
max epochs              = 30
minimum epochs          = 10
plateau patience        = 5 epochs
relative improvement    = 0.2%
overfit patience        = 3 epochs
material val worsening  = 2%
```

Khi dừng, `stop_summary.json` ghi lý do và best epoch. `best.pth` luôn là model
có deterministic Vimeo validation objective thấp nhất, không phải model được
chọn bằng mAP/BD-rate-mAP.

## Resume

```bash
torchrun --standalone --nproc_per_node=2 train_base.py \
  --dataset /path/to/vimeo_septuplet \
  --epochs 30 \
  --batch_size 4 \
  --output_dir runs/random_qp_lambda_1_64 \
  --resume
```

Resume khôi phục DMC, YOLO clone, Adam, **AMP GradScaler**, early-stop state, global step, history và RNG của từng DDP rank. Sample order/crop/window của mỗi epoch cũng deterministic, nên resume ở biên epoch không quay lại augmentation của epoch đầu. Số GPU khi resume phải giống run trước.

## Output

```text
runs/random_qp_lambda_1_64/
├── best.pth                    # gọn, dùng inference/evaluation
├── best_train_state.pth.tar    # best + optimizer/RNG/history để resume/debug
├── last.pth.tar                # state mới nhất
├── batch_log.csv               # log từng global batch
├── epoch_history.json
├── epoch_history.csv
├── curve_loss.png
├── curve_accuracy_proxy.png
├── curve_feature_mse.png
├── curve_bpp.png
├── stop_summary.json
└── train_config.json
```

## Comet (tùy chọn)

Comet không nằm trong dependency bắt buộc. Nếu cần:

```bash
pip install comet_ml
export COMET_API_KEY=...
torchrun --standalone --nproc_per_node=2 train_base.py \
  --dataset /path/to/vimeo_septuplet \
  --epochs 30 --batch_size 4 --comet
```

Chỉ rank 0 gửi log. Nếu Comet lỗi hoặc chưa cấu hình, local CSV/curve/checkpoint
vẫn là nguồn dữ liệu chính.

## File quan trọng

```text
train_base.py                         main training loop
vcm_training/rate_control.py          random QP / lambda / hierarchy
vcm_training/training_extensions.py  STE + differentiable entropy-rate path
vcm_training/system.py                DMC + YOLO clone machine objective
vcm_training/yolo_features.py         frozen teacher + trainable clone + BN policy
vcm_training/early_stopping.py        plateau/overfit detection
vcm_training/logging_utils.py         batch CSV, epoch history, curves, Comet
vcm_training/checkpoints.py           atomic best/last/resume
dcvc_rt/                             bundled DCVC-RT training architecture
scripts/bootstrap_upstream.sh         pin/fetch YOLOv5 v7.0 + yolov5s.pt
```


## Kaggle notebook

Dùng duy nhất:

```text
kaggle_train_30epoch_comet.ipynb
```

Notebook này chạy training tối đa 30 epoch trên 2 GPU, validation mỗi epoch,
early stopping, checkpoint best/last, batch logging, curves và Comet.

Các file report/audit nội bộ đã được loại khỏi repository để giữ source gọn.
