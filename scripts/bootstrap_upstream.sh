#!/usr/bin/env bash
# Backwards-compatible setup name. DCVC-RT source is now bundled in ./dcvc_rt;
# only YOLOv5 v7.0 + the public yolov5s weight need to be fetched.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD="$ROOT/third_party"
YOLO_REPO="$THIRD/yolov5"
YOLO_COMMIT="915bbf294bb74c859f0b41f1c23bc395014ea679"
mkdir -p "$THIRD" "$ROOT/weights"

test -f "$ROOT/dcvc_rt/src/models/video_model.py" || {
  echo "Bundled DCVC-RT source is missing: $ROOT/dcvc_rt" >&2
  exit 2
}

if [[ ! -d "$YOLO_REPO/.git" ]]; then
  git clone https://github.com/ultralytics/yolov5.git "$YOLO_REPO"
fi
git -C "$YOLO_REPO" fetch --all --tags
git -C "$YOLO_REPO" checkout --detach "$YOLO_COMMIT"

if [[ ! -s "$ROOT/weights/yolov5s.pt" ]]; then
  python - <<'PY' "$ROOT/weights/yolov5s.pt"
import sys, urllib.request
url = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt"
urllib.request.urlretrieve(url, sys.argv[1])
print("Downloaded", sys.argv[1])
PY
fi

cat <<MSG
Bundled DCVC-RT source: OK
YOLOv5 v7.0 source/weight: OK

Still required (not redistributed):
  $ROOT/weights/cvpr2025_image.pth.tar
  $ROOT/weights/cvpr2025_video.pth.tar
MSG
