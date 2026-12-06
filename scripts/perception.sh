#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

runtime="${EMBODIEDAR_RUNTIME:-$HOME/.local/share/embodied-ar/runtime}"
deps="$runtime/deps"
weights="$runtime/weights"
hunyuan="$runtime/hunyuan"
xfeat="$runtime/xfeat"
da3="$deps/Depth-Anything-3-3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src"
moge="$deps/MoGe-74fbce054ebed49800de42d0ad0e83495065719a"
utils="$deps/utils3d-moge-62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
cutie="$deps/Cutie-ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a"
export PYTHONPATH="$runtime/native:$hunyuan/src:$hunyuan/deps:$xfeat:$da3:$deps/da3-runtime:$deps:$moge:$utils:$cutie${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_CACHE="$weights/hub" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${EMBODIEDAR_OMP_THREADS:-2}" OPENBLAS_NUM_THREADS="${EMBODIEDAR_OMP_THREADS:-2}"

exec "${EMBODIEDAR_VISION_PYTHON:-$HOME/miniforge3/envs/drive/bin/python}" -u -m perception.service \
    --host 127.0.0.1 --port "${EMBODIEDAR_VISION_PORT:-18838}" \
    --weights "$weights/yolo11n-seg.pt" --device "${EMBODIEDAR_SEGMENT_DEVICE:-cuda:0}" \
    --depth-weights "$weights/moge-2-vits-normal.pt" --depth-device "${EMBODIEDAR_DEPTH_DEVICE:-cuda:1}" \
    --feature-weights "$xfeat/weights/xfeat.pt" \
    --joint-depth-dir "$weights/da3-large-1.1" --joint-depth-device "${EMBODIEDAR_JOINT_DEVICE:-cuda:0}" \
    --joint-depth-resolution "${EMBODIEDAR_JOINT_RESOLUTION:-448}" \
    --detail-context-dir "$runtime/detail" --detail-context-device "${EMBODIEDAR_DETAIL_CONTEXT_DEVICE:-cuda:1}" \
    --hidden-prior-dir "$runtime/superflex" --generative-prior-dir "$hunyuan" \
    --video-tracker-weights "$weights/cutie-small-mega.pth" --prompt-weights "$weights/sam2.1_t.pt" "$@"
