#!/bin/bash
cd "$(dirname "$0")"
# v4: 480x480 model + C candidate postprocess + 1ms GIL + JPEG quality 55 + shared big cores.
exec env PYTHONIOENCODING=utf-8 python3 -u main.py \
  --model yolov8n_int8_480.rknn --input_size 480 \
  --cam /dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0 \
  --width 640 --height 480 --cam_fps 120 \
  --cores 3 --affinity_scope all --gil_ms 1 --jpeg_quality 55 \
  --extra_cams auto --extra_cam_fps 15 \
  --no_display --http_port 8080 "$@"
