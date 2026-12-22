# RK3588 YOLOv8n USB Camera Inference + HTTP Streaming

鲁班猫 RK3588 开发板上运行的 YOLOv8n INT8 USB 相机实时推理与 HTTP(MJPEG) 查看程序。

## 硬件与软件环境

- 开发板：野火 LubanCat-5IO（RK3588）
- USB UVC 相机：MJPG，640x480 @120fps 请求
- 模型：YOLOv8n INT8 RKNN（RKNN-Toolkit2 2.3.2）
- 解码：Rockchip MPP 硬件 JPEG 解码 + RGA 颜色空间转换
- 推理：3 个单核 RKNN 实例并行（NPU Core0/1/2）
- 后处理：C 扩展（类内 max + objectness 早筛 + DFL + 紧凑候选），OpenCV NMS

## 主要特性

- USB 相机 → MPP 硬解 → RGA YUV→BGR → 预处理 → RKNN 推理 → C 后处理 → 绘制 → MPP JPEG 编码 → HTTP MJPEG
- 3 个 RKNN worker 真正并发，整体推理约 79 fps（480x480 输入）
- HTTP MJPEG 约 68–72 fps（640x480，JPEG 质量 55），新帧到达立即推送
- 无 HTTP 客户端时不会空转编码 JPEG
- 可选 RTSP/H264 推流：`--rtsp_port 8554 --rtsp_bitrate 2000`

## 快速开始

```bash
chmod +x run_http.sh build_dfl.sh
./run_http.sh
# 浏览器打开 http://<开发板IP>:8080/
```

后台运行：

```bash
setsid -f bash run_http.sh > /tmp/yolo_live.log 2>&1 < /dev/null
```

默认参数（见 `run_http.sh`）：480x480 模型、3 个 NPU 实例、全部线程绑大核 4-7、
GIL 切换间隔 1ms、JPEG 质量 55。

切换回 640 原模型（精度优先）：

```bash
./run_http.sh --model yolov8n_int8_official.rknn --input_size 640
```

修改 `main.py` / `dfl.c` 后重新编译 C 扩展：

```bash
./build_dfl.sh
```

## 性能与精度（实测）

| 配置 | 平均推理 FPS | HTTP MJPEG FPS | POST 耗时 |
|---|---:|---:|---:|
| 640x640（单三核实例，最初） | ~35.8 | ~31.5 | ~19 ms |
| 640x640（3 实例 + v4 C 后处理） | ~63.5 | 47–58 | ~8.5 ms → 6.7 ms |
| **480x480（默认部署）** | **~79** | **~68–72** | **~3.9 ms** |

COCO128（128 张，本项目原后处理 + 简易 VOC AP@0.5 评估，仅作相对比较）：

- 640：0.2239
- 480：0.2194（相对 -2.0%）
- 416：0.2032（相对 -9.2%，且帧率未再提升，故不采用）

降低输入分辨率会让小目标/远景目标更容易漏检；精度优先请用回 640 模型。

## 文件说明

| 文件 | 说明 |
|---|---|
| `main.py` | 主程序：采集、NPU 多实例、后处理、HTTP MJPEG/RTSP |
| `dfl.c` / `dfl_core.so` | C 后处理扩展（`postprocess_candidates` 等） |
| `mpp_camera.py` | V4L2 MJPG 抓帧 + MPP JPEG 解码 + RGA 转 BGR 流水线 |
| `mpp_jpeg_encoder.py` | MPP JPEG 硬编码（HTTP MJPEG 用） |
| `mpp_h264_encoder.py` / `rtsp_server.py` / `rtsp_stream.py` | 可选 H264 RTSP 推流 |
| `rga_cvt.c` / `rga_cvt.so` | RGA YUV→BGR888 C 扩展 |
| `run_http.sh` | 启动脚本（480 模型） |
| `build_dfl.sh` | 重新编译 dfl_core.so |
| `yolov8n_int8_480.rknn` | 默认 480x480 INT8 模型 |
| `yolov8n_int8_official.rknn` | 原 640x640 INT8 模型（精度优先） |
| `yolov8n_int8_416.rknn` | 实验用 416x416 模型（未采用） |
| `OPTIMIZATION_NOTES.md` | 详细优化记录、评测数据与坑 |
| `bench_*.py` / `verify_*.py` | NPU/后处理基准与验证脚本 |

## 依赖

开发板上需要已有的软件环境：`rknn-toolkit2` 2.3.2 Runtime、`opencv-python`、`numpy`、
Rockchip MPP (`librockchip_mpp.so`)、`librga` (`rga/im2d.h`)、gcc。
模型转换可在 RKNN Model Zoo 的 `examples/yolov8` 基础上进行；本仓库直接包含已转换好的 RKNN 模型。

## 说明

- 480/416 模型由 RKNN Model Zoo 官方 `yolov8n.onnx` 改输入尺寸后使用 `coco_subset_20` 量化得到。
- 详细优化过程、基准数据和性能取舍见 [OPTIMIZATION_NOTES.md](OPTIMIZATION_NOTES.md)。
## 额外 USB 相机读取 + HTTP 原始流

主程序支持 `--extra_cams auto` / `--extra_cam_fps 25`：额外相机用独立线程通过
MppCamera 读取（640x480），**不做 YOLO 推理/绘制**，并每 2 秒打印
`[额外相机]` 帧率。`run_http.sh` 默认 `--extra_cams auto --extra_cam_fps 25`。

HTTP（默认 8080）：

- `/stream`：主相机 + YOLO 检测框（原功能不变）
- `/extra/0`、`/extra/1` …：额外相机的原始 MJPEG 画面（无检测框）
- `/`：同时显示主识别画面 + 各额外相机原始画面
- `/api/state`：返回 `cam` 与 `extras` 列表（序号/设备）

额外相机流只在有 HTTP 客户端连接时才编码（MPP JPEG，失败回退 OpenCV），
没有客户端时只读帧统计，不占用编码资源。


注：多相机时 /dev/videoN 编号会漂移，run_http.sh 已把主相机固定为原 HD USB Camera 的 by-id 符号链接，不会误用新相机。
