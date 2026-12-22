# YOLOv8n RK3588 USB 相机推理 + HTTP 查看：帧率优化记录 (2026-12-22)

## 最终结果（640x480 USB MJPG，yolov8n_int8_480.rknn @480x480）

| 指标 | 最初版本 | v3 (640) | 最终 v4 (480) |
|---|---:|---:|---:|
| 推理平均 FPS (短测) | ~35.8 | 62.8~63.8 | **79.0** |
| HTTP MJPEG FPS | ~31.5 | 47~58 | **约 68~72** (q55: 577帧/8.00s=72.1；启动后另测 542帧/8.00s=67.7) |
| POST 后处理 | ~19 ms | ~8.2 | **~3.9 ms** |
| NPU 单次调用（三路并发） | 27.8ms (单实例) | ~44ms | ~25ms |
| JPEG 平均字节 | ~44 KB(31fps时) | ~30KB | **~29 KB (q55, 原 q70 约35.5KB，-18%)** |

精度抽检（本项目原后处理 + coco128 128 张，简易 VOC AP@0.5 评估，仅作相对比较）：
- 640: 0.2239
- **480: 0.2194（相对 -2.0%）← 部署选用**
- 416: 0.2032（相对 -9.2%）
480 的精度损失很小、收益明显；416 已经撞到摄像头/流水线瓶颈，帧率不如 480。

## v4 新增改动（2026-12-22 下午）

1. **后处理进一步移入 C**：`dfl.c` 新增 `postprocess_candidates()`，一次 C 调用处理
   3 个尺度 9 个输出：类内 max + objectness 早筛 + DFL + 紧凑候选输出。
   Python 不再分配/拷贝/mask 8400×4 等大数组，只做 TopK / OpenCV NMS / 坐标反算。
   结果与原 v3 在 24 张图片上 24/24 完全一致（43 个框），POST 8.2→3.9ms。
2. **480x480 模型**：从 RKNN zoo 官方 yolov8n.onnx 改变输入尺寸为 480 后重新做
   i8 量化（数据集 rknn_model_zoo/datasets/COCO/coco_subset_20.txt），
   产出 `yolov8n_int8_480.rknn`；同样方法产出了 `yolov8n_int8_416.rknn`（未采用）。
   新增 `--input_size` 参数并动态构建 GRID_CACHE / _NUM_ANCHORS。
   preprocess 的缩放改为仅 >2x 才用 INTER_AREA。
3. **`--gil_ms`**：`sys.setswitchinterval()`，设为 1ms（默认 5ms）；480 下短测 77.0→79.0fps。
4. **HTTP 码率**：新增 `--jpeg_quality`；最终用 55（原70），单帧体积约降18%，
   HTTP 约72fps（480 pipeline 下）。
5. **NPU worker 独立大核试验（未采用）**：实现了 `--affinity_scope dedicated`
   （worker0/1/2 分别独占 CPU4/5/6，其余线程只能用其他核）。
   实测显著变慢：640 时 63.5→53.4 fps；480 时 79→33.6 fps。
   说明把这套 Python 流水线的其它线程赶到小核后，GIL/调度/输入供给的损失远大于
   独占大核带来的收益。因此默认仍用 `--affinity_scope all`（所有线程绑 CPU4-7）。
   代码保留该选项供实验，但推荐不要用。
6. 保留 `--rtsp_port 8554 --rtsp_bitrate 2000` 的 H264 硬编码 RTSP 推流选项（可选，
   默认未启用；HTTP 端通过降低 JPEG 质量/可选 --http_width/--http_height 控制码率）。

## 最早一轮 v3 的改动（仍然生效）
- 3 个单核 RKNN 实例并行（--cores 3），避免单个三核实例吞吐低。
- DFL 置信度早筛 decode_scale_filtered（已被 candidate C 路径直接覆盖）。
- HTTP MJPEG 去掉每帧 30ms 固定 sleep，改 Condition 新帧推送；无客户端不编码。
- 显示/编码事件驱动，仅新推理结果时重绘；FPS 窗口 maxlen 60→600。
- 修复系统问题：`/etc/update-motd.d/10-help-text` 原来每次 SSH 登录 source
  `/etc/init.d/boot_init.sh`，会 down/up eth0/eth1 + 改MAC，导致SSH登录时断网/失联。
  已改为无副作用；原文件备份 `/home/cat/backup_10-help-text.before_dsh_20261222`。

## 使用
```bash
cd ~/系统简介
./run_http.sh   # 默认: 480模型, cores=3, affinity_scope=all, gil_ms=1, jpeg_quality=55, HTTP 8080
# 后台:
setsid -f bash run_http.sh > /tmp/yolo_live.log 2>&1 < /dev/null
```
想回到 640 原精度：`./run_http.sh --model yolov8n_int8_official.rknn --input_size 640`。
改源码后运行 `./build_dfl.sh` 重新编译 dfl_core.so。

## 备注
- 摄像头在 12/22 凌晨重启后一直偏暗，当前白天画面有内容但照度低；实时 Det 仍为 0。
- RTSP 选项因时间未在 v4 下专门做客户端拉流验证，默认不开；HTTP 为主要查看方式。

## v5 额外相机读取线程（2026-12-22 23:03）
- 主程序新增 `--extra_cams auto`（或 `/dev/video22,/dev/video25`）和 `--extra_cam_fps 30`：
  一个 `extra_cameras_worker` 线程用 MppCamera 轮流读取多路额外相机，每 2 秒打印
  `[额外相机] video25: xx.x fps`，不送 NPU 推理，也不影响主路解码。
- 自动发现：按 sysfs name 含 `webcamproduct` 且 index=0 找采集节点，当前为 `/dev/video22`、`/dev/video25`。
- 当前接线实测：`/dev/video25`（USB2 bus2）可与主推理并行，28.6~29.5 fps；
  `/dev/video22`（和原相机同在 USB2 bus1）在主相机 640x480@120 运行时 `VIDIOC_STREAMON` 报
  `[Errno 28] No space left on device`（USB 总线带宽/供电限制），被跳过且不影响主服务。
- 把主相机停掉后两路新相机同时读：各 27.98 fps（MppCamera 640x480@30 请求）。
- 两个新相机为 `1d6c:0103 webcamproduct`，640x480 最高 30fps；原相机为 `05a3:9230`，640x480 最高120fps。
- 运维注意：新相机枚举后 `/dev/video25`、`/dev/video26` 曾为 root:root 600，需
  `sudo chgrp video /dev/video25 /dev/video26 && sudo chmod 660 ...` 才能让 cat 用户打开；
  重新插拔后如果又变 root-only，要再处理。两新相机序列号相同，不要用 by-id 区分。

## v5b 相机节点漂移修正（2026-12-22 23:09）
- 重新插拔/枚举后 video 编号发生变化：原 120fps 相机变为 `/dev/video21`，
  `/dev/video20` 变成新相机 webcamproduct；两个新相机枚举到 `/dev/video20`、`/dev/video23`
  （都在 bus2 hub 上，原相机在 bus1）。`--cam auto` 曾错误选中 `/dev/video20`（新相机，30fps）。
- 修复：`run_http.sh` 用稳定符号链接
  `--cam /dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0`（当前 -> video21）；
  `find_camera()` 自动优先 name 含 "HD USB Camera" 的 index=0 节点；
  `find_extra_cameras()` 用 realpath 排除主相机；`RKNN()` 初始化加了 `_RKNN_INIT_LOCK`，
  避免多线程同时构造 RKNN 时偶发 pkg_resources.RequirementParseError 导致一个 NPU worker 退出。
- 修正后重启（PID 1385179）：主相机协商 120fps，3 个 NPU worker 就绪，推理约 77-78 fps。
  `--extra_cams auto` 找到 `['/dev/video20', '/dev/video23']`，但两个新相机同在 bus2，
  只能先打开 video20（约 29 fps），video23 报 `[Errno 28] No space left on device` 被跳过；
  要同时读两路新相机需要把它们分到不同的 USB 控制器/供电 Hub。

## v5c 额外相机 15fps 尝试（2026-12-22 23:27）
- 按“每路15fps分带宽”的要求把 `--extra_cam_fps` 改为 15 并重启验证。
- 实测：`video20` 协商15fps并读到约 15.0fps；`/dev/video24` 仍然 `Errno 28 ENOSPC` 打不开。
- 还测过 30+15、15+15、25+25 等组合，第二路全部失败。原因：该相机 descriptor 只有一个等时 alternate setting（wMaxPacketSize 0x1400=3×1024 bytes/microframe），降帧率不会降低它的 UVC 带宽预留，所以无法靠分帧率让两路共用一个 USB2 控制器。

## v6 三路相机 + 额外相机 HTTP 原始流（2026-12-23 01:55）
- 额外相机 `--extra_cam_fps` 从 15 调到 25；`run_http.sh` 默认已改 25。
- `extra_cameras_worker` 打开成功后在 HTTP 服务器注册 `/extra/0`、`/extra/1` ...；
  只有存在客户端连接时才把该路原始帧编码成 JPEG（MPP JPEG，失败回退
  `cv2.imencode`）。额外相机不送 NPU 推理、不画检测框。
- 主 `/stream` 仍为主相机 + YOLO 检测框；`/` 现在同屏显示主相机和各额外相机
  原始画面；`/api/state` 增加 `extras` 列表。
- 用了 `_JPEG_ENC_LOCK` 串行化 MPP JPEG 的 encode/init/close，避免主 jpeg_worker
  和额外相机线程同时操作 MPP 编码器。
- 当前实测（主相机在 Type-C Bus7，extra 分别在 Bus5/Bus1）：
  `video20`、`video24` 各约 24.4–25.6 fps，主推理仍约 77–78 fps；HTTP `/extra/0`、
  `/extra/1` 各能正常拉到 MJPEG 帧。

## v7 三路相机全部 YOLO 识别（2026-12-23 02:10，取代 v6 的“额外只读原始流”）
- 主相机 + 两路额外相机共用同一组 3 个单核 RKNN worker，不再有“只读不识别”的额外相机线程。
- 每个相机一个独立读线程 `camera_worker(cam_id, cap, state, ...)`：读取 → preprocess →
  写入该相机自己的 `ready/latest_item` 槽（带 Condition）。主循环 round-robin 轮流取
  各路就绪帧送 `npu_input_queue`；每路最多 2 帧在途（`inflight < 2`），避免主相机因
  120fps 读得快而把两路 25/30fps 的额外相机挤没。
- `npu_worker` / `postprocess_worker` / result_queue 的元组都带 `cam_id`；结果按相机
  路由到各自的 `latest_frame/latest_detections`。输出/结果队列放大，避免旧实现的
  “满队列丢最旧”丢掉其它相机结果。结果 fid 不倒退才覆盖，避免乱序旧框闪烁。
- 每路有自己的 `display_state` 和 `jpeg_worker`：主相机 `/stream`、额外相机
  `/extra/0`、`/extra/1`；`/` 同屏三路。现在三路都经过 `draw()` 带检测框/FPS。
  `_JPEG_ENC_LOCK` 串行化 MPP JPEG init/encode/close。
- 额外相机请求帧率调为 30（否则共享 NPU 下只能到 ~21–24fps）。
- 实测（3 路，480 模型）：总推理约 85–95 fps；主相机约 30–41 fps，两路额外约 26–28 fps；
  日志同时打印 `分路FPS(1s)`。HTTP 三路 MJPEG 帧数/内容已验证正常。
