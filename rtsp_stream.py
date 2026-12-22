#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTSP 单路视频流拉取脚本

从 RTSP 流地址拉取视频流，逐帧读取并处理。
默认地址: rtsp://127.0.0.1:8554/stream

支持:
  - 命令行指定流地址
  - 断线自动重连
  - 实时帧率统计
  - 自定义帧处理回调（process_frame）
"""

import sys
import time
import argparse
import threading

import cv2

# 默认 RTSP 流地址
DEFAULT_RTSP_URL = "rtsp://127.0.0.1:8554/stream"

# 是否开启本地显示窗口
SHOW_WINDOW = False

# 帧处理开关
ENABLE_FRAME_PROCESS = False


def process_frame(frame):
    """
    帧处理回调：对每一帧做业务处理（如识别、保存等）。

    在此函数内实现你的具体逻辑，例如：
      - cv2.imwrite(...) 保存图像
      - 送入模型推理
      - 图像预处理

    参数:
        frame: BGR 格式的 numpy 图像帧
    """
    # 示例：不做任何处理，直接返回
    return frame


def connect_capture(url):
    """
    建立 RTSP 连接，返回 cv2.VideoCapture 对象。

    针对 RTSP 流设置缓冲区，降低延迟。

    说明：
    - 默认用 OpenCV 自动后端（不强制 FFmpeg，兼容性最好）。
    - 可选：若网络环境 UDP 丢包严重，可在 url 上手动加 ?rtsp_transport=tcp
      强制 TCP 传输（例如 rtsp://ip:8554/stream?rtsp_transport=tcp）。
    """
    cap = cv2.VideoCapture(url)
    # 设置底层缓冲区大小，减少延迟
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def run(url, max_reconnect=0, frame_interval=0.0):
    """
    主循环：拉取单路 RTSP 流并处理。

    参数:
        url: RTSP 流地址
        max_reconnect: 最大重连次数，0 表示无限重连
        frame_interval: 帧间间隔（秒），0 表示不限制
    """
    print("=" * 60)
    print("RTSP 单路拉流脚本启动")
    print(f"流地址: {url}")
    print("=" * 60)

    cap = connect_capture(url)
    reconnect_count = 0

    if not cap.isOpened():
        print(f"✗ 无法打开 RTSP 流: {url}")
        return False

    # 帧率统计
    frame_count = 0
    fps = 0.0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print(f"[警告] 读取帧失败，准备重连... (第 {reconnect_count + 1} 次)")
                reconnect_count += 1
                cap.release()

                # 判断是否超过最大重连次数
                if max_reconnect > 0 and reconnect_count > max_reconnect:
                    print(f"✗ 超过最大重连次数 ({max_reconnect})，退出")
                    return False

                time.sleep(2)
                cap = connect_capture(url)
                if not cap.isOpened():
                    print("✗ 重连失败，继续尝试...")
                    continue
                print("✓ 重连成功")
                continue

            # 帧处理
            if ENABLE_FRAME_PROCESS:
                frame = process_frame(frame)

            # 显示
            if SHOW_WINDOW:
                cv2.imshow("RTSP Stream", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("用户按下 q，退出")
                    break

            # 帧率统计
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                print(f"[状态] 帧率: {fps:.2f} FPS, 累计帧数: {frame_count}")
                frame_count = 0
                start_time = time.time()

            # 帧间间隔控制
            if frame_interval > 0:
                time.sleep(frame_interval)

    except KeyboardInterrupt:
        print("\n用户中断，退出")
    finally:
        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()

    return True


def main():
    parser = argparse.ArgumentParser(description="RTSP 单路视频流拉取脚本")
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_RTSP_URL,
        help=f"RTSP 流地址 (默认: {DEFAULT_RTSP_URL})",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="开启本地显示窗口 (需 GUI 环境)",
    )
    parser.add_argument(
        "--max-reconnect",
        type=int,
        default=0,
        help="最大重连次数，0 表示无限重连 (默认: 0)",
    )
    parser.add_argument(
        "--frame-interval",
        type=float,
        default=0.0,
        help="帧间间隔秒数，0 表示不限制 (默认: 0)",
    )
    args = parser.parse_args()

    global SHOW_WINDOW
    SHOW_WINDOW = args.show

    success = run(
        url=args.url,
        max_reconnect=args.max_reconnect,
        frame_interval=args.frame_interval,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
