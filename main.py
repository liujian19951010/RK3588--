#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLOv8n INT8 RK3588 三核高速摄像头推理 (DFL优化版)
====================================================

优化：
1. DFL 提前过滤低分 anchor，只计算高分区域
2. 逐通道计算避免 OOM
3. 帧率计算修复

使用:
    python3 main.py --model yolov8n_int8_official.rknn --no_display --http_port 8080
    (默认采集 640x480 @120fps)
"""

import os

# 关键：后处理是单线程串行（POST_WORKERS=1），必须限制 numpy/OpenBLAS/OpenMP
# 的线程池为 1。否则 numpy 的 max/argmax/transpose 与 dfl_core.so 的 OpenMP
# 各自开满 8 线程，和采集/MPP解码/HTTP编码线程互踩，POST 从 ~3ms 暴涨到 ~45ms。
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import time
import json
import cv2
import numpy as np
import threading
import argparse
import gc
import re
import collections
import socket
import ctypes
import sys

from queue import Queue, Empty, Full
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from rknn.api import RKNN

try:
    from mpp_camera import MppCamera
    MPP_AVAILABLE = True
except Exception as e:
    MPP_AVAILABLE = False
    print(f"[!] MPP 硬解码不可用: {e}")

try:
    from mpp_h264_encoder import MppH264Encoder
    H264_AVAILABLE = True
except Exception as e:
    H264_AVAILABLE = False
    print(f"[!] MPP H264 硬编码不可用: {e}")

try:
    from mpp_jpeg_encoder import MppJpegEncoder
    JPEG_ENC_AVAILABLE = True
except Exception as e:
    JPEG_ENC_AVAILABLE = False
    print(f"[!] MPP JPEG 硬编码不可用: {e}")

try:
    from rtsp_server import RtspServer
    RTSP_AVAILABLE = True
except Exception as e:
    RTSP_AVAILABLE = False
    print(f"[!] RTSP 服务器不可用: {e}")


# ============================================================
# 配置
# ============================================================

MODEL_SIZE = 640
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
WARMUP = 10
LOG_INTERVAL = 2.0
STRIDES = ((8, 8), (16, 16), (32, 32))

# NMS 前 Top-K 截断
TOP_K = 500

# 后处理线程数：单 NPU 实例时只需 1 个（推理与 POST 已是两条流水线）。
# 用 3 个线程会与 numpy 内部 OpenMP 线程池互踩，反而让 POST 暴涨到 ~45ms。
POST_WORKERS = 1

# DFL 提前过滤阈值（低于此值的 anchor 跳过 DFL 计算）
DFL_SCORE_THRESH = 0.1

# 方案 2b：DFL 使用 float16 计算（激进优化，减少内存带宽，精度略有损失）
USE_F16_DFL = True

# 方案 2a：高分 anchor 占比低于此值时走逐像素稀疏计算
DFL_SPARSE_RATIO = 0.06

# DFL C 扩展的 OpenMP 线程数。实测（bench_dfl.py）：
#   独占 CPU 时 4 线程最优(2.4ms)，但在真实多线程程序里 4 线程会与
#   MPP解码/YUV转换/采集/HTTP编码线程抢 8 核，频繁切换导致 DFL 从
#   2.4ms 暴涨到 16ms。设 2 线程在竞争环境下更稳定（避免饿死采集线程）。
DFL_OMP_THREADS = 2

# POST 细分耗时统计（诊断用）
_POST_STAGE_TIMES = {"dfl": 0.0, "transpose": 0.0, "nms": 0.0, "count": 0}


# ============================================================
# COCO classes
# ============================================================

CLASSES = (
    "person", "bicycle", "car", "motorbike", "aeroplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "sofa",
    "pottedplant", "bed", "diningtable", "toilet", "tvmonitor",
    "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
)

COLORS = [
    (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
    (0, 255, 255), (255, 255, 0), (128, 0, 255), (255, 0, 128),
]


# ============================================================
# DFL 预计算常量
# ============================================================

DFL_MC = 16
DFL_PROJ = np.arange(DFL_MC, dtype=np.float32).reshape(1, 1, DFL_MC, 1, 1)

GRID_CACHE = {}


def _build_grid_cache(size):
    """按实际模型输入分辨率构建 numpy 回退路径要用的网格缓存。"""
    GRID_CACHE.clear()
    for stride in (8, 16, 32):
        _gw = size // stride
        col, row = np.meshgrid(
            np.arange(_gw, dtype=np.float32),
            np.arange(_gw, dtype=np.float32)
        )
        col = col.reshape(1, 1, _gw, _gw)
        row = row.reshape(1, 1, _gw, _gw)
        GRID_CACHE[_gw] = np.concatenate((col, row), axis=1)


_build_grid_cache(MODEL_SIZE)


# ============================================================
# DFL 计算 - 方案二(稀疏+float16) + 方案三(C 扩展)
# ============================================================

# 方案三：C 扩展加载（dfl_core.so，编译自 dfl.c）
_DFL_C_AVAILABLE = False
_dfl_c_func = None
_dfl_c_func_mask = None
_decode_scale_func = None
_decode_scale_filtered_func = None
_postprocess_candidates_func = None
_ctypes_c_void_p = None
_ctypes_c_int32_p = None
_omp_set_num_threads = None
_RKNN_INIT_LOCK = threading.Lock()
_JPEG_ENC_LOCK = threading.Lock()


def pin_big_cores(spec="4-7"):
    """把进程绑到 RK3588 大核 (Cortex-A76 = cpu4-7)。
    实测：绑大核后 POST 从 ~48ms 降到 ~19ms，端到端延迟 300ms -> 60ms。
    spec 为空或 none 时不绑核。返回实际绑定的核列表，失败返回 None。"""
    if not spec or spec.lower() in ("none", "off", "0"):
        return None
    try:
        want = set()
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                want.update(range(int(a), int(b) + 1))
            else:
                want.add(int(part))
        avail = os.sched_getaffinity(0)
        target = want & avail
        if not target:
            return None
        os.sched_setaffinity(0, target)
        return sorted(target)
    except Exception as e:
        print(f"[!] 绑核失败: {e}")
        return None


def _parse_cpu_spec(spec):
    """'4-7' / '4,5,6' -> [4,5,6,7]"""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _load_dfl_c():
    """尝试加载编译好的 dfl_core.so，失败则保持纯 Python 路径"""
    global _DFL_C_AVAILABLE, _dfl_c_func, _dfl_c_func_mask, _decode_scale_func
    global _decode_scale_filtered_func
    global _postprocess_candidates_func
    global _ctypes_c_void_p, _ctypes_c_int32_p, _omp_set_num_threads
    try:
        import ctypes
        _ctypes_c_void_p = ctypes.c_void_p
        _ctypes_c_int32_p = ctypes.POINTER(ctypes.c_int32)
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dfl_core.so")
        if not os.path.isfile(so_path):
            print("[!] 未找到 dfl_core.so（可执行 bash build_dfl.sh 编译），DFL 走纯 Python")
            return
        lib = ctypes.CDLL(so_path)
        lib.dfl_forward.restype = None
        lib.dfl_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _dfl_c_func = lib.dfl_forward

        # 稀疏版：只对 ys/xs 指定的像素做 DFL（mask 稀疏时快一个数量级）
        if hasattr(lib, "dfl_forward_mask"):
            lib.dfl_forward_mask.restype = None
            lib.dfl_forward_mask.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                _ctypes_c_int32_p, _ctypes_c_int32_p, ctypes.c_int,
            ]
            _dfl_c_func_mask = lib.dfl_forward_mask

        # 融合解码：DFL + 网格还原 + 分类 max/argmax 一次扫完
        if hasattr(lib, "decode_scale"):
            lib.decode_scale.restype = None
            lib.decode_scale.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, _ctypes_c_int32_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            _decode_scale_func = lib.decode_scale

        # 带置信度早筛的融合解码：先算 class max * objectness，低于阈值的
        # anchor 跳过 64 通道 DFL softmax（与旧 decode_scale 结果等价）。
        if hasattr(lib, "decode_scale_filtered"):
            lib.decode_scale_filtered.restype = None
            lib.decode_scale_filtered.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, _ctypes_c_int32_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_float,
            ]
            _decode_scale_filtered_func = lib.decode_scale_filtered

        # 完整解码+早筛+紧凑候选输出（3 个尺度一次 C 调用，消除 Python 侧
        # 大数组分配/拷贝/mask 开销；NMS 仍在 Python 调用 OpenCV 做，语义不变）。
        if hasattr(lib, "postprocess_candidates"):
            lib.postprocess_candidates.restype = ctypes.c_int
            lib.postprocess_candidates.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p, ctypes.c_void_p, _ctypes_c_int32_p,
                ctypes.c_int, ctypes.c_float,
            ]
            _postprocess_candidates_func = lib.postprocess_candidates

        # 加载 libgomp 的 omp_set_num_threads，调用 DFL 前临时多核加速
        try:
            gomp = ctypes.CDLL("libgomp.so.1")
            gomp.omp_set_num_threads.argtypes = [ctypes.c_int]
            _omp_set_num_threads = gomp.omp_set_num_threads
        except Exception:
            _omp_set_num_threads = None

        _DFL_C_AVAILABLE = True
        print("[*] DFL C 扩展已加载 (OpenMP 多核加速)")
    except Exception as e:
        _DFL_C_AVAILABLE = False
        print(f"[!] DFL C 扩展加载失败，走纯 Python: {e}")


def _with_omp_threads(fn):
    """装饰器：临时把 OpenMP 线程设为 DFL_OMP_THREADS，执行完恢复为 1。

    注意：不再在每次调用时频繁切换（旧版 4→1→4→1 会触发 libgomp 线程池
    反复重建）。改为启动时设置一次基准值，DFL 调用期间短暂切换，
    但线程池复用同一批线程，无重建开销。
    """
    def wrapper(*args, **kwargs):
        if _omp_set_num_threads is not None:
            _omp_set_num_threads(DFL_OMP_THREADS)
        try:
            return fn(*args, **kwargs)
        finally:
            if _omp_set_num_threads is not None:
                _omp_set_num_threads(1)
    return wrapper


@_with_omp_threads
def _dfl_c_forward(position):
    """调用 C 扩展: position (1, 64, H, W) -> (1, 4, H, W)"""
    n, _c, h, w = position.shape
    if not position.flags["C_CONTIGUOUS"]:
        position = np.ascontiguousarray(position, dtype=np.float32)
    result = np.empty((n, 4, h, w), dtype=np.float32)
    _dfl_c_func(
        position.ctypes.data_as(_ctypes_c_void_p),
        result.ctypes.data_as(_ctypes_c_void_p),
        n, h, w,
    )
    return result


@_with_omp_threads
def _dfl_c_forward_mask(position, ys, xs):
    """稀疏 DFL：只算 ys/xs 指定的像素，其余为 0。position (1, 64, H, W)。"""
    n, _c, h, w = position.shape
    if not position.flags["C_CONTIGUOUS"]:
        position = np.ascontiguousarray(position, dtype=np.float32)
    ys = np.ascontiguousarray(ys, dtype=np.int32)
    xs = np.ascontiguousarray(xs, dtype=np.int32)
    result = np.zeros((n, 4, h, w), dtype=np.float32)
    _dfl_c_func_mask(
        position.ctypes.data_as(_ctypes_c_void_p),
        result.ctypes.data_as(_ctypes_c_void_p),
        n, h, w,
        ys.ctypes.data_as(_ctypes_c_int32_p),
        xs.ctypes.data_as(_ctypes_c_int32_p),
        len(ys),
    )
    return result


def _dfl_fast(position):
    """
    极简 DFL - 逐通道计算避免 OOM
    方案 2b：可选 float16 计算减少内存带宽
    输入: position shape (1, 64, H, W)
    输出: (1, 4, H, W)
    """
    n, c, h, w = position.shape
    mc = c // 4  # 16

    if USE_F16_DFL:
        position = np.ascontiguousarray(position, dtype=np.float16)
    else:
        position = np.ascontiguousarray(position)

    # 原地 reshape，不拷贝
    x = position.reshape(n, 4, mc, h, w)

    # 预分配结果
    result = np.empty((n, 4, h, w), dtype=np.float32)
    weights = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)

    for ni in range(n):
        for ci in range(4):
            # 取当前通道的 16 个值 (mc, h, w)
            slice_data = x[ni, ci]  # shape (16, h, w)

            # 找最大值（数值稳定）
            x_max = np.max(slice_data, axis=0, keepdims=True)  # (1, h, w)

            # softmax
            x_exp = np.exp(slice_data - x_max)  # (16, h, w)
            sum_exp = np.sum(x_exp, axis=0, keepdims=True)  # (1, h, w)

            # 加权求和
            weighted = np.sum(x_exp * weights[0, 0], axis=0)  # (h, w)
            result[ni, ci] = weighted / sum_exp[0]

    return result


def _dfl_fast_v2(position, score_mask):
    """
    方案 2a：只对 score_mask 为 True 的像素做 DFL（向量化，无 Python 逐像素循环）
    输入: position (1, 64, H, W), score_mask (H, W) bool
    输出: (1, 4, H, W)
    """
    n, c, h, w = position.shape
    mc = c // 4
    result = np.zeros((n, 4, h, w), dtype=np.float32)

    ys, xs = np.where(score_mask)
    if len(ys) == 0:
        return result

    # 一次性提取所有高分位置的 64 个值 (64, N)，再拆成 (4, 16, N)
    pixels = np.ascontiguousarray(position[0, :, ys, xs])  # (64, N)
    pixels = pixels.reshape(4, mc, -1)  # (4, 16, N)
    weights = np.arange(mc, dtype=np.float32).reshape(1, mc, 1)  # (1, 16, 1)

    if USE_F16_DFL:
        pixels = pixels.astype(np.float16)

    for ci in range(4):
        p = pixels[ci]  # (16, N)
        p_max = np.max(p, axis=0, keepdims=True)  # (1, N)
        e = np.exp(p - p_max)  # (16, N)
        s = np.sum(e, axis=0, keepdims=True)  # (1, N)
        result[0, ci, ys, xs] = (np.sum(e * weights[0], axis=0) / s[0]).astype(np.float32)

    return result


def dfl_optimized(position, obj_scores=None, threshold=0.25):
    """
    优化版 DFL：
    - 方案三：C 扩展优先（已编译 dfl_core.so 时）
    - 方案 2a：高分 anchor 稀疏时只算这些像素（向量化）
    - 有分数时按覆盖率选择：稀疏计算 / 区域裁剪 / 全图
    - 方案 2b：全图与裁剪计算可选 float16
    """
    n, c, h, w = position.shape

    # 方案三：C 扩展（有稀疏 mask 且分数稀疏时只算高分像素，否则全图）
    if _DFL_C_AVAILABLE:
        if obj_scores is not None:
            mask = obj_scores[0, 0] > threshold
            if not np.any(mask):
                return np.zeros((n, 4, h, w), dtype=np.float32)
            ys, xs = np.where(mask)
            # 高分 anchor 稀疏时，只算这些像素；否则全图（避免 mask 版开销反超）
            if _dfl_c_func_mask is not None and len(ys) / float(h * w) < DFL_SPARSE_RATIO:
                return _dfl_c_forward_mask(position, ys, xs)
        return _dfl_c_forward(position)

    if obj_scores is not None:
        # obj_scores shape: (1, 1, h, w)
        mask = obj_scores[0, 0] > threshold

        if not np.any(mask):
            return np.zeros((n, 4, h, w), dtype=np.float32)

        ys, xs = np.where(mask)

        # 方案 2a：高分 anchor 很稀疏时，逐像素计算比全图快得多
        if len(ys) / float(h * w) < DFL_SPARSE_RATIO:
            return _dfl_fast_v2(position, mask)

        # 找出包含有效区域的边界框（膨胀 2 像素确保边缘）
        y_min = max(0, ys.min() - 2)
        y_max = min(h, ys.max() + 3)
        x_min = max(0, xs.min() - 2)
        x_max = min(w, xs.max() + 3)

        # 检查是否几乎覆盖整个图
        area_ratio = (y_max - y_min) * (x_max - x_min) / (h * w)
        if area_ratio > 0.8:
            # 覆盖太多，直接全图计算反而更快
            return _dfl_fast(position)

        # 只处理感兴趣区域
        position_cropped = position[:, :, y_min:y_max, x_min:x_max]
        result_cropped = _dfl_fast(position_cropped)

        # 放回原图
        result = np.zeros((n, 4, h, w), dtype=np.float32)
        result[:, :, y_min:y_max, x_min:x_max] = result_cropped
        return result

    return _dfl_fast(position)


# ============================================================
# 优化版 Letterbox
# ============================================================

def preprocess(frame):
    h, w = frame.shape[:2]
    scale = min(MODEL_SIZE / w, MODEL_SIZE / h)
    nw = int(w * scale)
    nh = int(h * scale)
    # 实测在 RK3588 上 640x480→480x360 的 INTER_AREA 需要 ~7ms/帧，
    # 而 INTER_LINEAR 只要 ~1-2ms；只有大幅缩小(>2x)时才用 AREA。
    interp = cv2.INTER_AREA if (nw * 2 < w or nh * 2 < h) else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas = np.full((MODEL_SIZE, MODEL_SIZE, 3), 114, dtype=np.uint8)
    dx = (MODEL_SIZE - nw) // 2
    dy = (MODEL_SIZE - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas[None, :, :, :], scale, dx, dy, w, h


# ============================================================
# 优化版 Box decode
# ============================================================

def box_process(position, stride_h, stride_w, score_out=None):
    grid_h, grid_w = position.shape[2:4]
    grid = GRID_CACHE[grid_w]
    stride = np.array([stride_w, stride_h], dtype=np.float32).reshape(1, 2, 1, 1)
    
    # 使用优化版 DFL，传入 score_out 实现提前过滤
    position = dfl_optimized(position, obj_scores=score_out, threshold=DFL_SCORE_THRESH)
    
    box_xy1 = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    return np.concatenate((box_xy1 * stride, box_xy2 * stride), axis=1)


# ============================================================
# NMS（cv2.dnn.NMSBoxes，C++ 实现）
# ============================================================

def numpy_nms(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return np.array([], dtype=np.int32)

    boxes_xywh = np.empty_like(boxes, dtype=np.float32)
    boxes_xywh[:, 0] = (boxes[:, 0] + boxes[:, 2]) * 0.5
    boxes_xywh[:, 1] = (boxes[:, 1] + boxes[:, 3]) * 0.5
    boxes_xywh[:, 2] = boxes[:, 2] - boxes[:, 0]
    boxes_xywh[:, 3] = boxes[:, 3] - boxes[:, 1]

    keep = cv2.dnn.NMSBoxes(
        boxes_xywh.tolist(),
        scores.tolist(),
        iou_thresh,
        iou_thresh
    )

    if keep is None or len(keep) == 0:
        return np.array([], dtype=np.int32)

    return np.asarray(keep, dtype=np.int32).reshape(-1)


# ============================================================
# 优化版后处理
# ============================================================

_NUM_ANCHORS = 84 * 84 + 42 * 42 + 21 * 21  # 稍微扩大缓冲区


def _postprocess_fast_c(outputs, scale, dx, dy, original_w, original_h):
    """全 C 解码+阈值筛选+紧凑候选输出；Python 只做 TopK / OpenCV NMS / 反算。"""
    ptrs = (ctypes.c_void_p * 9)()
    dims = (ctypes.c_int * 6)()
    ncls = 80
    for i in range(3):
        box_out = outputs[i * 3]
        cls_out = outputs[i * 3 + 1]
        score_out = outputs[i * 3 + 2]
        if not box_out.flags["C_CONTIGUOUS"]:
            box_out = np.ascontiguousarray(box_out, dtype=np.float32)
        if not cls_out.flags["C_CONTIGUOUS"]:
            cls_out = np.ascontiguousarray(cls_out, dtype=np.float32)
        if not score_out.flags["C_CONTIGUOUS"]:
            score_out = np.ascontiguousarray(score_out, dtype=np.float32)
        ncls = cls_out.shape[1]
        ptrs[i * 3] = box_out.ctypes.data
        ptrs[i * 3 + 1] = cls_out.ctypes.data
        ptrs[i * 3 + 2] = score_out.ctypes.data
        dims[i * 2] = box_out.shape[2]
        dims[i * 2 + 1] = box_out.shape[3]

    boxes = np.empty((_NUM_ANCHORS, 4), dtype=np.float32)
    scores = np.empty((_NUM_ANCHORS,), dtype=np.float32)
    classes = np.empty((_NUM_ANCHORS,), dtype=np.int32)
    t0 = time.perf_counter()
    count = _postprocess_candidates_func(
        ptrs, dims,
        boxes.ctypes.data_as(_ctypes_c_void_p),
        scores.ctypes.data_as(_ctypes_c_void_p),
        classes.ctypes.data_as(_ctypes_c_int32_p),
        int(ncls), float(OBJ_THRESH),
    )
    t1 = time.perf_counter()
    _POST_STAGE_TIMES["dfl"] = _POST_STAGE_TIMES.get("dfl", 0.0) + (t1 - t0)
    _POST_STAGE_TIMES["count"] = _POST_STAGE_TIMES.get("count", 0) + 1
    if count <= 0:
        return []

    boxes = boxes[:count]
    scores = scores[:count]
    classes = classes[:count]
    if count > TOP_K:
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        boxes = boxes[top_idx]
        scores = scores[top_idx]
        classes = classes[top_idx]

    offsets = classes.astype(np.float32) * (MODEL_SIZE + 1)
    boxes_nms = boxes.copy()
    boxes_nms[:, 0] += offsets
    boxes_nms[:, 1] += offsets
    boxes_nms[:, 2] += offsets
    boxes_nms[:, 3] += offsets

    keep = numpy_nms(boxes_nms, scores, NMS_THRESH)
    if keep.size == 0:
        return []

    boxes = boxes[keep]
    scores = scores[keep]
    classes = classes[keep]
    x1 = np.clip((boxes[:, 0] - dx) / scale, 0, original_w)
    y1 = np.clip((boxes[:, 1] - dy) / scale, 0, original_h)
    x2 = np.clip((boxes[:, 2] - dx) / scale, 0, original_w)
    y2 = np.clip((boxes[:, 3] - dy) / scale, 0, original_h)
    return [
        (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]),
         float(scores[i]), int(classes[i]))
        for i in range(len(boxes))
    ]


def postprocess(outputs, scale, dx, dy, original_w, original_h):
    if _postprocess_candidates_func is not None:
        return _postprocess_fast_c(outputs, scale, dx, dy, original_w, original_h)
    boxes = np.empty((_NUM_ANCHORS, 4), dtype=np.float32)
    object_scores = np.empty((_NUM_ANCHORS,), dtype=np.float32)
    class_scores = np.empty((_NUM_ANCHORS,), dtype=np.float32)
    classes = np.empty((_NUM_ANCHORS,), dtype=np.int32)

    _t = {}
    _t0 = time.perf_counter()

    offset = 0
    for i in range(3):
        box_out = outputs[i * 3]
        cls_out = outputs[i * 3 + 1]
        score_out = outputs[i * 3 + 2]
        stride_h, stride_w = STRIDES[i]

        n, _, h, w = box_out.shape
        hw = h * w

        if _decode_scale_filtered_func is not None:
            # 方案四·优化：C 融合解码 + 置信度早筛。
            # 先求类别最大分，best*objectness 不足 OBJ_THRESH 的 anchor
            # 直接跳过 DFL softmax；只有极少数候选框需要计算 DFL。
            if not box_out.flags["C_CONTIGUOUS"]:
                box_out = np.ascontiguousarray(box_out, dtype=np.float32)
            if not cls_out.flags["C_CONTIGUOUS"]:
                cls_out = np.ascontiguousarray(cls_out, dtype=np.float32)
            if not score_out.flags["C_CONTIGUOUS"]:
                score_out = np.ascontiguousarray(score_out, dtype=np.float32)
            _bx = np.empty((hw, 4), dtype=np.float32)
            _sc = np.empty((hw,), dtype=np.float32)
            _cl = np.empty((hw,), dtype=np.int32)
            _decode_scale_filtered_func(
                box_out.ctypes.data_as(_ctypes_c_void_p),
                cls_out.ctypes.data_as(_ctypes_c_void_p),
                score_out.ctypes.data_as(_ctypes_c_void_p),
                _bx.ctypes.data_as(_ctypes_c_void_p),
                _sc.ctypes.data_as(_ctypes_c_void_p),
                _cl.ctypes.data_as(_ctypes_c_int32_p),
                h, w, stride_h, stride_w, cls_out.shape[1],
                float(OBJ_THRESH),
            )
            boxes[offset:offset + hw] = _bx
            class_scores[offset:offset + hw] = _sc
            classes[offset:offset + hw] = _cl
            object_scores[offset:offset + hw] = score_out.reshape(-1)
            _t1 = time.perf_counter()
            _t["dfl"] = _t.get("dfl", 0.0) + (_t1 - _t0)
            _t0 = _t1
            offset += hw
            continue

        if _decode_scale_func is not None:
            # 旧版 C 融合解码（全量 DFL，保留作兼容回退）
            if not box_out.flags["C_CONTIGUOUS"]:
                box_out = np.ascontiguousarray(box_out, dtype=np.float32)
            if not cls_out.flags["C_CONTIGUOUS"]:
                cls_out = np.ascontiguousarray(cls_out, dtype=np.float32)
            _bx = np.empty((hw, 4), dtype=np.float32)
            _sc = np.empty((hw,), dtype=np.float32)
            _cl = np.empty((hw,), dtype=np.int32)
            _decode_scale_func(
                box_out.ctypes.data_as(_ctypes_c_void_p),
                cls_out.ctypes.data_as(_ctypes_c_void_p),
                _bx.ctypes.data_as(_ctypes_c_void_p),
                _sc.ctypes.data_as(_ctypes_c_void_p),
                _cl.ctypes.data_as(_ctypes_c_int32_p),
                h, w, stride_h, stride_w, cls_out.shape[1],
            )
            boxes[offset:offset + hw] = _bx
            class_scores[offset:offset + hw] = _sc
            classes[offset:offset + hw] = _cl
            object_scores[offset:offset + hw] = score_out.reshape(-1)
            _t1 = time.perf_counter()
            _t["dfl"] = _t.get("dfl", 0.0) + (_t1 - _t0)
            _t0 = _t1
            offset += hw
            continue

        # 回退：numpy 路径（传入 score_out 给 box_process 实现 DFL 提前过滤）
        b = box_process(box_out, stride_h, stride_w, score_out=score_out)
        _t1 = time.perf_counter()
        _t["dfl"] = _t.get("dfl", 0.0) + (_t1 - _t0)

        b = b.reshape(n, 4, hw).transpose(0, 2, 1).reshape(-1, 4)

        boxes[offset:offset + hw] = b
        # 转 NHWC 连续布局后按 axis=1 reduce（缓存友好；实测 transpose≈0.1ms，
        # 而原 NCHW 上 axis=0 跨行 reduce 达 13-18ms）
        cls_nhwc = cls_out.transpose(0, 2, 3, 1).reshape(-1, 80)
        class_scores[offset:offset + hw] = cls_nhwc.max(axis=1)
        classes[offset:offset + hw] = cls_nhwc.argmax(axis=1)
        object_scores[offset:offset + hw] = score_out.reshape(-1)
        offset += hw

        _t2 = time.perf_counter()
        _t["transpose"] = _t.get("transpose", 0.0) + (_t2 - _t1)
        _t0 = _t2

    # 只保留实际填充的 anchor：缓冲区按 9261 预分配但实际只有 8400，
    # 尾部未初始化内存会被 mask 选中，产生 (0,0,0,0) 的假框和 inf 分数。
    boxes = boxes[:offset]
    object_scores = object_scores[:offset]
    class_scores = class_scores[:offset]
    classes = classes[:offset]

    combined_scores = class_scores * object_scores

    for kk, vv in _t.items():
        _POST_STAGE_TIMES[kk] = _POST_STAGE_TIMES.get(kk, 0.0) + vv
    _POST_STAGE_TIMES["count"] = _POST_STAGE_TIMES.get("count", 0) + 1

    mask = combined_scores >= OBJ_THRESH
    if not np.any(mask):
        return []

    boxes = boxes[mask]
    scores = combined_scores[mask]
    classes = classes[mask]

    if len(scores) > TOP_K:
        top_idx = np.argpartition(scores, -TOP_K)[-TOP_K:]
        boxes = boxes[top_idx]
        scores = scores[top_idx]
        classes = classes[top_idx]

    offsets = classes.astype(np.float32) * (MODEL_SIZE + 1)
    boxes_nms = boxes.copy()
    boxes_nms[:, 0] += offsets
    boxes_nms[:, 1] += offsets
    boxes_nms[:, 2] += offsets
    boxes_nms[:, 3] += offsets

    _t3 = time.perf_counter()
    keep = numpy_nms(boxes_nms, scores, NMS_THRESH)
    _t4 = time.perf_counter()
    _t["nms"] = _t.get("nms", 0.0) + (_t4 - _t3)

    if keep.size == 0:
        return []

    boxes = boxes[keep]
    scores = scores[keep]
    classes = classes[keep]

    x1 = np.clip((boxes[:, 0] - dx) / scale, 0, original_w)
    y1 = np.clip((boxes[:, 1] - dy) / scale, 0, original_h)
    x2 = np.clip((boxes[:, 2] - dx) / scale, 0, original_w)
    y2 = np.clip((boxes[:, 3] - dy) / scale, 0, original_h)

    return [
        (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]),
         float(scores[i]), int(classes[i]))
        for i in range(len(boxes))
    ]


# ============================================================
# NPU Worker
# ============================================================

def npu_worker(input_queue, output_queue, stop_event, stats, core_mask, worker_id=0,
               worker_core=None):
    """一个 worker = 一个单核 RKNN 实例（core_mask 只选 1 个 NPU 核）。

    实测 RK3588 / rknn-toolkit2 2.3.2：单进程内 3 个单核实例可以真正并发，
    3 个线程合计吞吐约 68 fps，远高于单个三核实例的约 23 fps
    （三核并行算一帧对 yolov8n 这种小模型的收益很小）。
    """
    if worker_core is not None:
        # dedicated 模式：每个 NPU worker 独占一个大核。
        try:
            os.sched_setaffinity(0, {int(worker_core)})
        except Exception as e:
            print(f"[!] NPU worker{worker_id} 绑核 {worker_core} 失败: {e}")
    # npu 亲和性模式：只把推理线程钉在大核，采集/显示/HTTP 可被调度到小核。
    elif stats.get("affinity_scope") == "npu":
        pin_big_cores(stats.get("affinity", "4-7"))
    print(f"[*] 初始化 NPU worker{worker_id} (core_mask={core_mask})...")

    rknn = None
    try:
        # RKNN() 内部会走 pkg_resources；多线程同时构造偶尔会报
        # RequirementParseError。这里只把初始化串行化，推理仍完全并行。
        with _RKNN_INIT_LOCK:
            rknn = RKNN()
            ret = rknn.load_rknn(stats["model"])
            if ret != 0:
                print("[!] NPU: load_rknn failed"); return
            ret = rknn.init_runtime(target="rk3588", core_mask=core_mask)
            if ret != 0:
                print("[!] NPU: init_runtime failed"); return
        print(f"[*] NPU worker{worker_id} 就绪 (core_mask={core_mask})")

        while not stop_event.is_set():
            try:
                item = input_queue.get(timeout=0.05)
            except Empty:
                continue
            if item is None:
                break

            (fid, blob, scale, dx, dy, original_w, original_h, submit_time) = item

            try:
                t0 = time.perf_counter()
                outputs = rknn.inference(inputs=[blob], data_format="nhwc")
                t1 = time.perf_counter()

                result = (fid, outputs, scale, dx, dy, original_w, original_h, submit_time, t0, t1)

                while True:
                    try:
                        output_queue.put(result, timeout=0.01); break
                    except Full:
                        try: output_queue.get_nowait()
                        except Empty: pass

                with stats["lock"]:
                    stats["npu_count"] += 1
                    stats["npu_time"] += (t1 - t0)
            except Exception as e:
                print(f"[!] NPU inference error: {e}")

    except Exception as e:
        print(f"[!] NPU worker{worker_id} 初始化/运行异常: {e}")
    finally:
        if rknn is not None:
            try: rknn.release()
            except Exception: pass
        print(f"[*] NPU worker{worker_id} 退出")


# ============================================================
# 后处理线程
# ============================================================

def postprocess_worker(output_queue, result_queue, stop_event, stats, worker_id=-1):
    """方案四：每个 NPU 核绑定一个后处理线程，与推理完全流水线化"""
    gc_count = 0
    name = f"Post{worker_id}" if worker_id >= 0 else "Post"
    if stats.get("affinity_scope") == "npu":
        pin_big_cores(stats.get("affinity", "4-7"))
    while not stop_event.is_set():
        try:
            item = output_queue.get(timeout=0.05)
        except Empty:
            continue
        if item is None:
            break

        (fid, outputs, scale, dx, dy, original_w, original_h, submit_time, t_npu_start, t_npu_end) = item

        try:
            t0 = time.perf_counter()
            detections = postprocess(outputs, scale, dx, dy, original_w, original_h)
            t1 = time.perf_counter()

            del outputs

            result = (fid, detections, submit_time, t_npu_start, t_npu_end, t1)

            while True:
                try:
                    result_queue.put(result, timeout=0.01); break
                except Full:
                    try: result_queue.get_nowait()
                    except Empty: pass

            with stats["lock"]:
                stats["post_count"] += 1
                stats["post_time"] += (t1 - t0)

            gc_count += 1
            if gc_count >= 50:
                gc.collect()
                gc_count = 0
        except Exception as e:
            print(f"[!] {name} postprocess error: {e}")


# ============================================================
# JPEG 编码线程
# ============================================================

def jpeg_worker(display_state, http_server, stop_event, http_width, http_height,
                jpeg_quality=70):
    last_version = -1
    enc = None
    enc_size = None
    while not stop_event.is_set():
        try:
            with display_state["lock"]:
                # 事件驱动：等新版本，而不是固定 sleep(10ms) 轮询。
                # 轮询会在 60fps 源上平白多等 0~10ms，把 MJPEG 限到 ~40fps。
                while not stop_event.is_set() and display_state["version"] == last_version:
                    display_state["lock"].wait(timeout=0.5)
                version = display_state["version"]
                frame = display_state["frame"]
            if stop_event.is_set():
                break
            # 没有 MJPEG 客户端时不编码：预览 H.264/无客户端场景下省掉这部分 CPU。
            if http_server is not None and getattr(http_server, "stream_clients", 0) <= 0:
                last_version = version
                # 不要每个版本都醒来（70~100 次/秒），20Hz 轮询客户端即可。
                time.sleep(0.05)
                continue
            if frame is None:
                last_version = version
                continue
            out_frame = frame
            if http_width > 0 and http_height > 0:
                out_frame = cv2.resize(frame, (http_width, http_height),
                                       interpolation=cv2.INTER_LINEAR)
            jpeg_bytes = None
            if JPEG_ENC_AVAILABLE:
                h, w = out_frame.shape[:2]
                if enc is None or enc_size != (w, h):
                    if enc is not None:
                        try:
                            enc.close()
                        except Exception:
                            pass
                    enc = MppJpegEncoder(w, h, quality=jpeg_quality)
                    enc_size = (w, h)
                try:
                    with _JPEG_ENC_LOCK:
                        jpeg_bytes = enc.encode(out_frame)
                except Exception:
                    jpeg_bytes = None
            if not jpeg_bytes:
                ret, jpeg = cv2.imencode(".jpg", out_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if ret:
                    jpeg_bytes = jpeg.tobytes()
            if jpeg_bytes and http_server is not None:
                http_server.publish_jpeg(jpeg_bytes)
            last_version = version
        except Exception:
            time.sleep(0.010)


# ============================================================
# H264 硬编码 + RTSP 推流线程
# ============================================================

def h264_worker(display_state, rtsp_server, stop_event, http_width, http_height,
                bitrate_kbps, fps):
    """用 MPP 硬件编码 H264，喂给 RTSP 服务器推流。"""
    last_version = -1
    enc = None
    enc_w = http_width if http_width > 0 else 1280
    enc_h = http_height if http_height > 0 else 720
    try:
        enc = MppH264Encoder(enc_w, enc_h, bitrate_kbps=bitrate_kbps, fps=fps, gop=fps)
    except Exception as e:
        print(f"[!] H264 编码器初始化失败，RTSP 推流关闭: {e}")
        return

    # 立即编码一帧黑帧，让 SPS/PPS 第一时间就绪（DESCRIBE 的 sprop 需要）
    try:
        _dummy = np.zeros((enc_h, enc_w, 3), dtype=np.uint8)
        _h = enc.encode(_dummy)
        if _h and rtsp_server is not None:
            rtsp_server.feed(_h)
    except Exception:
        pass

    while not stop_event.is_set():
        try:
            with display_state["lock"]:
                while not stop_event.is_set() and display_state["version"] == last_version:
                    display_state["lock"].wait(timeout=0.5)
                version = display_state["version"]
                frame = display_state["frame"]
            if stop_event.is_set():
                break
            if frame is not None and version != last_version:
                out_frame = frame
                if (http_width > 0 and http_height > 0 and
                        (frame.shape[1] != http_width or frame.shape[0] != http_height)):
                    out_frame = cv2.resize(frame, (http_width, http_height),
                                           interpolation=cv2.INTER_LINEAR)
                h264 = enc.encode(out_frame)
                if h264 and rtsp_server is not None:
                    rtsp_server.feed(h264)
                last_version = version
        except Exception:
            time.sleep(0.010)

    try:
        enc.close()
    except Exception:
        pass


# ============================================================
# Camera Worker - 简化版，只负责采集
# ============================================================

def camera_worker(cap, frame_queue, stop_event, stats):
    fid = 0
    while not stop_event.is_set():
        # cap.read() 内部含 V4L2 DQBUF 阻塞等待（等 VSYNC），这段是帧间隔等待
        # 而非处理耗时，不应算进"采集处理耗时"。真实的处理耗时由 MPP 内部
        # t_dec(硬解)/t_cvt(软转) 单独统计，见日志"采集细分"。
        ret, frame = cap.read()

        if not ret:
            time.sleep(0.005)
            continue

        # 记录 read() 返回的真实时刻，用于主循环算 cam_fps（帧到达间隔）
        stats["last_cap_ts"] = time.perf_counter()

        stats["camera_count"] += 1

        t_pre_start = time.perf_counter()
        blob, scale, dx, dy, ow, oh = preprocess(frame)
        t_pre_end = time.perf_counter()
        stats["pre_time"] += (t_pre_end - t_pre_start)

        item = (fid, frame, blob, scale, dx, dy, ow, oh, time.perf_counter())
        try:
            frame_queue.put_nowait(item)
        except Full:
            # 队列满时丢最旧的，保留最新帧（实时性优先，不阻塞采集）
            try:
                frame_queue.get_nowait()
            except Empty:
                pass
            try:
                frame_queue.put_nowait(item)
            except Full:
                pass

        fid += 1


# ============================================================
# 额外 USB 相机读取线程（只读帧率测试，不送 NPU 推理）
# ============================================================

def find_extra_cameras(exclude=None):
    """按 V4L2 名称查找额外的 webcamproduct/usb-webcam 采集节点（index=0）。"""
    exclude = set(os.path.realpath(p) for p in (exclude or []))
    out = []
    root = "/sys/class/video4linux"
    if not os.path.isdir(root):
        return out
    for name in sorted(os.listdir(root)):
        if not name.startswith("video"):
            continue
        base = os.path.join(root, name)
        try:
            with open(os.path.join(base, "index")) as f:
                if int(f.read().strip()) != 0:
                    continue
            with open(os.path.join(base, "name")) as f:
                nm = f.read().strip()
        except Exception:
            continue
        if ("webcamproduct" in nm or "usb-webcam" in nm):
            dev = "/dev/" + name
            if os.path.realpath(dev) not in exclude and dev not in out:
                out.append(dev)
    return out


def extra_cameras_worker(devices, width, height, fps, stop_event, stats,
                         http_server=None, jpeg_quality=55):
    """一个线程轮流读取多个额外相机，统计每路实际读取帧率。

    使用和主相机相同的 MPP 硬解 + RGA 流水线（MppCamera），但不做推理/绘制。
    开启 HTTP 时，额外相机会在 /extra/<序号> 上推送原始 MJPEG 画面；只有
    有客户端连接时才编码，避免空载时占用 CPU/MPP 编码资源。
    打开失败的相机会被跳过，不影响主推理与其他相机。
    """
    cams = []
    for dev in devices:
        try:
            cam = MppCamera(dev, width, height, fps=fps)
            cams.append((dev, cam))
            print(f"[*] 额外相机已打开: {dev} ({width}x{height} @ {fps}fps 请求)", flush=True)
        except Exception as e:
            print(f"[!] 额外相机打开失败 {dev}: {e}", flush=True)
    if not cams:
        return

    stream_ids = {}
    if http_server is not None:
        for dev, _cam in cams:
            stream_ids[dev] = http_server.add_extra_stream(dev)
        print("[*] 额外相机 HTTP 流: " + ", ".join(
            f"/extra/{stream_ids[dev]} ({dev})" for dev, _cam in cams), flush=True)

    counts = {dev: 0 for dev, _ in cams}
    last_counts = dict(counts)
    encoders = {}
    t_start = time.perf_counter()
    last_report = t_start
    try:
        while not stop_event.is_set():
            for dev, cam in cams:
                try:
                    ret, frame = cam.read()
                except Exception:
                    ret = False
                    frame = None
                if ret:
                    counts[dev] += 1
                    stream_id = stream_ids.get(dev)
                    if (http_server is not None and stream_id is not None
                            and http_server.extra_stream_clients(stream_id) > 0):
                        try:
                            enc = encoders.get(dev)
                            if enc is None and JPEG_ENC_AVAILABLE:
                                try:
                                    with _JPEG_ENC_LOCK:
                                        enc = MppJpegEncoder(width, height, quality=jpeg_quality)
                                    print(f"[*] 额外相机 JPEG 硬编码就绪: {dev}", flush=True)
                                except Exception as e:
                                    print(f"[!] 额外相机 MPP JPEG 初始化失败 {dev}: {e}", flush=True)
                                    enc = False
                                encoders[dev] = enc
                            jpeg = None
                            if enc:
                                try:
                                    with _JPEG_ENC_LOCK:
                                        jpeg = enc.encode(frame)
                                except Exception as e:
                                    print(f"[!] 额外相机 MPP JPEG 编码失败 {dev}: {e}", flush=True)
                            if not jpeg:
                                ok, buf = cv2.imencode(
                                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                                jpeg = buf.tobytes() if ok else None
                            if jpeg:
                                http_server.publish_extra_jpeg(stream_id, jpeg)
                        except Exception as e:
                            print(f"[!] 额外相机 HTTP 编码失败 {dev}: {e}", flush=True)
            now = time.perf_counter()
            if now - last_report >= LOG_INTERVAL:
                elapsed = now - last_report
                fps_now = {}
                for dev, _cam in cams:
                    fps_now[dev] = (counts[dev] - last_counts[dev]) / elapsed
                    last_counts[dev] = counts[dev]
                with stats["lock"]:
                    stats["extra_cam_fps"] = fps_now
                    stats["extra_cam_counts"] = dict(counts)
                    stats["extra_cam_elapsed"] = now - t_start
                msg = " | ".join(
                    f"{os.path.basename(dev)}: {fps_now[dev]:.1f} fps" for dev, _cam in cams
                )
                print(f"[额外相机] {msg} (累计 {now - t_start:.0f}s)", flush=True)
                last_report = now
    finally:
        for enc in encoders.values():
            if enc:
                try:
                    with _JPEG_ENC_LOCK:
                        enc.close()
                except Exception:
                    pass
        for dev, cam in cams:
            try:
                cam.close()
            except Exception:
                pass


# ============================================================
# 绘制
# ============================================================

def draw(frame, detections, fps, latency, npu_ms, post_ms, cam_fps):
    for (x1, y1, x2, y2, conf, cls) in detections:
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASSES[cls]} {conf:.2f}" if 0 <= cls < len(CLASSES) else f"{cls} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    cv2.putText(frame, "YOLOv8n INT8 RK3588 3Core", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(frame, f"Infer FPS: {fps:.1f}  Cam FPS: {cam_fps:.0f}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(frame, f"Latency: {latency:.1f} ms", (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(frame, f"NPU: {npu_ms:.1f} ms  POST: {post_ms:.1f} ms", (10, 101),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(frame, f"Det: {len(detections)}", (10, 124),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return frame


# ============================================================
# HTTP 视频流服务器
# ============================================================

_EXPOSURE_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>YOLOv8 实时检测</title>
<style>
body{margin:0;background:#0d1117;color:#c9d1d9;font-family:'Segoe UI',Arial,sans-serif}
.wrap{display:flex;flex-direction:column;height:100vh}
h2{margin:10px 16px;color:#58a6ff}
.imgbox{flex:1;display:flex;align-items:center;justify-content:center;padding:0 16px 16px}
.imgbox img{max-width:100%;max-height:100%;border-radius:8px;background:#000;border:1px solid #30363d}
</style>
</head>
<body>
<div class="wrap">
  <h2>YOLOv8n INT8 RK3588 - 实时检测</h2>
  <div class="imgbox">
    <img id="stream" src="/stream" alt="video">
  </div>
</div>
</body></html>"""


_MULTI_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>YOLOv8 实时画面</title>
<style>
html,body{margin:0;background:#0d1117;color:#c9d1d9;font-family:'Segoe UI',Arial,sans-serif}
h2{margin:10px 16px;color:#58a6ff}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;padding:0 16px 16px}
.cam{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px;display:flex;flex-direction:column;align-items:center}
.cam .title{font-size:15px;color:#58a6ff;margin:2px 0 8px;word-break:break-all}
.cam img{max-width:100%;max-height:calc(100vh - 130px);border-radius:4px;background:#000}
</style>
</head>
<body>
<h2>YOLOv8n INT8 RK3588 - 实时画面</h2>
<div class="grid">
  <div class="cam">
    <div class="title">主相机 · YOLO 识别</div>
    <img src="/stream" alt="main stream">
  </div>
__EXTRA_CARDS__
</div>
</body></html>"""


def _render_index_html(server):
    cards = []
    for idx, stream in enumerate(getattr(server, "extra_streams", [])):
        dev = stream.get("dev", "")
        cards.append(
            '  <div class="cam">\n'
            f'    <div class="title">额外相机 {idx}: {dev} · 原始画面（未识别）</div>\n'
            f'    <img src="/extra/{idx}" alt="extra stream {idx}">\n'
            '  </div>'
        )
    return _MULTI_INDEX_HTML.replace("__EXTRA_CARDS__", "\n".join(cards))


class MJPGStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            self._send_bytes(_render_index_html(self.server).encode("utf-8"),
                             "text/html; charset=utf-8")
        elif path == "/stream":
            self._serve_mjpeg()
        elif path.startswith("/extra/"):
            try:
                idx = int(path[len("/extra/"):].strip("/"))
            except ValueError:
                idx = -1
            if 0 <= idx < len(self.server.extra_streams):
                self._serve_extra_mjpeg(idx)
            else:
                self.send_response(404)
                self.end_headers()
        elif path == "/api/state":
            self._serve_state()
        else:
            self.send_response(404)
            self.end_headers()

    def _send_bytes(self, data, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _serve_mjpeg(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        server = self.server
        last_seq = -1
        with server.latest_cond:
            server.stream_clients += 1
        try:
            while True:
                # 等新帧，而不是固定 sleep(30ms)。旧实现把 HTTP 上限锁死在
                # ~32fps；现在帧率由推理/编码决定，新帧就绪立即推送。
                with server.latest_cond:
                    if server.latest_seq == last_seq or server.latest_jpeg is None:
                        server.latest_cond.wait(timeout=1.0)
                    frame = server.latest_jpeg
                    seq = server.latest_seq
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                # 一次写出整个 part，减少每个客户端的小包 syscall。
                part = (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                        + frame + b"\r\n")
                self.wfile.write(part)
                try:
                    self.wfile.flush()
                except Exception:
                    pass
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with server.latest_cond:
                server.stream_clients -= 1

    def _serve_extra_mjpeg(self, idx):
        """推送额外相机的原始 MJPEG 画面（不经过 YOLO 推理/绘制）。"""
        stream = self.server.extra_streams[idx]
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        last_seq = -1
        with stream["cond"]:
            stream["clients"] += 1
        try:
            while True:
                with stream["cond"]:
                    if stream["seq"] == last_seq or stream["jpeg"] is None:
                        stream["cond"].wait(timeout=1.0)
                    frame = stream["jpeg"]
                    seq = stream["seq"]
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                part = (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                        + frame + b"\r\n")
                self.wfile.write(part)
                try:
                    self.wfile.flush()
                except Exception:
                    pass
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with stream["cond"]:
                stream["clients"] -= 1

    def _serve_state(self):
        state = {
            "cam": self.server.cam_dev,
            "extras": [{"index": idx, "dev": stream.get("dev", "")}
                       for idx, stream in enumerate(self.server.extra_streams)],
        }
        self._send_bytes(json.dumps(state).encode("utf-8"), "application/json")

    def log_message(self, format, *args):
        return


class MJPGServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, addr, handler, cam_dev=""):
        super().__init__(addr, handler)
        self.latest_jpeg = None
        self.latest_seq = 0
        self.latest_cond = threading.Condition()
        self.stream_clients = 0
        self.cam_dev = cam_dev
        self.brightness = (0.0, 0.0, 0.0)
        self.extra_streams = []

    def publish_jpeg(self, data):
        with self.latest_cond:
            self.latest_jpeg = data
            self.latest_seq += 1
            self.latest_cond.notify_all()

    def add_extra_stream(self, dev):
        stream = {
            "dev": dev,
            "jpeg": None,
            "seq": 0,
            "cond": threading.Condition(),
            "clients": 0,
        }
        self.extra_streams.append(stream)
        return len(self.extra_streams) - 1

    def publish_extra_jpeg(self, idx, data):
        stream = self.extra_streams[idx]
        with stream["cond"]:
            stream["jpeg"] = data
            stream["seq"] += 1
            stream["cond"].notify_all()

    def extra_stream_clients(self, idx):
        return self.extra_streams[idx]["clients"]


# ============================================================
# 摄像头自动检测
# ============================================================

def _try_open_camera(dev, attempts=4):
    """尝试打开摄像头并取到一帧，成功返回 cap，失败返回 None"""
    try:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    except Exception:
        try:
            cap = cv2.VideoCapture(dev)
        except Exception:
            return None
    if not cap.isOpened():
        cap.release()
        return None
    # UVC 设备首帧可能很慢，多试几次
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None:
            return cap
    cap.release()
    return None


def find_camera():
    print("[*] 自动寻找摄像头...")

    def _read_sysfs(dev_name, attr):
        try:
            with open(f"/sys/class/video4linux/{dev_name}/{attr}") as f:
                return f.read().strip()
        except Exception:
            return ""

    # 优先收集 USB 摄像头节点（bus_info 以 "usb-" 开头，如 video22/video24）
    usb_devs = []
    v4l_dir = "/sys/class/video4linux"
    if os.path.isdir(v4l_dir):
        for name in sorted(os.listdir(v4l_dir)):
            if not name.startswith("video"):
                continue
            bus = _read_sysfs(name, "bus_info")
            if bus.startswith("usb-"):
                usb_devs.append(name)

    if usb_devs:
        # 接入多路相机后 /dev/videoN 编号会漂移，不能靠编号判断主相机。
        # 优先选择原 120fps 相机（"HD USB Camera"）的 index=0 采集节点。
        def _cam_key(name):
            nm = _read_sysfs(name, "name")
            idx = _read_sysfs(name, "index")
            is_hd = ("HD USB Camera" in nm or "USB 2.0 Camera" in nm)
            return (0 if (is_hd and idx == "0") else (1 if idx == "0" else 2), name)

        usb_devs.sort(key=_cam_key)
        print(f"[*] 检测到 USB 摄像头节点: {', '.join('/dev/' + d for d in usb_devs)}")
        # 跳过 metadata 节点：逐个尝试取帧，第一个能出图的即 capture 节点
        for name in usb_devs:
            dev = f"/dev/{name}"
            cap = _try_open_camera(dev)
            if cap is not None:
                print(f"[*] 找到摄像头: {dev}")
                return dev
            print(f"[*] {dev} 无法出图，跳过")

    # 回退：扫描所有 video 节点
    print("[*] 未通过 sysfs 找到可用 USB 摄像头，回退全盘扫描...")
    for idx in range(0, 42):
        dev = f"/dev/video{idx}"
        if not os.path.exists(dev):
            continue
        cap = _try_open_camera(dev)
        if cap is not None:
            print(f"[*] 找到摄像头: {dev}")
            return dev
    return None


# ============================================================
# 系统资源使用率读取
# ============================================================

def read_cpu_usage():
    try:
        with open("/proc/stat", "r") as f:
            line = f.readline().split()
        idle = int(line[4]) + int(line[5])
        total = sum(int(x) for x in line[1:])
        return idle, total
    except Exception:
        return None, None


def read_npu_load():
    try:
        with open("/sys/kernel/debug/rknpu/load", "r") as f:
            content = f.read().strip()
        loads = re.findall(r"Core\d+:\s*(\d+)%", content)
        if loads:
            return [int(x) for x in loads]
    except Exception:
        pass
    try:
        with open("/sys/class/devfreq/fdab0000.npu/load", "r") as f:
            content = f.read().strip()
        load = int(content.split("@")[0])
        return [load]
    except Exception:
        pass
    return None


def read_gpu_load():
    for path in [
        "/sys/class/devfreq/fb000000.gpu/load",
        "/sys/class/devfreq/fdb00000.gpu/load",
    ]:
        try:
            with open(path, "r") as f:
                content = f.read().strip()
            load = content.split("@")[0]
            return int(load), None
        except Exception:
            continue
    return None, None


def read_soc_temp():
    """读取 SoC 温度 (°C)，返回所有 thermal_zone 中的最高值。
    RK3588 满载时可达 70-90°C，超过 ~80°C 触发降频，FPS 会逐步下滑。"""
    temps = []
    try:
        for name in sorted(os.listdir("/sys/class/thermal")):
            if not name.startswith("thermal_zone"):
                continue
            try:
                with open(f"/sys/class/thermal/{name}/temp") as f:
                    temps.append(int(f.read().strip()) / 1000.0)
            except Exception:
                continue
    except Exception:
        pass
    return max(temps) if temps else None


def _x_display_available():
    """真实探测 X server 是否可达（DISPLAY 变量存在不代表 X 可用）。

    cv2.imshow(Qt xcb) 在连不上 X 时会直接 abort（SIGABRT 无法用 try 捕获），
    所以必须在启动窗口前做可靠探测：检查本地 unix socket 并尝试连接。
    """
    d = os.environ.get("DISPLAY", "")
    if not d:
        return False
    try:
        host_rest, _, disp_part = d.partition(":")
        if not disp_part:
            return False
        disp_num = disp_part.split(".")[0]
        if host_rest in ("", "localhost", "127.0.0.1"):
            sock_path = "/tmp/.X11-unix/X" + disp_num
            if not os.path.exists(sock_path):
                return False
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.settimeout(1.0)
                s.connect(sock_path)
                return True
            except OSError:
                return False
            finally:
                s.close()
        return True  # 远程 DISPLAY（走 TCP），假定可达
    except Exception:
        return False


# ============================================================
# 主函数
# ============================================================

def main():
    global DFL_OMP_THREADS, MODEL_SIZE, _NUM_ANCHORS
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input_size", type=int, default=640,
                        help="RKNN 模型输入分辨率 N（方形 NxN，必须与模型匹配，如 640/480/416）")
    parser.add_argument("--cam", default="auto")
    parser.add_argument("--width", type=int, default=1920, help="摄像头采集宽度")
    parser.add_argument("--height", type=int, default=1080, help="摄像头采集高度")
    parser.add_argument("--no_display", action="store_true")
    parser.add_argument("--http_port", type=int, default=0, help="HTTP 视频流端口 (0=关闭)")
    parser.add_argument("--cam_fps", type=int, default=30,
                        help="摄像头采集帧率 (MPP/OpenCV 都生效，UVC 协商失败自动回退)")
    parser.add_argument("--http_width", type=int, default=0, help="HTTP 输出宽度 (0=用采集分辨率)")
    parser.add_argument("--http_height", type=int, default=0, help="HTTP 输出高度 (0=用采集分辨率)")
    parser.add_argument("--jpeg_quality", type=int, default=70,
                        help="HTTP MJPEG JPEG 质量 1-100 (默认70；降低可减少带宽)")
    parser.add_argument("--gil_ms", type=float, default=5.0,
                        help="Python GIL 切换间隔毫秒 (默认5.0，与原版一致；调小可降低线程间延迟)")
    parser.add_argument("--extra_cams", default="",
                        help="额外只读测试相机: 逗号分隔的设备如 /dev/video22,/dev/video25；auto=自动查找 webcamproduct 相机")
    parser.add_argument("--extra_cam_fps", type=int, default=25,
                        help="额外相机请求帧率 (默认25，这类相机最高30fps)")
    parser.add_argument("--mpp", action="store_true", default=True, help="使用 MPP 硬件 JPEG 解码 (默认启用)")
    parser.add_argument("--no_mpp", dest="mpp", action="store_false", help="禁用 MPP，回退到 OpenCV 软解码")
    parser.add_argument("--cores", type=int, default=3, choices=(1, 2, 3),
                        help="NPU 核数 (1/2/3)。yolov8n 小模型实测 3 核并行收益小，可用 1 核降发热")
    parser.add_argument("--post_workers", type=int, default=0,
                        help="后处理线程数 (0=默认1; 单 NPU 实例下 1 个即可，多开会与 numpy 线程池互踩)")
    parser.add_argument("--dfl_threads", type=int, default=DFL_OMP_THREADS, choices=(1, 2, 4),
                        help="DFL C 扩展 OpenMP 线程数 (1/2/4; 默认2)。线程竞争严重时用 1 更稳")
    parser.add_argument("--rtsp_port", type=int, default=0,
                        help="RTSP 推流端口 (0=关闭)。开启后用 ffplay rtsp://IP:端口/stream 播放")
    parser.add_argument("--affinity", default="4-7",
                        help="绑核 CPU 列表，默认 4-7 (RK3588 大核 A76)；传 none 关闭")
    parser.add_argument("--affinity_scope", choices=("all", "npu", "dedicated", "none"), default="all",
                        help="绑核范围: all=整个进程共用大核, dedicated=NPU worker 独占大核(其余线程用剩下的核), npu=仅 NPU 线程绑大核, none=不绑核")
    parser.add_argument("--rtsp_bitrate", type=int, default=2000,
                        help="RTSP H264 码率 (kbps, 默认2000)")
    args = parser.parse_args()

    if args.gil_ms and args.gil_ms > 0:
        sys.setswitchinterval(float(args.gil_ms) / 1000.0)

    # 允许用低分辨率重建的 .rknn 模型（如 480x480 / 416x416）。
    if args.input_size != MODEL_SIZE:
        MODEL_SIZE = args.input_size
        _build_grid_cache(MODEL_SIZE)
        _NUM_ANCHORS = sum((MODEL_SIZE // s) ** 2 for s in (8, 16, 32))

    # --cores N：启动 N 个并行 RKNN worker，每个 worker 独占 1 个 NPU 核。
    _all_core_masks = [RKNN.NPU_CORE_0, RKNN.NPU_CORE_1, RKNN.NPU_CORE_2]
    core_masks = _all_core_masks[:max(1, min(3, args.cores))]
    post_workers = args.post_workers if args.post_workers > 0 else POST_WORKERS
    dedicated_npu_cores = None

    _aff = None
    if args.affinity_scope == "all":
        _aff = pin_big_cores(args.affinity)
        if _aff:
            print(f"[*] 已绑定大核: CPU {_aff} (整个进程)")
    elif args.affinity_scope == "dedicated":
        avail = sorted(os.sched_getaffinity(0))
        big = [c for c in _parse_cpu_spec(args.affinity) if c in avail]
        if len(big) >= len(core_masks):
            dedicated_npu_cores = big[:len(core_masks)]
            general = [c for c in avail if c not in dedicated_npu_cores]
            if general:
                os.sched_setaffinity(0, set(general))
                print(f"[*] NPU worker 独占大核: {dedicated_npu_cores}; 其他线程: CPU {general}")
            else:
                dedicated_npu_cores = None
        if dedicated_npu_cores is None:
            print("[!] dedicated 绑核不可用，退回整个进程绑大核")
            _aff = pin_big_cores(args.affinity)

    # DFL OpenMP 线程数（命令行可覆盖，实测调优用）
    DFL_OMP_THREADS = args.dfl_threads

    model_path = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.isfile(model_path):
        print(f"[!] 模型不存在:\n{model_path}")
        return

    print()
    print("=" * 62)
    print(" YOLOv8n INT8 RK3588 3Core (DFL优化版)")
    print("=" * 62)
    print(f"模型: {model_path}")
    print(f"输入: {MODEL_SIZE}x{MODEL_SIZE}")
    print(f"DFL过滤阈值: {DFL_SCORE_THRESH}")
    print(f"NPU 并行实例: {len(core_masks)} (core_mask={core_masks})")
    print(f"POST 线程: {post_workers}")
    print("=" * 62)
    print()

    # 加载 DFL C 扩展（方案三），失败自动回退纯 Python
    _load_dfl_c()
    print(f"[*] DFL C 扩展状态: available={_DFL_C_AVAILABLE}, func={_dfl_c_func is not None}, mask={_dfl_c_func_mask is not None}", flush=True)

    cam_dev = args.cam
    if cam_dev == "auto":
        cam_dev = find_camera()
        if cam_dev is None:
            print("[!] 没有找到摄像头"); return

    print(f"[*] 打开摄像头: {cam_dev}")
    use_mpp = args.mpp and MPP_AVAILABLE

    if use_mpp:
        try:
            cap = MppCamera(cam_dev, args.width, args.height, fps=args.cam_fps)
            actual_w = cap.width
            actual_h = cap.height
            print(f"[*] 摄像头分辨率: {actual_w}x{actual_h} (MPP 硬解码)")
        except Exception as e:
            print(f"[!] MPP 摄像头初始化失败: {e}")
            print("[*] 回退到 OpenCV 软解码")
            use_mpp = False
            cap = None

    if not use_mpp:
        cap = cv2.VideoCapture(cam_dev)
        if not cap.isOpened():
            print(f"[!] 摄像头打开失败: {cam_dev}"); return

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[*] 摄像头分辨率: {actual_w}x{actual_h} @ {actual_fps:.0f}fps (OpenCV 软解码)")

    extra_cam_devs = []
    if args.extra_cams.strip():
        if args.extra_cams.strip().lower() == "auto":
            extra_cam_devs = find_extra_cameras(exclude=[cam_dev])
        else:
            for d in args.extra_cams.split(","):
                d = d.strip()
                if d and d not in extra_cam_devs:
                    extra_cam_devs.append(d)
        print(f"[*] 额外只读测试相机: {extra_cam_devs if extra_cam_devs else '未找到/未指定'}")

    # 创建队列：N 个单核 NPU worker + 1 个后处理线程的实时流水线。
    # 输入队列要至少能覆盖 3 个 worker 的在途帧，否则会有 worker 饿死。
    npu_input_queue = Queue(maxsize=max(2, len(core_masks) + 1))
    npu_output_queue = Queue(maxsize=1)  # 只留 1 帧，避免后处理积压抬高延迟
    result_queue = Queue(maxsize=1)
    camera_queue = Queue(maxsize=1)
    stop_event = threading.Event()

    stats = {
        "model": model_path,
        "lock": threading.Lock(),
        "affinity": args.affinity,
        "affinity_scope": args.affinity_scope,
        "use_mpp": use_mpp,
        "camera_count": 0,
        "pre_time": 0.0,
        "npu_count": 0, "npu_time": 0.0,
        "post_count": 0, "post_time": 0.0,
        "extra_cam_fps": {}, "extra_cam_counts": {}, "extra_cam_elapsed": 0.0,
    }

    # HTTP 服务器要早于额外相机线程创建：额外相机的 /extra/<idx> 流需要
    # 在 worker 里注册到该服务器（主相机的 jpeg_worker 稍后再启动）。
    http_server = None
    if args.http_port > 0:
        http_server = MJPGServer(("0.0.0.0", args.http_port), MJPGStreamHandler, cam_dev)
        http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
        http_thread.start()
        print(f"[*] HTTP 视频流: http://<本机IP>:{args.http_port}/")

    # Camera thread
    camera_thread = threading.Thread(
        target=camera_worker,
        args=(cap, camera_queue, stop_event, stats),
        daemon=True
    )
    camera_thread.start()

    # 额外 USB 相机只读帧率测试线程（--extra_cams 开启）
    extra_cam_thread = None
    if extra_cam_devs:
        extra_cam_thread = threading.Thread(
            target=extra_cameras_worker,
            args=(extra_cam_devs, args.width, args.height, args.extra_cam_fps, stop_event, stats,
                  http_server, args.jpeg_quality),
            daemon=True, name="extra-cams"
        )
        extra_cam_thread.start()

    # NPU threads：每核一个单核 RKNN 实例，真正并行推理
    npu_threads = []
    for wid, mask in enumerate(core_masks):
        t = threading.Thread(
            target=npu_worker,
            args=(npu_input_queue, npu_output_queue, stop_event, stats, mask, wid,
                  dedicated_npu_cores[wid] if dedicated_npu_cores else None),
            daemon=True
        )
        t.start()
        npu_threads.append(t)

    # Postprocess threads（单 NPU 实例下 1 个后处理线程即可，与推理流水线化）
    post_threads = []
    for pid in range(post_workers):
        t = threading.Thread(
            target=postprocess_worker,
            args=(npu_output_queue, result_queue, stop_event, stats, pid),
            daemon=True
        )
        t.start()
        post_threads.append(t)

    print("[*] 等待 NPU 初始化...")
    time.sleep(2.0)
    print("[*] 开始实时推理")

    show = not args.no_display
    # 无可用 X server 时 cv2.imshow(Qt) 会直接 abort（DISPLAY 变量存在但连不上
    # 同样崩溃），这里做真实探测，不可用则自动降级为无窗口模式
    if show and not _x_display_available():
        print(f"[*] 未检测到可用的图形显示 (DISPLAY={os.environ.get('DISPLAY', '(空)')})，自动切换为无窗口模式")
        print("    远程查看画面: 加 --http_port 8080 用浏览器访问，或用 start_vnc.sh")
        show = False
    if show:
        cv2.namedWindow("YOLOv8n INT8 RK3588 3Core", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("YOLOv8n INT8 RK3588 3Core", actual_w, actual_h)

    display_state = {
        "lock": threading.Condition(),
        "version": 0,
        "frame": None,
    }

    jpeg_thread = None
    if http_server is not None:
        jpeg_thread = threading.Thread(
            target=jpeg_worker,
            args=(display_state, http_server, stop_event, args.http_width, args.http_height,
                  args.jpeg_quality),
            daemon=True
        )
        jpeg_thread.start()

    # RTSP 推流（MPP H264 硬编码）
    rtsp_server = None
    h264_thread = None
    if args.rtsp_port > 0:
        if not (H264_AVAILABLE and RTSP_AVAILABLE):
            print(f"[!] RTSP 推流不可用 (H264={H264_AVAILABLE}, RTSP={RTSP_AVAILABLE})，已关闭")
        else:
            rtsp_w = args.http_width if args.http_width > 0 else actual_w
            rtsp_h = args.http_height if args.http_height > 0 else actual_h
            rtsp_server = RtspServer(port=args.rtsp_port, path="stream",
                                     width=rtsp_w, height=rtsp_h, fps=args.cam_fps)
            rtsp_server.start()
            h264_thread = threading.Thread(
                target=h264_worker,
                args=(display_state, rtsp_server, stop_event,
                      args.http_width, args.http_height, args.rtsp_bitrate, args.cam_fps),
                daemon=True
            )
            h264_thread.start()
            print(f"[*] RTSP 推流: rtsp://<本机IP>:{args.rtsp_port}/stream "
                  f"({args.rtsp_bitrate}kbps, H264 硬编码)")

    latest_frame = None
    latest_detections = []
    last_submitted_fid = -1
    total_results = 0
    start_time = time.perf_counter()
    last_log = start_time
    latency_ms = 0.0
    npu_ms = 0.0
    post_ms = 0.0
    frame_updated = False
    last_display_ts = 0.0

    # 修复帧率计算：使用滑动窗口（maxlen 不能小于窗口内的最大事件数，
    # 原来 maxlen=60 会把 >60fps 的显示值错误地截到 60）。
    INFER_FPS_WINDOW = collections.deque(maxlen=600)
    CAM_FPS_WINDOW = collections.deque(maxlen=600)

    prev_idle, prev_total = read_cpu_usage()

    try:
        while True:
            got_new = False
            try:
                while True:
                    item = camera_queue.get_nowait()
                    fid, frame, blob, scale, dx, dy, ow, oh, capture_time = item
                    latest_frame = frame
                    got_new = True
                    frame_updated = True
                    
                    # 记录摄像头帧到达时间
                    CAM_FPS_WINDOW.append(time.perf_counter())
            except Empty:
                pass

            if latest_frame is None:
                time.sleep(0.002)
                continue

            if got_new and fid != last_submitted_fid:
                submit_time = time.perf_counter()
                item = (fid, blob, scale, dx, dy, ow, oh, submit_time)

                try:
                    npu_input_queue.put_nowait(item)
                except Full:
                    try: npu_input_queue.get_nowait()
                    except Empty: pass
                    try: npu_input_queue.put_nowait(item)
                    except Full: pass
                last_submitted_fid = fid

            new_result = False
            try:
                while True:
                    result = result_queue.get_nowait()
                    (result_fid, detections, submit_time, npu_start, npu_end, post_end) = result
                    latest_detections = detections
                    total_results += 1
                    npu_ms = (npu_end - npu_start) * 1000.0
                    post_ms = (post_end - npu_end) * 1000.0
                    latency_ms = (post_end - submit_time) * 1000.0
                    frame_updated = True
                    new_result = True

                    # 记录推理完成时间戳用于 FPS 计算
                    INFER_FPS_WINDOW.append(post_end)
            except Empty:
                pass

            now = time.perf_counter()
            if now - last_log >= LOG_INTERVAL:
                elapsed = now - start_time
                avg_fps = total_results / elapsed if elapsed > 0 else 0
                avg_npu_ms = (stats["npu_time"] / stats["npu_count"] * 1000.0) if stats["npu_count"] > 0 else 0.0
                avg_post_ms = (stats["post_time"] / stats["post_count"] * 1000.0) if stats["post_count"] > 0 else 0.0
                avg_pre_ms = (stats["pre_time"] / stats["camera_count"] * 1000.0) if stats["camera_count"] > 0 else 0.0

                # 计算真实推理 FPS（最近 1 秒内的结果数）
                cutoff_infer = now - 1.0
                while INFER_FPS_WINDOW and INFER_FPS_WINDOW[0] < cutoff_infer:
                    INFER_FPS_WINDOW.popleft()
                infer_fps = len(INFER_FPS_WINDOW)

                # 计算摄像头采集 FPS
                cutoff_cam = now - 1.0
                while CAM_FPS_WINDOW and CAM_FPS_WINDOW[0] < cutoff_cam:
                    CAM_FPS_WINDOW.popleft()
                cam_fps = len(CAM_FPS_WINDOW)

                cpu_str = "--"
                cur_idle, cur_total = read_cpu_usage()
                if None not in (cur_idle, cur_total, prev_idle, prev_total):
                    d_idle = cur_idle - prev_idle
                    d_total = cur_total - prev_total
                    if d_total > 0:
                        cpu_str = f"{100.0 * (1 - d_idle / d_total):.0f}%"
                prev_idle, prev_total = cur_idle, cur_total

                npu_load = read_npu_load()
                npu_str = "/".join(f"{x}%" for x in npu_load) if npu_load else "--"

                gpu_load, _ = read_gpu_load()
                gpu_str = f"{gpu_load}%" if gpu_load is not None else "--"

                dec_mode = "MPP" if stats["use_mpp"] else "CV"
                print(f"[FPS] 推理:{infer_fps:.1f} 采集:{cam_fps:.0f} 平均:{avg_fps:.1f} "
                      f"Latency:{latency_ms:.1f}ms Det:{len(latest_detections)} [{dec_mode}]")
                print(f"       耗时: 预处理:{avg_pre_ms:.1f}ms "
                      f"NPU:{avg_npu_ms:.1f}ms POST:{avg_post_ms:.1f}ms")
                try:
                    if stats["use_mpp"] and getattr(cap, "reader", None) and cap.reader.n_read > 0:
                        _dq = cap.reader.t_dq / cap.reader.n_read * 1000.0
                        _dec = cap.decoder.t_dec / max(1, cap.decoder.n_dec) * 1000.0
                        _cvt = cap.decoder.t_cvt / max(1, cap.decoder.n_dec) * 1000.0
                        print(f"       采集细分: 等帧(等待):{_dq:.1f}ms "
                              f"MPP硬解:{_dec:.1f}ms YUV转BGR:{_cvt:.1f}ms")
                except Exception:
                    pass
                try:
                    pc = _POST_STAGE_TIMES.get("count", 0)
                    if pc > 0:
                        dfl_ms = _POST_STAGE_TIMES.get("dfl", 0.0) / pc * 1000.0
                        tr_ms = _POST_STAGE_TIMES.get("transpose", 0.0) / pc * 1000.0
                        nms_ms = _POST_STAGE_TIMES.get("nms", 0.0) / pc * 1000.0
                        print(f"       POST细分: DFL={dfl_ms:.1f}ms transpose={tr_ms:.1f}ms NMS={nms_ms:.1f}ms")
                except Exception:
                    pass
                _temp = read_soc_temp()
                temp_str = f"{_temp:.1f}C" if _temp is not None else "--"
                print(f"       资源: CPU:{cpu_str}  NPU:{npu_str}  GPU:{gpu_str}  温度:{temp_str}")
                last_log = now

            # 只在新推理结果到达时绘制（约 60fps）；结果长时间没来时以 10fps
            # 刷新原始预览。旧实现每次摄像头新帧都重绘，做了不少无用功。
            display_due = new_result or (now - last_display_ts >= 0.1)
            if display_due and (show or http_server is not None or rtsp_server is not None):
                display_frame = latest_frame.copy()
                
                # 计算当前显示用的 FPS
                cutoff_infer = now - 1.0
                while INFER_FPS_WINDOW and INFER_FPS_WINDOW[0] < cutoff_infer:
                    INFER_FPS_WINDOW.popleft()
                disp_infer_fps = len(INFER_FPS_WINDOW)
                
                cutoff_cam = now - 1.0
                while CAM_FPS_WINDOW and CAM_FPS_WINDOW[0] < cutoff_cam:
                    CAM_FPS_WINDOW.popleft()
                disp_cam_fps = len(CAM_FPS_WINDOW)
                
                display_frame = draw(display_frame, latest_detections, 
                                     disp_infer_fps, latency_ms, npu_ms, post_ms, disp_cam_fps)

                with display_state["lock"]:
                    display_state["frame"] = display_frame
                    display_state["version"] += 1
                    display_state["lock"].notify_all()
                last_display_ts = now

                if show:
                    cv2.imshow("YOLOv8n INT8 RK3588 3Core", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

            if frame_updated:
                frame_updated = False
            else:
                time.sleep(0.002)

    except KeyboardInterrupt:
        print("\n[*] 用户中断")

    finally:
        print("\n[*] 正在退出...")
        stop_event.set()
        try:
            with display_state["lock"]:
                display_state["lock"].notify_all()
        except Exception:
            pass
        try:
            if use_mpp:
                cap.close()
            else:
                cap.release()
        except Exception:
            pass
        try: npu_input_queue.put_nowait(None)
        except Full: pass
        for _ in range(post_workers):
            try: npu_output_queue.put_nowait(None)
            except Full: pass

        camera_thread.join(timeout=1.0)
        if extra_cam_thread is not None:
            extra_cam_thread.join(timeout=3.0)
        for t in npu_threads:
            t.join(timeout=2.0)
        for t in post_threads:
            t.join(timeout=2.0)
        if show:
            cv2.destroyAllWindows()
        if http_server is not None:
            http_server.shutdown()
            http_server.server_close()
        if h264_thread is not None:
            h264_thread.join(timeout=2.0)
        if rtsp_server is not None:
            rtsp_server.stop()

        elapsed = time.perf_counter() - start_time
        avg_fps = total_results / elapsed if elapsed > 0 else 0
        avg_npu_ms = (stats["npu_time"] / stats["npu_count"] * 1000.0) if stats["npu_count"] > 0 else 0
        avg_post_ms = (stats["post_time"] / stats["post_count"] * 1000.0) if stats["post_count"] > 0 else 0

        print()
        print("=" * 58)
        print(" FINAL BENCHMARK")
        print("=" * 58)
        print(f"运行时间       : {elapsed:.1f} s")
        print(f"摄像头帧       : {stats['camera_count']}")
        print(f"NPU inference  : {stats['npu_count']}")
        print(f"Postprocess    : {stats['post_count']}")
        print(f"平均 FPS       : {avg_fps:.2f}")
        print(f"平均 NPU       : {avg_npu_ms:.2f} ms")
        print(f"平均 POST      : {avg_post_ms:.2f} ms")
        _extra_counts = stats.get("extra_cam_counts", {})
        _extra_el = stats.get("extra_cam_elapsed", 0.0)
        for _dev, _cnt in _extra_counts.items():
            _fps = (_cnt / _extra_el) if _extra_el > 0 else 0.0
            print(f"额外相机 {_dev}: {_cnt} 帧 / {_extra_el:.1f}s = {_fps:.2f} fps")
        print("=" * 58)


if __name__ == "__main__":
    main()
