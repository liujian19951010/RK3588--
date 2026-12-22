#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MppCamera - V4L2 原始 MJPG 抓帧 + MPP 硬件 JPEG 解码
====================================================
绕过 OpenCV 软解码，用 RK3588 的 JPEG 硬件解码器（JPEGd）解码 MJPG 帧。
接口与 cv2.VideoCapture.read() 兼容，可直接替换到检测流程中。

用法:
    cam = MppCamera("/dev/video20", width=1280, height=720)
    ret, bgr = cam.read()   # bgr: numpy (H, W, 3) uint8
    cam.close()

依赖:
    librockchip_mpp.so (librockchip-mpp 包)
"""

import ctypes
import fcntl
import mmap
import os
import time
import errno
import queue
import threading
import numpy as np
import cv2


# ============================================================
# RGA 硬件 YUV->BGR（rga_cvt.so），失败自动回退 cv2 软转
# ============================================================
_RGA_LIB = None


def _load_rga():
    global _RGA_LIB
    if _RGA_LIB is not None:
        return _RGA_LIB
    try:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rga_cvt.so")
        lib = ctypes.CDLL(so)
        lib.rga_init.restype = ctypes.c_int
        lib.rga_init.argtypes = []
        lib.rga_cvt_yuv2bgr.restype = ctypes.c_int
        lib.rga_cvt_yuv2bgr.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.rga_init()
        print("[*] RGA 硬件 YUV->BGR 已启用")
        _RGA_LIB = lib
    except Exception as e:
        print(f"[!] RGA 不可用，回退软转: {e}")
        _RGA_LIB = False
    return _RGA_LIB


# ============================================================
# V4L2 常量与结构体
# ============================================================

def _IOC(d, t, nr, size):
    return (d << 30) | (size << 16) | (t << 8) | nr

def _IOW(t, nr, size):  return _IOC(1, t, nr, size)
def _IOWR(t, nr, size): return _IOC(3, t, nr, size)

V = 0x56
VIDIOC_S_FMT = _IOWR(V, 5, 208)
VIDIOC_REQBUFS = _IOWR(V, 8, 20)
VIDIOC_QUERYBUF = _IOWR(V, 9, 88)
VIDIOC_QBUF = _IOWR(V, 15, 88)
VIDIOC_DQBUF = _IOWR(V, 17, 88)
VIDIOC_STREAMON = _IOW(V, 18, 4)
VIDIOC_STREAMOFF = _IOW(V, 19, 4)
VIDIOC_G_PARM = _IOWR(V, 21, 204)
VIDIOC_S_PARM = _IOWR(V, 22, 204)


class v4l2_pix_format(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32), ("height", ctypes.c_uint32),
        ("pixelformat", ctypes.c_uint32), ("field", ctypes.c_uint32),
        ("bytesperline", ctypes.c_uint32), ("sizeimage", ctypes.c_uint32),
        ("colorspace", ctypes.c_uint32), ("priv", ctypes.c_uint32),
        ("flags", ctypes.c_uint32), ("ycbcr_enc", ctypes.c_uint32),
        ("quantization", ctypes.c_uint32), ("xfer_func", ctypes.c_uint32),
    ]


class v4l2_format(ctypes.Structure):
    # 标准 v4l2_format：type(4B) + 4B padding + union(8字节对齐)
    # offsetof(fmt.pix) = 8（union 里 pix_mp 含 __u64 需 8 字节对齐）
    # 总大小 208 字节
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("_align", ctypes.c_uint32),  # padding
        ("fmt_pix", v4l2_pix_format),
        ("_pad", ctypes.c_uint8 * (208 - 8 - 48)),
    ]


class v4l2_requestbuffers(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint32), ("type", ctypes.c_uint32),
        ("memory", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 2),
    ]


class v4l2_timecode(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("frames", ctypes.c_uint8), ("seconds", ctypes.c_uint8),
        ("minutes", ctypes.c_uint8), ("hours", ctypes.c_uint8),
        ("userbits", ctypes.c_uint8 * 4),
    ]


class v4l2_buffer(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32), ("type", ctypes.c_uint32),
        ("bytesused", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("field", ctypes.c_uint32), ("timestamp", ctypes.c_long * 2),
        ("timecode", v4l2_timecode), ("sequence", ctypes.c_uint32),
        ("memory", ctypes.c_uint32), ("m", ctypes.c_ulong),
        ("length", ctypes.c_uint32), ("reserved2", ctypes.c_uint32),
        ("request_fd", ctypes.c_int32),
    ]


class v4l2_fract(ctypes.Structure):
    _fields_ = [
        ("numerator", ctypes.c_uint32),
        ("denominator", ctypes.c_uint32),
    ]


class v4l2_captureparm(ctypes.Structure):
    _fields_ = [
        ("capability", ctypes.c_uint32),
        ("capturemode", ctypes.c_uint32),
        ("timeperframe", v4l2_fract),
        ("extendedmode", ctypes.c_uint32),
        ("readbuffers", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
    ]


class v4l2_streamparm(ctypes.Structure):
    # 内核结构 sizeof=204：type(4) + union raw_data[200]，必须补齐，
    # 否则 copy_from_user 会越界读取
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("parm", v4l2_captureparm),
        ("_raw_pad", ctypes.c_uint8 * 160),
    ]


# ============================================================
# MPP 常量
# ============================================================

MPP_CTX_DEC = 0
MPP_VIDEO_CodingMJPEG = 8
MPP_OK = 0

# KEY_* = FOURCC_META(...)
KEY_OUTPUT_FRAME = (ord('o') << 24) | (ord('f') << 16) | (ord('r') << 8) | ord('m')
KEY_INPUT_PACKET = (ord('i') << 24) | (ord('p') << 16) | (ord('k') << 8) | ord('t')

MPP_BUFFER_TYPE_DRM = 3
MPP_BUFFER_INTERNAL = 0

MPP_FMT_YUV420SP = 0   # NV12
MPP_FMT_YUV422SP = 2   # NV16


# ============================================================
# V4L2 原始 MJPG 读取器
# ============================================================

class V4L2RawReader:
    def __init__(self, dev, width, height, fps=30):
        self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        fmt = v4l2_format()
        fmt.type = 1
        fmt.fmt_pix.width = width
        fmt.fmt_pix.height = height
        fmt.fmt_pix.pixelformat = 0x47504A4D  # MJPG
        fmt.fmt_pix.field = 1  # V4L2_FIELD_NONE
        fcntl.ioctl(self.fd, VIDIOC_S_FMT, fmt)
        self.width = fmt.fmt_pix.width
        self.height = fmt.fmt_pix.height
        print(f"[*] V4L2 MJPG: {self.width}x{self.height}")

        # 协商帧率（UVC 摄像头不设帧率会默认协商到很低的 fps，导致采集变慢）
        if fps and fps > 0:
            try:
                parm = v4l2_streamparm()
                parm.type = 1  # V4L2_BUF_TYPE_VIDEO_CAPTURE
                # ctypes 里 parm.parm 直接是 v4l2_captureparm（含 timeperframe）
                parm.parm.timeperframe.numerator = 1
                parm.parm.timeperframe.denominator = fps
                fcntl.ioctl(self.fd, VIDIOC_S_PARM, parm)
                _num = parm.parm.timeperframe.numerator or 1
                _den = parm.parm.timeperframe.denominator or 0
                print(f"[*] V4L2 帧率协商: {_den / _num:.0f} fps (请求 {fps})")
            except Exception as e:
                print(f"[!] 设置 V4L2 帧率失败 ({fps}fps): {e}")

        req = v4l2_requestbuffers()
        req.count = 4; req.type = 1; req.memory = 1  # V4L2_MEMORY_MMAP
        fcntl.ioctl(self.fd, VIDIOC_REQBUFS, req)

        self.buffers = []
        for i in range(req.count):
            buf = v4l2_buffer()
            buf.type = 1; buf.memory = 1; buf.index = i
            fcntl.ioctl(self.fd, VIDIOC_QUERYBUF, buf)
            mm = mmap.mmap(self.fd, buf.length, offset=buf.m)
            self.buffers.append((buf, mm))
            fcntl.ioctl(self.fd, VIDIOC_QBUF, buf)

        fcntl.ioctl(self.fd, VIDIOC_STREAMON, ctypes.c_uint32(1))

        # 采集细分统计：t_dq 累计 DQBUF 阻塞等待 + JPEG 拷贝时长
        self.t_dq = 0.0
        self.n_read = 0

    def read_raw_jpeg(self, timeout=1.0):
        _t0 = time.perf_counter()
        buf = v4l2_buffer()
        buf.type = 1; buf.memory = 1
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                fcntl.ioctl(self.fd, VIDIOC_DQBUF, buf)
                break
            except OSError as e:
                if e.errno == errno.EAGAIN:
                    time.sleep(0.002)
                    continue
                return None
        else:
            return None
        mm = self.buffers[buf.index][1]
        # 关键：用切片读取（不推进 mmap 位置），避免多次读取时位置累积导致数据错乱
        data = bytes(mm[:buf.bytesused])
        fcntl.ioctl(self.fd, VIDIOC_QBUF, buf)
        self.t_dq += time.perf_counter() - _t0
        self.n_read += 1
        return data

    def close(self):
        try:
            fcntl.ioctl(self.fd, VIDIOC_STREAMOFF, ctypes.c_uint32(1))
        except Exception:
            pass
        os.close(self.fd)


# ============================================================
# MPP JPEG 硬件解码器（MppTask 高级任务模式）
# ============================================================

class MppJpegDecoder:
    def __init__(self, width, height):
        self.lib = ctypes.CDLL("librockchip_mpp.so")
        self.ctx = ctypes.c_void_p()
        self.mpi = ctypes.c_void_p()
        self.width = width
        self.height = height
        self.hor_stride = (width + 15) & ~15
        self.ver_stride = (height + 15) & ~15

        L = self.lib
        # ---- 基础 ----
        L.mpp_create.restype = ctypes.c_int
        L.mpp_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_init.restype = ctypes.c_int
        L.mpp_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.mpp_destroy.restype = ctypes.c_int
        L.mpp_destroy.argtypes = [ctypes.c_void_p]
        # ---- packet ----
        L.mpp_packet_init_with_buffer.restype = ctypes.c_int
        L.mpp_packet_init_with_buffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        L.mpp_packet_deinit.restype = ctypes.c_int
        L.mpp_packet_deinit.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        # ---- frame ----
        L.mpp_frame_init.restype = ctypes.c_int
        L.mpp_frame_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_frame_deinit.restype = ctypes.c_int
        L.mpp_frame_deinit.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_frame_set_buffer.restype = None
        L.mpp_frame_set_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.mpp_frame_set_width.restype = None
        L.mpp_frame_set_width.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.mpp_frame_set_height.restype = None
        L.mpp_frame_set_height.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.mpp_frame_set_hor_stride.restype = None
        L.mpp_frame_set_hor_stride.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.mpp_frame_set_ver_stride.restype = None
        L.mpp_frame_set_ver_stride.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.mpp_frame_get_width.restype = ctypes.c_uint32
        L.mpp_frame_get_width.argtypes = [ctypes.c_void_p]
        L.mpp_frame_get_height.restype = ctypes.c_uint32
        L.mpp_frame_get_height.argtypes = [ctypes.c_void_p]
        L.mpp_frame_get_hor_stride.restype = ctypes.c_uint32
        L.mpp_frame_get_hor_stride.argtypes = [ctypes.c_void_p]
        L.mpp_frame_get_ver_stride.restype = ctypes.c_uint32
        L.mpp_frame_get_ver_stride.argtypes = [ctypes.c_void_p]
        L.mpp_frame_get_buffer.restype = ctypes.c_void_p
        L.mpp_frame_get_buffer.argtypes = [ctypes.c_void_p]
        L.mpp_frame_get_fmt.restype = ctypes.c_uint32
        L.mpp_frame_get_fmt.argtypes = [ctypes.c_void_p]
        # ---- buffer group ----
        L.mpp_buffer_group_get.restype = ctypes.c_int
        L.mpp_buffer_group_get.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int,
                                           ctypes.c_char_p, ctypes.c_char_p]
        L.mpp_buffer_group_put.restype = ctypes.c_int
        L.mpp_buffer_group_put.argtypes = [ctypes.c_void_p]
        L.mpp_buffer_get_with_tag.restype = ctypes.c_int
        L.mpp_buffer_get_with_tag.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                              ctypes.c_char_p, ctypes.c_char_p]
        L.mpp_buffer_put_with_caller.restype = ctypes.c_int
        L.mpp_buffer_put_with_caller.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.mpp_buffer_get_ptr_with_caller.restype = ctypes.c_void_p
        L.mpp_buffer_get_ptr_with_caller.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        # ---- task meta ----
        L.mpp_task_meta_set_packet.restype = ctypes.c_int
        L.mpp_task_meta_set_packet.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.mpp_task_meta_set_frame.restype = ctypes.c_int
        L.mpp_task_meta_set_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.mpp_task_meta_get_frame.restype = ctypes.c_int
        L.mpp_task_meta_get_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]

        # ---- 创建 ----
        ret = L.mpp_create(ctypes.byref(self.ctx), ctypes.byref(self.mpi))
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_create 失败: {ret}")

        # MppApi 函数指针：[10]=poll [11]=dequeue [12]=enqueue
        self.api = ctypes.cast(self.mpi, ctypes.POINTER(ctypes.c_void_p))
        self._poll = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
        )(self.api[10])
        self._dequeue = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
        )(self.api[11])
        self._enqueue = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
        )(self.api[12])

        ret = L.mpp_init(self.ctx, MPP_CTX_DEC, MPP_VIDEO_CodingMJPEG)
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_init 失败: {ret}")

        # ---- 预分配输出帧（dec_advanced 关键：MJPEG 必须走此路径）----
        self.frame = ctypes.c_void_p()
        ret = L.mpp_frame_init(ctypes.byref(self.frame))
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_frame_init 失败: {ret}")
        L.mpp_frame_set_width(self.frame, self.width)
        L.mpp_frame_set_height(self.frame, self.height)
        L.mpp_frame_set_hor_stride(self.frame, self.hor_stride)
        L.mpp_frame_set_ver_stride(self.frame, self.ver_stride)

        # 输出 buffer group（DRM 内存）
        self.frm_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.frm_grp),
                                     MPP_BUFFER_TYPE_DRM, MPP_BUFFER_INTERNAL,
                                     b"jpegd", b"out_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get 失败: {ret}")

        # JPEG 可能 YUV420 或 YUV422，官方用 4 倍 w*h 大小
        self.frm_buf = ctypes.c_void_p()
        ret = L.mpp_buffer_get_with_tag(self.frm_grp, ctypes.byref(self.frm_buf),
                                        self.hor_stride * self.ver_stride * 4,
                                        b"jpegd", b"out_buf")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_get 失败: {ret}")

        L.mpp_frame_set_buffer(self.frame, self.frm_buf)

        # 输入 buffer 预分配（固定大小，循环复用，避免每帧 get/put 导致 DRM 堆耗尽）
        # 1280x720 JPEG 约 100KB，用 width*height*2 (1.8MB) 足够保险
        self.in_buf_size = width * height * 2
        self.in_bufs = []
        self.in_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.in_grp),
                                     MPP_BUFFER_TYPE_DRM, MPP_BUFFER_INTERNAL,
                                     b"jpegd", b"in_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get(in) 失败: {ret}")

        # 预分配 4 个输入 buffer，循环复用
        for i in range(4):
            b = ctypes.c_void_p()
            ret = L.mpp_buffer_get_with_tag(self.in_grp, ctypes.byref(b),
                                            self.in_buf_size, b"jpegd", b"in_buf")
            if ret != MPP_OK:
                raise RuntimeError(f"mpp_buffer_get(in[{i}]) 失败: {ret}")
            self.in_bufs.append(b)
        self.in_buf_idx = 0

        print("[*] MPP JPEG 解码器就绪")

        # 解码细分统计：t_dec 累计 MPP 硬解 + DRM 拷贝，t_cvt 累计 YUV→BGR 转换
        self.t_dec = 0.0
        self.t_cvt = 0.0
        self.n_dec = 0

        self._rga = _load_rga()
        self._rga_fail = 0
        self._bgr_buf = np.empty((height, width, 3), dtype=np.uint8)

    def decode(self, jpeg_data):
        """解码一帧 JPEG，返回 BGR numpy 数组（MppTask 高级任务模式）"""
        L = self.lib
        n = len(jpeg_data)

        if n > self.in_buf_size:
            return None

        # ---- 循环复用预分配的输入 buffer ----
        in_buf = self.in_bufs[self.in_buf_idx]
        self.in_buf_idx = (self.in_buf_idx + 1) % len(self.in_bufs)
        in_ptr = L.mpp_buffer_get_ptr_with_caller(in_buf, b"jpegd")
        ctypes.memmove(in_ptr, jpeg_data, n)

        # ---- packet 用 buffer 初始化 ----
        packet = ctypes.c_void_p()
        ret = L.mpp_packet_init_with_buffer(ctypes.byref(packet), in_buf)
        if ret != MPP_OK:
            return None
        # 实时帧不设置 EOS

        def _cleanup():
            L.mpp_packet_deinit(ctypes.byref(packet))

        # ---- MppTask 模式 ----
        # poll 用 100ms 超时（避免 BLOCK 永久卡死）
        ret = self._poll(self.ctx, 0, 100)  # INPUT
        if ret != MPP_OK:
            _cleanup(); return None

        task = ctypes.c_void_p()
        ret = self._dequeue(self.ctx, 0, ctypes.byref(task))
        if ret != MPP_OK or not task.value:
            _cleanup(); return None

        L.mpp_task_meta_set_packet(task, KEY_INPUT_PACKET, packet)
        L.mpp_task_meta_set_frame(task, KEY_OUTPUT_FRAME, self.frame)

        ret = self._enqueue(self.ctx, 0, task)
        if ret != MPP_OK:
            _cleanup(); return None

        _td0 = time.perf_counter()  # 硬解开始（含 DRM 拷贝）
        ret = self._poll(self.ctx, 1, 100)  # OUTPUT
        if ret != MPP_OK:
            _cleanup(); return None

        out_task = ctypes.c_void_p()
        ret = self._dequeue(self.ctx, 1, ctypes.byref(out_task))
        if ret != MPP_OK or not out_task.value:
            _cleanup(); return None

        frame_ret = ctypes.c_void_p()
        ret = L.mpp_task_meta_get_frame(out_task, KEY_OUTPUT_FRAME, ctypes.byref(frame_ret))
        if ret != MPP_OK or not frame_ret.value:
            self._enqueue(self.ctx, 1, out_task)
            _cleanup(); return None

        self._enqueue(self.ctx, 1, out_task)

        # ---- 从 frame 拿 buffer ----
        width = L.mpp_frame_get_width(frame_ret)
        height = L.mpp_frame_get_height(frame_ret)
        hor_stride = L.mpp_frame_get_hor_stride(frame_ret)
        ver_stride = L.mpp_frame_get_ver_stride(frame_ret)
        mpp_buf = L.mpp_frame_get_buffer(frame_ret)
        buf_ptr = L.mpp_buffer_get_ptr_with_caller(mpp_buf, b"jpegd")

        if not width or not height or not buf_ptr:
            _cleanup(); return None

        # 根据实际输出格式提取原始 YUV（JPEG 可能 NV12 或 NV16/YUV422）
        _td1 = time.perf_counter()
        fmt = L.mpp_frame_get_fmt(frame_ret) & 0x000fffff

        # 优先走 RGA 硬件转换（省掉 string_at 拷贝 + cvtColor 软转）
        bgr = None
        if self._rga:
            _src_fmt = 1 if fmt == MPP_FMT_YUV422SP else 0
            _r = self._rga.rga_cvt_yuv2bgr(
                buf_ptr, width, height, hor_stride, ver_stride, _src_fmt,
                self._bgr_buf.ctypes.data_as(ctypes.c_void_p),
            )
            if _r == 0:
                bgr = self._bgr_buf.copy()  # 拷贝一份，避免下一帧覆盖正在使用的图像
            else:
                self._rga_fail += 1
                if self._rga_fail == 1:
                    print(f"[!] RGA 转换失败({_r})，回退软转")

        if bgr is not None:
            pass
        elif fmt == MPP_FMT_YUV422SP:  # NV16：Y 平面 + 全分辨率交错 UV 平面（4:2:2 水平采样）
            total = hor_stride * ver_stride * 2
            raw = ctypes.string_at(buf_ptr, total)
            y = np.frombuffer(raw[:hor_stride * ver_stride], dtype=np.uint8).reshape(ver_stride, hor_stride)
            uv = np.frombuffer(raw[hor_stride * ver_stride:], dtype=np.uint8).reshape(ver_stride, hor_stride)
            yuyv = np.empty((ver_stride, hor_stride, 2), dtype=np.uint8)
            yuyv[:, :, 0] = y
            yuyv[:, 0::2, 1] = uv[:, 0::2]
            yuyv[:, 1::2, 1] = uv[:, 1::2]
            bgr = cv2.cvtColor(yuyv, cv2.COLOR_YUV2BGR_YUYV)
        else:  # NV12
            total = hor_stride * ver_stride * 3 // 2
            raw = ctypes.string_at(buf_ptr, total)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(ver_stride * 3 // 2, hor_stride)
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
            bgr = bgr[:height, :width]
        self.t_cvt += time.perf_counter() - _td1

        _cleanup()
        self.t_dec += time.perf_counter() - _td0
        self.n_dec += 1
        return bgr

    def close(self):
        self.lib.mpp_frame_deinit(ctypes.byref(self.frame))
        self.lib.mpp_buffer_group_put(self.frm_grp)
        self.lib.mpp_buffer_group_put(self.in_grp)
        self.lib.mpp_destroy(self.ctx)


# ============================================================
# MppCamera - 组合 V4L2 抓帧 + MPP 硬解
# ============================================================

class MppCamera:
    """V4L2 原始 MJPG 抓帧 + MPP 硬件解码，接口兼容 cv2.VideoCapture

    采用生产者-消费者异步流水线：
      抓帧线程 → _jpeg_q → 解码线程 → _bgr_q → read()
    抓帧（DQBUF + 拷贝）与解码（MPP + YUV→BGR）解耦并行，可达到摄像头
    物理上限（实测 1280x720 MJPG 可达 59.7fps）。
    """

    def __init__(self, dev, width=1280, height=720, fps=30):
        self.reader = V4L2RawReader(dev, width, height, fps)
        self.decoder = MppJpegDecoder(self.reader.width, self.reader.height)
        self.width = self.reader.width
        self.height = self.reader.height

        # 流水线缓冲：抓帧到解码队列容量 2（够解耦又不占内存），解码到读队列容量 1（实时）
        self._jpeg_q = queue.Queue(maxsize=2)
        self._bgr_q = queue.Queue(maxsize=1)
        self._dec_lock = threading.Lock()
        self._stop = threading.Event()

        self._cap_thread = threading.Thread(target=self._capture_loop, daemon=True, name="cam-cap")
        self._dec_thread = threading.Thread(target=self._decode_loop, daemon=True, name="cam-dec")
        self._cap_thread.start()
        self._dec_thread.start()
        print("[*] MPP 摄像头异步流水线已启动 (抓帧+解码并行)")

    def read(self):
        """返回 (ret, bgr_frame)，与 cv2.VideoCapture.read() 兼容。

        生产者-消费者流水线：
        - 后台抓帧线程持续 DQBUF，把原始 JPEG 推到 _jpeg_q
        - 后台解码线程从 _jpeg_q 取，做 MPP 解码 + YUV→BGR，推到 _bgr_q
        - read() 从 _bgr_q 取最新 BGR（容量 1，旧帧自动丢弃，保持实时性）
        """
        try:
            bgr = self._bgr_q.get(timeout=0.5)
        except Exception:
            return False, None
        # 关键：decode() 返回的是复用 DRM buffer 的视图，后台解码线程下一帧
        # 会原地覆盖同一块内存。这里必须 copy 一份，否则调用方持有的 frame
        # 内容会随时被改写（画面撕裂、检测框错位/消失）。
        return True, bgr.copy()

    def close(self):
        self._stop.set()
        # 等后台线程退出
        for t in (self._cap_thread, self._dec_thread):
            try:
                t.join(timeout=1.0)
            except Exception:
                pass
        try:
            self.decoder.close()
        except Exception:
            pass
        try:
            self.reader.close()
        except Exception:
            pass

    # ---------------------------------------------------------
    # 内部：抓帧 / 解码后台线程
    # ---------------------------------------------------------
    def _capture_loop(self):
        """抓帧线程：尽快 DQBUF + 拷贝到 JPEG bytes（不重 CPU）"""
        while not self._stop.is_set():
            try:
                jpeg = self.reader.read_raw_jpeg(timeout=0.5)
                if jpeg is None:
                    continue
                # 容量满则丢最旧的，保留最新帧（避免解码跟不上时积累延迟）
                if self._jpeg_q.full():
                    try:
                        self._jpeg_q.get_nowait()
                    except Exception:
                        pass
                try:
                    self._jpeg_q.put_nowait(jpeg)
                except Exception:
                    pass
            except Exception:
                pass

    def _decode_loop(self):
        """解码线程：从 _jpeg_q 取，做 MPP 解码 + YUV→BGR，推到 _bgr_q"""
        while not self._stop.is_set():
            try:
                jpeg = self._jpeg_q.get(timeout=0.5)
            except Exception:
                continue
            try:
                # MPP decoder 是有状态对象（input buffer 轮转复用，output frame 单例），
                # 必须加锁防止解码线程与外部调用冲突
                with self._dec_lock:
                    bgr = self.decoder.decode(jpeg)
                if bgr is None:
                    continue
                # 容量 1：read() 不够快时直接丢弃旧帧，保证实时性
                if self._bgr_q.full():
                    try:
                        self._bgr_q.get_nowait()
                    except Exception:
                        pass
                try:
                    self._bgr_q.put_nowait(bgr)
                except Exception:
                    pass
            except Exception:
                pass
