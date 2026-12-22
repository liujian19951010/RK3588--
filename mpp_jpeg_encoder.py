#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MppJpegEncoder - MPP 硬件 JPEG 编码器（RK3588 JPEGe）
=====================================================
用 librockchip_mpp.so 的 VENC 接口做 JPEG 硬件编码，
输入 BGR numpy 帧，输出 JPEG 字节流。

用法:
    enc = MppJpegEncoder(width, height, quality=85)
    jpeg_bytes = enc.encode(bgr_frame)   # bytes，可直接替换 cv2.imencode
    enc.close()

依赖:
    librockchip_mpp.so
"""

import ctypes
import numpy as np
import cv2


# ============================================================
# MPP 常量
# ============================================================

MPP_CTX_ENC = 1
MPP_VIDEO_CodingMJPEG = 8

MPP_OK = 0

# MppMetaKey (FOURCC_META: (a<<24)|(b<<16)|(c<<8)|d)
KEY_OUTPUT_PACKET = (ord('o') << 24) | (ord('p') << 16) | (ord('k') << 8) | ord('t')   # 'opkt'
KEY_MOTION_INFO   = (ord('m') << 24) | (ord('v') << 16) | (ord('i') << 8) | ord('f')   # 'mvif'

# MppFrameFormat
MPP_FMT_YUV420SP = 0x00000000   # NV12
MPP_FMT_YUV420P  = 0x00000004   # I420
MPP_FMT_YUV422SP = 0x00000002   # NV16

# MppBufferType
MPP_BUFFER_TYPE_DRM = 3
MPP_BUFFER_INTERNAL = 0
MPP_BUFFER_FLAGS_CACHABLE = 0x00020000

# MpiCmd
CMD_MODULE_CODEC = 0x00300000
CMD_CTX_ID_ENC = 0x00020000
MPP_ENC_CMD_BASE = CMD_MODULE_CODEC | CMD_CTX_ID_ENC
MPP_ENC_SET_CFG = MPP_ENC_CMD_BASE + 0
MPP_ENC_GET_CFG = MPP_ENC_CMD_BASE + 1
MPP_ENC_SET_PREP_CFG = MPP_ENC_CMD_BASE + 2
MPP_ENC_SET_RC_CFG = MPP_ENC_CMD_BASE + 4
MPP_ENC_SET_CODEC_CFG = MPP_ENC_CMD_BASE + 6
MPP_ENC_SET_IDR_FRAME = MPP_ENC_CMD_BASE + 8


class MppJpegEncoder:
    """MPP VENC JPEG 硬件编码器，输入 BGR 帧，输出 JPEG bytes"""

    def __init__(self, width, height, quality=85):
        self.width = width
        self.height = height
        self.quality = quality

        # 16 对齐的 stride
        self.hor_stride = (width + 15) & ~15
        self.ver_stride = (height + 15) & ~15

        self.lib = ctypes.CDLL("librockchip_mpp.so")
        L = self.lib

        # ---- 基础 ----
        L.mpp_create.restype = ctypes.c_int
        L.mpp_create.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_init.restype = ctypes.c_int
        L.mpp_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.mpp_destroy.restype = ctypes.c_int
        L.mpp_destroy.argtypes = [ctypes.c_void_p]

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
        L.mpp_frame_set_fmt.restype = None
        L.mpp_frame_set_fmt.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.mpp_frame_set_pts.restype = None
        L.mpp_frame_set_pts.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        L.mpp_frame_set_eos.restype = None
        L.mpp_frame_set_eos.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

        # ---- packet ----
        L.mpp_packet_init.restype = ctypes.c_int
        L.mpp_packet_init.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_size_t]
        L.mpp_packet_init_with_buffer.restype = ctypes.c_int
        L.mpp_packet_init_with_buffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        L.mpp_packet_deinit.restype = ctypes.c_int
        L.mpp_packet_deinit.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_packet_get_data.restype = ctypes.c_void_p
        L.mpp_packet_get_data.argtypes = [ctypes.c_void_p]
        L.mpp_packet_get_size.restype = ctypes.c_size_t
        L.mpp_packet_get_size.argtypes = [ctypes.c_void_p]
        L.mpp_packet_get_pos.restype = ctypes.c_void_p
        L.mpp_packet_get_pos.argtypes = [ctypes.c_void_p]
        L.mpp_packet_get_length.restype = ctypes.c_size_t
        L.mpp_packet_get_length.argtypes = [ctypes.c_void_p]
        L.mpp_packet_set_length.restype = None
        L.mpp_packet_set_length.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

        # ---- buffer group ----
        L.mpp_buffer_group_get.restype = ctypes.c_int
        L.mpp_buffer_group_get.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int,
                                           ctypes.c_char_p, ctypes.c_char_p]
        L.mpp_buffer_group_put.restype = ctypes.c_int
        L.mpp_buffer_group_put.argtypes = [ctypes.c_void_p]
        L.mpp_buffer_get_with_tag.restype = ctypes.c_int
        L.mpp_buffer_get_with_tag.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                              ctypes.c_char_p, ctypes.c_char_p]
        L.mpp_buffer_get_ptr_with_caller.restype = ctypes.c_void_p
        L.mpp_buffer_get_ptr_with_caller.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.mpp_buffer_sync_begin_f.restype = ctypes.c_int
        L.mpp_buffer_sync_begin_f.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p]
        L.mpp_buffer_sync_end_f.restype = ctypes.c_int
        L.mpp_buffer_sync_end_f.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p]

        # ---- meta ----
        L.mpp_frame_get_meta.restype = ctypes.c_void_p
        L.mpp_frame_get_meta.argtypes = [ctypes.c_void_p]
        L.mpp_meta_set_packet.restype = ctypes.c_int
        L.mpp_meta_set_packet.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        L.mpp_meta_set_buffer.restype = ctypes.c_int
        L.mpp_meta_set_buffer.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]

        # ---- enc cfg ----
        L.mpp_enc_cfg_init.restype = ctypes.c_int
        L.mpp_enc_cfg_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.mpp_enc_cfg_deinit.restype = ctypes.c_int
        L.mpp_enc_cfg_deinit.argtypes = [ctypes.c_void_p]
        L.mpp_enc_cfg_set_s32.restype = ctypes.c_int
        L.mpp_enc_cfg_set_s32.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        L.mpp_enc_cfg_set_u32.restype = ctypes.c_int
        L.mpp_enc_cfg_set_u32.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]

        # ---- 创建 ----
        self.ctx = ctypes.c_void_p()
        self.mpi = ctypes.c_void_p()
        ret = L.mpp_create(ctypes.byref(self.ctx), ctypes.byref(self.mpi))
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_create 失败: {ret}")

        # MppApi 函数指针布局（与 mpp_h264_encoder.py 实测一致）
        #   api[5] = encode_put_frame
        #   api[6] = encode_get_packet
        #   api[13] = reset
        #   api[14] = control
        self.api = ctypes.cast(self.mpi, ctypes.POINTER(ctypes.c_void_p))

        self._encode_put_frame = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        )(self.api[5])
        self._encode_get_packet = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )(self.api[6])
        self._control = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
        )(self.api[14])
        self._reset = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p
        )(self.api[13])

        # ---- mpp_init：ENC + MJPEG ----
        ret = L.mpp_init(self.ctx, MPP_CTX_ENC, MPP_VIDEO_CodingMJPEG)
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_init 失败: {ret}")

        # ---- 编码器配置 ----
        self._setup_cfg()

        # ---- 输入 buffer（NV12，循环复用 4 个） ----
        self.in_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.in_grp),
                                     MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE,
                                     MPP_BUFFER_INTERNAL,
                                     b"jpege", b"in_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get(in) 失败: {ret}")

        # 输入 buffer 大小：NV12 + 头部预留
        self.header_size = 64 * 1024
        self.frame_size = self.hor_stride * self.ver_stride * 3 // 2
        self.in_buf_size = self.frame_size + self.header_size
        self.in_bufs = []
        for i in range(4):
            b = ctypes.c_void_p()
            ret = L.mpp_buffer_get_with_tag(self.in_grp, ctypes.byref(b),
                                            self.in_buf_size, b"jpege", b"in_buf")
            if ret != MPP_OK:
                raise RuntimeError(f"mpp_buffer_get(in[{i}]) 失败: {ret}")
            self.in_bufs.append(b)
        self.in_buf_idx = 0

        # ---- 输出 packet buffer ----
        self.pkt_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.pkt_grp),
                                     MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE,
                                     MPP_BUFFER_INTERNAL,
                                     b"jpege", b"pkt_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get(pkt) 失败: {ret}")

        self.pkt_bufs = []
        for i in range(4):
            b = ctypes.c_void_p()
            ret = L.mpp_buffer_get_with_tag(self.pkt_grp, ctypes.byref(b),
                                            self.frame_size, b"jpege", b"pkt_buf")
            if ret != MPP_OK:
                raise RuntimeError(f"mpp_buffer_get(pkt[{i}]) 失败: {ret}")
            self.pkt_bufs.append(b)
        self.pkt_buf_idx = 0

        # ---- motion info buffer（官方 demo 关键：编码器硬件强制需要）----
        # RK3588 公式：mdinfo_size = (ALIGN(w,64)>>6) * (ALIGN(h,64)>>6) * 32
        self.mdinfo_size = ((self.hor_stride + 63) // 64) * ((self.ver_stride + 63) // 64) * 32
        self.md_buf = ctypes.c_void_p()
        ret = L.mpp_buffer_get_with_tag(self.in_grp, ctypes.byref(self.md_buf),
                                        self.mdinfo_size, b"jpege", b"md_info")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_get(md_info) 失败: {ret}")

        self.frame_count = 0
        print(f"[*] MPP JPEG 编码器就绪 ({width}x{height}, quality={quality})")

    def _setup_cfg(self):
        L = self.lib
        self.cfg = ctypes.c_void_p()
        ret = L.mpp_enc_cfg_init(ctypes.byref(self.cfg))
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_enc_cfg_init 失败: {ret}")

        # 先 GET_CFG 获取默认配置
        ret = self._control(self.ctx, MPP_ENC_GET_CFG, self.cfg)
        if ret != MPP_OK:
            raise RuntimeError(f"MPP_ENC_GET_CFG 失败: {ret}")

        # prep：宽高 / stride / 格式
        L.mpp_enc_cfg_set_s32(self.cfg, b"prep:width", self.width)
        L.mpp_enc_cfg_set_s32(self.cfg, b"prep:height", self.height)
        L.mpp_enc_cfg_set_s32(self.cfg, b"prep:hor_stride", self.hor_stride)
        L.mpp_enc_cfg_set_s32(self.cfg, b"prep:ver_stride", self.ver_stride)
        L.mpp_enc_cfg_set_s32(self.cfg, b"prep:format", MPP_FMT_YUV420SP)

        # codec：类型
        L.mpp_enc_cfg_set_s32(self.cfg, b"codec:type", MPP_VIDEO_CodingMJPEG)

        # ---- RC 码率控制配置（关键：缺失会导致 rc_model_v2 空指针崩溃）----
        # MJPEG 官方默认用 FIXQP 模式
        MPP_ENC_RC_MODE_FIXQP = 2
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:mode", MPP_ENC_RC_MODE_FIXQP)
        # 帧率（注意：老库 key 名是 denorm 不是 denom）
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_flex", 0)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_num", 30)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_denorm", 1)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_flex", 0)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_num", 30)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_denorm", 1)
        # gop
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:gop", 60)

        # ---- JPEG 质量（官方 key 名是 jpeg:q_factor，范围 1-99）----
        q = max(1, min(99, self.quality))
        L.mpp_enc_cfg_set_s32(self.cfg, b"jpeg:q_factor", q)
        L.mpp_enc_cfg_set_s32(self.cfg, b"jpeg:qf_max", 99)
        L.mpp_enc_cfg_set_s32(self.cfg, b"jpeg:qf_min", 1)

        # 提交配置：老库 1.5.0 实际用 0x00320001（官方 demo 反汇编确认）
        # 新版头文件里 MPP_ENC_SET_CFG=0x00320000，但老库 ABI 是 0x00320001
        ret = self._control(self.ctx, 0x00320001, self.cfg)
        if ret != MPP_OK:
            raise RuntimeError(f"MPP_ENC_SET_CFG 失败: {ret}")

    def encode(self, bgr):
        """编码一帧 BGR，返回 JPEG bytes（内部先转 NV12 再硬编码）"""
        h = self.height
        w = self.width
        # BGR -> I420 (YUV420P)，提取 Y/U/V 平面
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        h2 = h // 2
        w2 = w // 2
        y_plane = i420[:h]                                    # (h, w)
        u_plane = i420[h:h + h2 // 2].reshape(h2, w2)         # (h/2, w/2)
        v_plane = i420[h + h2 // 2:h + h2].reshape(h2, w2)    # (h/2, w/2)
        return self.encode_nv12(y_plane, u_plane, v_plane)

    def encode_nv12(self, y_plane, u_plane, v_plane):
        """直接编码 NV12（Y/U/V 平面），跳过 BGR->YUV 转换，返回 JPEG bytes"""
        L = self.lib
        h = self.height
        w = self.width
        h2 = h // 2

        # 向量化构造交错 UV 平面：每行 [U0 V0 U1 V1 ...]
        uv_interleaved = np.stack([u_plane, v_plane], axis=-1).reshape(h2, w)

        in_buf = self.in_bufs[self.in_buf_idx]
        self.in_buf_idx = (self.in_buf_idx + 1) % len(self.in_bufs)

        # CPU 写前 sync begin（DMA buffer 缓存同步）
        L.mpp_buffer_sync_begin_f(in_buf, 0, b"jpege")
        in_ptr = L.mpp_buffer_get_ptr_with_caller(in_buf, b"jpege")

        # 构造连续 NV12 buffer 并一次拷贝
        if self.hor_stride == w and self.ver_stride == h:
            nv12 = np.concatenate([y_plane.reshape(-1), uv_interleaved.reshape(-1)])
            ctypes.memmove(in_ptr, nv12.ctypes.data, nv12.nbytes)
        else:
            # 通用路径：Y 和 UV 按 stride 填充
            y_full = np.zeros((self.ver_stride, self.hor_stride), dtype=np.uint8)
            y_full[:h, :w] = y_plane
            uv_full = np.zeros((self.ver_stride // 2, self.hor_stride), dtype=np.uint8)
            uv_full[:h2, :w] = uv_interleaved
            ctypes.memmove(in_ptr, y_full.ctypes.data, y_full.nbytes)
            ctypes.memmove(in_ptr + self.hor_stride * self.ver_stride,
                           uv_full.ctypes.data, uv_full.nbytes)

        # CPU 写后 sync end
        L.mpp_buffer_sync_end_f(in_buf, 0, b"jpege")

        # ---- 构造 MppFrame ----
        frame = ctypes.c_void_p()
        ret = L.mpp_frame_init(ctypes.byref(frame))
        if ret != MPP_OK:
            return None

        L.mpp_frame_set_width(frame, self.width)
        L.mpp_frame_set_height(frame, self.height)
        L.mpp_frame_set_hor_stride(frame, self.hor_stride)
        L.mpp_frame_set_ver_stride(frame, self.ver_stride)
        L.mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP)
        L.mpp_frame_set_eos(frame, 0)
        L.mpp_frame_set_buffer(frame, in_buf)
        self.frame_count += 1

        # ---- 关联输出 packet ----
        out_packet = ctypes.c_void_p()
        out_buf = self.pkt_bufs[self.pkt_buf_idx]
        self.pkt_buf_idx = (self.pkt_buf_idx + 1) % len(self.pkt_bufs)
        ret = L.mpp_packet_init_with_buffer(ctypes.byref(out_packet), out_buf)
        if ret != MPP_OK:
            L.mpp_frame_deinit(ctypes.byref(frame))
            return None

        L.mpp_packet_set_length(out_packet, 0)

        meta = L.mpp_frame_get_meta(frame)
        if meta:
            L.mpp_meta_set_packet(meta, KEY_OUTPUT_PACKET, out_packet)
            # 关联 motion info buffer（官方 demo 关键：缺失会导致硬件写空指针段错误）
            L.mpp_meta_set_buffer(meta, KEY_MOTION_INFO, self.md_buf)

        # ---- 简单接口编码 ----
        ret = self._encode_put_frame(self.ctx, frame)
        if ret != MPP_OK:
            L.mpp_packet_deinit(ctypes.byref(out_packet))
            L.mpp_frame_deinit(ctypes.byref(frame))
            return None

        ret = self._encode_get_packet(self.ctx, ctypes.byref(out_packet))
        if ret != MPP_OK or not out_packet.value:
            L.mpp_packet_deinit(ctypes.byref(out_packet))
            L.mpp_frame_deinit(ctypes.byref(frame))
            return None

        data_ptr = L.mpp_packet_get_pos(out_packet)
        data_size = L.mpp_packet_get_length(out_packet)
        jpeg = ctypes.string_at(data_ptr, data_size) if data_ptr and data_size else b""

        L.mpp_packet_deinit(ctypes.byref(out_packet))
        L.mpp_frame_deinit(ctypes.byref(frame))
        return jpeg

    def close(self):
        L = self.lib
        try:
            self._reset(self.ctx)
        except Exception:
            pass
        try:
            L.mpp_buffer_group_put(self.in_grp)
        except Exception:
            pass
        try:
            L.mpp_buffer_group_put(self.pkt_grp)
        except Exception:
            pass
        try:
            L.mpp_enc_cfg_deinit(self.cfg)
        except Exception:
            pass
        try:
            L.mpp_destroy(self.ctx)
        except Exception:
            pass


if __name__ == "__main__":
    import time

    # ---- 自测：编码一帧，校验输出是合法 JPEG，并写文件 ----
    w, h = 640, 480
    enc = MppJpegEncoder(w, h, quality=85)

    # 造一帧带内容的图（避免纯色导致编码结果无意义）
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (400, 300), (0, 255, 0), -1)
    cv2.circle(frame, (500, 200), 80, (0, 0, 255), -1)
    cv2.putText(frame, "MPP JPEGe test", (60, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # 编码 1 帧，验证
    t0 = time.perf_counter()
    jpeg = enc.encode(frame)
    t1 = time.perf_counter()

    if jpeg and len(jpeg) > 0:
        # 校验 JPEG 头
        ok = jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
        with open("/tmp/mpp_jpege_test.jpg", "wb") as f:
            f.write(jpeg)
        print(f"编码成功: {len(jpeg)} 字节, 耗时 {(t1-t0)*1000:.2f}ms, "
              f"JPEG头尾校验: {'OK' if ok else 'FAIL'} -> /tmp/mpp_jpege_test.jpg")

        # 用 OpenCV 读回验证可解码
        img = cv2.imread("/tmp/mpp_jpege_test.jpg")
        if img is not None:
            print(f"OpenCV 回读成功: shape={img.shape}")
        else:
            print("OpenCV 回读失败!")
    else:
        print(f"编码失败: jpeg={jpeg!r}")

    # 再压测 50 帧看平均耗时和稳定性
    n = 50
    t0 = time.perf_counter()
    total = 0
    fail = 0
    for i in range(n):
        d = enc.encode(frame)
        if d:
            total += len(d)
        else:
            fail += 1
    t1 = time.perf_counter()
    print(f"压测 {n} 帧: 总耗时 {(t1-t0)*1000:.1f}ms, "
          f"平均 {(t1-t0)*1000/n:.2f}ms/帧, 失败 {fail}, 平均码流 {total/max(n-fail,1):.0f} 字节")

    enc.close()
    print("[*] 测试结束")
