#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MppH264Encoder - MPP 硬件 H264 编码器（RK3588 VENC）
=====================================================
用 librockchip_mpp.so 的 VENC 接口做 H264 硬件编码，
输入 BGR numpy 帧，输出 H264 字节流（逐帧返回，含 SPS/PPS/IDR/P 帧）。

用法:
    enc = MppH264Encoder(width, height, bitrate_kbps=2000, fps=30)
    h264_bytes = enc.encode(bgr_frame)   # bytes，可写入 .h264 文件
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
MPP_VIDEO_CodingAVC = 7            # H264

MPP_OK = 0

# MppMetaKey
KEY_OUTPUT_PACKET = (ord('o') << 24) | (ord('p') << 16) | (ord('k') << 8) | ord('t')   # 'opkt'
KEY_MOTION_INFO   = (ord('m') << 24) | (ord('v') << 16) | (ord('i') << 8) | ord('f')   # 'mvif'
KEY_INPUT_BLOCK   = (ord('i') << 24) | (ord('b') << 16) | (ord('l') << 8) | ord('k')   # 'iblk'

# MppFrameFormat
MPP_FMT_YUV420SP = 0x00000000       # NV12
MPP_FMT_YUV420P  = 0x00000004       # I420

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

# RC 模式
MPP_ENC_RC_MODE_VBR = 0
MPP_ENC_RC_MODE_CBR = 1
MPP_ENC_RC_MODE_FIXQP = 2


class MppH264Encoder:
    """MPP VENC H264 硬件编码器，输入 BGR 帧，输出 H264 bytes"""

    def __init__(self, width, height, bitrate_kbps=2000, fps=30, gop=60):
        self.width = width
        self.height = height
        self.bitrate_kbps = bitrate_kbps
        self.fps = fps
        self.gop = gop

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
        L.mpp_meta_set_s32.restype = ctypes.c_int
        L.mpp_meta_set_s32.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32]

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

        # MppApi 函数指针布局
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

        # ---- mpp_init：ENC + AVC ----
        ret = L.mpp_init(self.ctx, MPP_CTX_ENC, MPP_VIDEO_CodingAVC)
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_init 失败: {ret}")

        # ---- 编码器配置 ----
        self._setup_cfg()

        # ---- 输入 buffer（NV12，循环复用 4 个）----
        self.in_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.in_grp),
                                     MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE,
                                     MPP_BUFFER_INTERNAL,
                                     b"h264e", b"in_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get(in) 失败: {ret}")

        self.header_size = 64 * 1024
        self.frame_size = self.hor_stride * self.ver_stride * 3 // 2
        self.in_buf_size = self.frame_size + self.header_size
        self.in_bufs = []
        for i in range(4):
            b = ctypes.c_void_p()
            ret = L.mpp_buffer_get_with_tag(self.in_grp, ctypes.byref(b),
                                            self.in_buf_size, b"h264e", b"in_buf")
            if ret != MPP_OK:
                raise RuntimeError(f"mpp_buffer_get(in[{i}]) 失败: {ret}")
            self.in_bufs.append(b)
        self.in_buf_idx = 0

        # ---- 输出 packet buffer ----
        self.pkt_grp = ctypes.c_void_p()
        ret = L.mpp_buffer_group_get(ctypes.byref(self.pkt_grp),
                                     MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE,
                                     MPP_BUFFER_INTERNAL,
                                     b"h264e", b"pkt_grp")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_group_get(pkt) 失败: {ret}")

        self.pkt_bufs = []
        for i in range(4):
            b = ctypes.c_void_p()
            ret = L.mpp_buffer_get_with_tag(self.pkt_grp, ctypes.byref(b),
                                            self.frame_size, b"h264e", b"pkt_buf")
            if ret != MPP_OK:
                raise RuntimeError(f"mpp_buffer_get(pkt[{i}]) 失败: {ret}")
            self.pkt_bufs.append(b)
        self.pkt_buf_idx = 0

        # ---- motion info buffer（官方 demo 关键：编码器硬件强制需要）----
        self.mdinfo_size = ((self.hor_stride + 63) // 64) * ((self.ver_stride + 63) // 64) * 32
        self.md_buf = ctypes.c_void_p()
        ret = L.mpp_buffer_get_with_tag(self.in_grp, ctypes.byref(self.md_buf),
                                        self.mdinfo_size, b"h264e", b"md_info")
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_buffer_get(md_info) 失败: {ret}")

        self.frame_count = 0
        print(f"[*] MPP H264 编码器就绪 ({width}x{height}, "
              f"{bitrate_kbps}kbps, {fps}fps, gop={gop})")

    def _setup_cfg(self):
        L = self.lib
        self.cfg = ctypes.c_void_p()
        ret = L.mpp_enc_cfg_init(ctypes.byref(self.cfg))
        if ret != MPP_OK:
            raise RuntimeError(f"mpp_enc_cfg_init 失败: {ret}")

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
        L.mpp_enc_cfg_set_s32(self.cfg, b"codec:type", MPP_VIDEO_CodingAVC)

        # ---- RC 码率控制（H264 用 CBR 码率控制）----
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:mode", MPP_ENC_RC_MODE_CBR)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:bps_target", self.bitrate_kbps * 1000)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:bps_max", self.bitrate_kbps * 1000 * 17 // 16)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:bps_min", self.bitrate_kbps * 1000 * 15 // 16)
        # 帧率
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_flex", 0)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_num", self.fps)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_in_denorm", 1)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_flex", 0)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_num", self.fps)
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:fps_out_denorm", 1)
        # gop
        L.mpp_enc_cfg_set_s32(self.cfg, b"rc:gop", self.gop)

        # 提交配置
        ret = self._control(self.ctx, 0x00320001, self.cfg)
        if ret != MPP_OK:
            raise RuntimeError(f"MPP_ENC_SET_CFG 失败: {ret}")

    def encode(self, bgr):
        """编码一帧 BGR，返回 H264 bytes（内部先转 NV12 再硬编码）"""
        h = self.height
        w = self.width
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        h2 = h // 2
        w2 = w // 2
        y_plane = i420[:h]                                    # (h, w)
        u_plane = i420[h:h + h2 // 2].reshape(h2, w2)         # (h/2, w/2)
        v_plane = i420[h + h2 // 2:h + h2].reshape(h2, w2)    # (h/2, w/2)
        return self.encode_nv12(y_plane, u_plane, v_plane)

    def encode_nv12(self, y_plane, u_plane, v_plane):
        """直接编码 NV12（Y/U/V 平面），返回 H264 bytes"""
        L = self.lib
        h = self.height
        w = self.width
        h2 = h // 2

        uv_interleaved = np.stack([u_plane, v_plane], axis=-1).reshape(h2, w)

        in_buf = self.in_bufs[self.in_buf_idx]
        self.in_buf_idx = (self.in_buf_idx + 1) % len(self.in_bufs)

        L.mpp_buffer_sync_begin_f(in_buf, 0, b"h264e")
        in_ptr = L.mpp_buffer_get_ptr_with_caller(in_buf, b"h264e")

        if self.hor_stride == w and self.ver_stride == h:
            nv12 = np.concatenate([y_plane.reshape(-1), uv_interleaved.reshape(-1)])
            ctypes.memmove(in_ptr, nv12.ctypes.data, nv12.nbytes)
        else:
            y_full = np.zeros((self.ver_stride, self.hor_stride), dtype=np.uint8)
            y_full[:h, :w] = y_plane
            uv_full = np.zeros((self.ver_stride // 2, self.hor_stride), dtype=np.uint8)
            uv_full[:h2, :w] = uv_interleaved
            ctypes.memmove(in_ptr, y_full.ctypes.data, y_full.nbytes)
            ctypes.memmove(in_ptr + self.hor_stride * self.ver_stride,
                           uv_full.ctypes.data, uv_full.nbytes)

        L.mpp_buffer_sync_end_f(in_buf, 0, b"h264e")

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
        L.mpp_frame_set_pts(frame, self.frame_count)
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
        h264 = ctypes.string_at(data_ptr, data_size) if data_ptr and data_size else b""

        L.mpp_packet_deinit(ctypes.byref(out_packet))
        L.mpp_frame_deinit(ctypes.byref(frame))
        return h264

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

    # ---- 自测：编码若干帧，写入 .h264 文件 ----
    w, h = 640, 480
    enc = MppH264Encoder(w, h, bitrate_kbps=2000, fps=30, gop=30)

    # 造一帧带内容的图
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(frame, (50, 50), (400, 300), (0, 255, 0), -1)
    cv2.circle(frame, (500, 200), 80, (0, 0, 255), -1)
    cv2.putText(frame, "MPP H264e test", (60, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # 编码 30 帧（首帧为 IDR，含 SPS/PPS）
    n = 30
    out_path = "/tmp/mpp_h264e_test.h264"
    t0 = time.perf_counter()
    total = 0
    fail = 0
    with open(out_path, "wb") as f:
        for i in range(n):
            # 让画面轻微变化，产生 P 帧
            moving = frame.copy()
            cv2.circle(moving, (100 + i * 10, 300), 40, (255, 0, 0), -1)
            d = enc.encode(moving)
            if d:
                f.write(d)
                total += len(d)
            else:
                fail += 1
    t1 = time.perf_counter()

    if fail < n:
        print(f"编码 {n} 帧: 成功 {n - fail}, 失败 {fail}, "
              f"总码流 {total} 字节, 平均 {total / max(n - fail, 1):.0f} 字节/帧")
        print(f"总耗时 {(t1 - t0) * 1000:.1f}ms, 平均 {(t1 - t0) * 1000 / n:.2f}ms/帧")
        print(f"输出 -> {out_path}")
        # 打印首帧起始字节（应为 Annex-B 起始码 00 00 00 01）
        with open(out_path, "rb") as f:
            head = f.read(16)
        print(f"文件头 16 字节: {head.hex(' ')}")
        print("提示: 可用 ffmpeg 转 mp4 验证:")
        print(f"  ffmpeg -i {out_path} -c copy /tmp/mpp_h264e_test.mp4")
    else:
        print(f"编码全部失败 (fail={fail})")

    enc.close()
    print("[*] 测试结束")
