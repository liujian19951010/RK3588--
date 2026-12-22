#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RtspServer - 轻量级 RTSP + RTP/H264 推流服务器（纯 Python，无外部依赖）
=====================================================================

功能：
    接收 MppH264Encoder 输出的 Annex-B H264 字节流，
    打包成 RTP 并响应 RTSP 信令，供 VLC / ffplay 播放。

用法:
    srv = RtspServer(port=8554, path="stream")
    srv.start()
    srv.feed(h264_annexb_bytes)   # 每帧喂一次
    ...
    srv.stop()

播放:
    ffplay rtsp://<本机IP>:8554/stream
    vlc    rtsp://<本机IP>:8554/stream

实现说明:
    - RTSP 信令: OPTIONS / DESCRIBE / SETUP / PLAY / TEARDOWN
    - RTP 打包: RFC 6184 (H264 over RTP)，支持 FU-A 分片
    - 默认 TCP interleaved 传输（最稳定，避免 UDP 地址协商问题）
    - 也支持 UDP（client_port 协商）
"""

import socket
import struct
import threading
import time
import base64


# ============================================================
# H264 常量
# ============================================================

H264_NAL_SPS = 7
H264_NAL_PPS = 8
H264_NAL_IDR = 5


# ============================================================
# 工具：Annex-B 字节流 -> NAL 单元列表
# ============================================================

def annexb_to_nals(data):
    """把 Annex-B H264 字节流切分成 NAL 单元（去掉起始码）。

    返回 list[bytes]，每个元素是一个 NAL（含 NAL header，无起始码）。
    """
    nals = []
    i = 0
    n = len(data)
    while i < n:
        if i + 3 < n and data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            start_len = 3
        elif i + 4 < n and data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 0 and data[i + 3] == 1:
            start_len = 4
        else:
            i += 1
            continue

        start = i + start_len
        j = start
        while j < n:
            if j + 3 < n and data[j] == 0 and data[j + 1] == 0 and data[j + 2] == 1:
                break
            if j + 4 < n and data[j] == 0 and data[j + 1] == 0 and data[j + 2] == 0 and data[j + 3] == 1:
                break
            j += 1

        nal = data[start:j]
        if nal:
            nals.append(nal)
        i = j

    return nals


# ============================================================
# 单个客户端会话
# ============================================================

class _Session:
    """一个 RTSP 客户端会话，负责推流到该客户端。"""

    def __init__(self, session_id, conn, client_addr, transport="tcp",
                 interleaved=0, client_rtp_port=0):
        self.session_id = session_id
        self.conn = conn                    # RTSP TCP 连接（TCP 模式复用，UDP 模式仅取 peer IP）
        self.client_addr = client_addr      # (ip, port) 客户端地址
        self.transport = transport          # "tcp" 或 "udp"
        self.interleaved = interleaved      # TCP 模式下 RTP 的 interleaved channel
        self.client_rtp_port = client_rtp_port
        self.seq = 0
        self.timestamp = 0
        self.streaming = False
        self.thread = None
        self.udp_sock = None                # UDP 模式下的发送 socket
        self.udp_port = 0                   # 服务器 UDP 端口（用于 SETUP 回复）

    def __repr__(self):
        return f"<Session {self.session_id} {self.transport} {self.client_addr}>"


# ============================================================
# RTSP 服务器
# ============================================================

class RtspServer:
    """RTSP 推流服务器（单流，H264 over RTP）"""

    def __init__(self, port=8554, path="stream", width=1280, height=720, fps=30):
        self.port = port
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps if fps > 0 else 30

        self._sock = None
        self._running = False
        self._thread = None

        self._sessions = {}          # session_id -> _Session
        self._sessions_lock = threading.Lock()

        self._lock = threading.Lock()
        self._sps = b""
        self._pps = b""
        self._sps_pps_ready = False
        self._latest_nals = []
        self._latest_pts = 0.0

    # ---------- 生命周期 ----------

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("0.0.0.0", self.port))
        self._sock.listen(5)
        self._sock.settimeout(0.5)
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        print(f"[*] RTSP 服务器就绪: rtsp://<本机IP>:{self.port}/{self.path}")

    def stop(self):
        self._running = False
        with self._sessions_lock:
            sessions = list(self._sessions.values())
        for s in sessions:
            try:
                s.conn.close()
            except Exception:
                pass
        try:
            self._sock.close()
        except Exception:
            pass

    # ---------- 喂帧 ----------

    def feed(self, annexb_bytes):
        """喂入一帧 H264 Annex-B 字节流。内部切分 NAL，缓存最新帧。

        额外保证：每个 IDR 帧前强制附带 SPS/PPS（若该帧本身没带），
        使客户端任何时刻连入都能立即解码。
        """
        nals = annexb_to_nals(annexb_bytes)
        if not nals:
            return
        with self._lock:
            for nal in nals:
                nal_type = nal[0] & 0x1F
                if nal_type == H264_NAL_SPS:
                    self._sps = nal
                elif nal_type == H264_NAL_PPS:
                    self._pps = nal
            if self._sps and self._pps:
                self._sps_pps_ready = True

            # 若该帧是 IDR 但缺 SPS/PPS，则前置补上（SPS 必须在 PPS 之前）
            has_idr = any((n[0] & 0x1F) == H264_NAL_IDR for n in nals)
            if has_idr and self._sps and self._pps:
                has_sps = any((n[0] & 0x1F) == H264_NAL_SPS for n in nals)
                has_pps = any((n[0] & 0x1F) == H264_NAL_PPS for n in nals)
                prefix = []
                if not has_sps:
                    prefix.append(self._sps)
                if not has_pps:
                    prefix.append(self._pps)
                nals = prefix + nals

            self._latest_nals = nals
            self._latest_pts = time.time()

    # ---------- 接受连接 ----------

    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
            t.start()

    def _handle_client(self, conn, addr):
        """处理一个 RTSP 客户端连接。

        注意：TCP interleaved 模式下，RTP 数据走同一连接，因此此函数
        必须持续存活到客户端断开。PLAY 后的推流由独立线程发数据，
        但 conn 本身要一直持有（本函数阻塞在 recv 直到断开）。
        """
        conn.settimeout(30.0)
        buf = b""
        session = None
        try:
            while self._running:
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk

                while b"\r\n\r\n" in buf:
                    header_end = buf.index(b"\r\n\r\n") + 4
                    request = buf[:header_end].decode("utf-8", "ignore")
                    buf = buf[header_end:]

                    # 处理 body（Content-Length）
                    content_length = 0
                    for line in request.split("\r\n"):
                        if line.lower().startswith("content-length:"):
                            try:
                                content_length = int(line.split(":", 1)[1].strip())
                            except Exception:
                                pass
                    while len(buf) < content_length:
                        try:
                            buf += conn.recv(4096)
                        except Exception:
                            break

                    session = self._handle_request(conn, addr, request, session)
        except Exception:
            pass
        finally:
            # 客户端断开：清理会话
            if session is not None:
                with self._sessions_lock:
                    s = self._sessions.pop(session.session_id, None)
                    if s:
                        s.streaming = False
                        if s.udp_sock:
                            try:
                                s.udp_sock.close()
                            except Exception:
                                pass
            try:
                conn.close()
            except Exception:
                pass

    # ---------- RTSP 请求处理 ----------

    def _handle_request(self, conn, addr, request, session):
        lines = request.split("\r\n")
        if not lines:
            return session
        request_line = lines[0].split()
        if len(request_line) < 2:
            return session
        method = request_line[0].upper()
        cseq = ""
        for line in lines[1:]:
            if line.lower().startswith("cseq:"):
                cseq = line.split(":", 1)[1].strip()
                break

        if method == "OPTIONS":
            self._reply(conn, cseq, extra="Public: OPTIONS, DESCRIBE, SETUP, TEARDOWN, PLAY\r\n")
        elif method == "DESCRIBE":
            self._reply_describe(conn, cseq)
        elif method == "SETUP":
            session = self._reply_setup(conn, addr, cseq, lines, session)
        elif method == "PLAY":
            self._reply(conn, cseq, extra="Range: npt=0.000-\r\n")
            if session is not None:
                self._start_streaming(session)
        elif method == "TEARDOWN":
            self._reply(conn, cseq)
            if session is not None:
                session.streaming = False
        else:
            self._reply(conn, cseq, status="405 Method Not Allowed")
        return session

    def _reply(self, conn, cseq, status="200 OK", body="", extra="", content_type=""):
        if not cseq:
            cseq = "0"
        headers = ["RTSP/1.0 " + status, "CSeq: " + cseq]
        if body:
            headers.append("Content-Length: " + str(len(body)))
        if content_type:
            headers.append("Content-Type: " + content_type)
        if extra:
            headers.append(extra.strip())
        response = "\r\n".join(headers) + "\r\n\r\n" + body
        try:
            conn.sendall(response.encode("utf-8"))
        except Exception:
            pass

    def _reply_describe(self, conn, cseq):
        with self._lock:
            sps = self._sps
            pps = self._pps

        # 若 SPS/PPS 尚未就绪（首帧 IDR 未到达），返回提示但保持 200，
        # 让客户端进入 SETUP 阶段，等带内 SPS/PPS（每个 IDR 帧前都发送）
        sprop = ""
        if sps and pps:
            sps_b64 = base64.b64encode(sps).decode()
            pps_b64 = base64.b64encode(pps).decode()
            sprop = f"{sps_b64},{pps_b64}"

        # 用本机真实 IP（而非 0.0.0.0），部分严格客户端（Windows OpenCV）
        # 会因 0.0.0.0 而拒绝
        try:
            local_ip = conn.getsockname()[0]
        except Exception:
            local_ip = "0.0.0.0"

        sdp = (
            "v=0\r\n"
            f"o=- 0 0 IN IP4 {local_ip}\r\n"
            "s=YOLOv8 RK3588 RTSP Stream\r\n"
            f"c=IN IP4 {local_ip}\r\n"
            "t=0 0\r\n"
            "m=video 0 RTP/AVP 96\r\n"
            "a=rtpmap:96 H264/90000\r\n"
            "a=fmtp:96 packetization-mode=1"
            + (f"; sprop-parameter-sets={sprop}" if sprop else "")
            + "\r\n"
            "a=control:track1\r\n"
        )
        self._reply(conn, cseq, body=sdp, content_type="application/sdp")

    def _reply_setup(self, conn, addr, cseq, lines, session):
        transport = ""
        for line in lines:
            if line.lower().startswith("transport:"):
                transport = line.split(":", 1)[1].strip()
                break

        use_tcp = "RTP/AVP/TCP" in transport or "interleaved" in transport.lower()

        session_id = str(int(time.time() * 1000) % 1000000)

        if use_tcp:
            interleaved = 0
            if "interleaved=" in transport:
                try:
                    interleaved = int(transport.split("interleaved=")[1].split(";")[0].split("-")[0].strip())
                except Exception:
                    interleaved = 0
            s = _Session(session_id, conn, addr, transport="tcp", interleaved=interleaved)
            with self._sessions_lock:
                self._sessions[session_id] = s
            extra = (f"Transport: RTP/AVP/TCP;unicast;interleaved={interleaved}-{interleaved + 1}\r\n"
                     f"Session: {session_id};timeout=60")
        else:
            client_rtp_port = 0
            if "client_port=" in transport:
                ports = transport.split("client_port=")[1].split(";")[0].strip()
                parts = ports.split("-")
                client_rtp_port = int(parts[0])

            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp_sock.bind(("0.0.0.0", 0))
            udp_port = udp_sock.getsockname()[1]
            udp_sock.settimeout(0.5)

            s = _Session(session_id, conn, addr, transport="udp",
                         client_rtp_port=client_rtp_port)
            s.udp_sock = udp_sock
            s.udp_port = udp_port
            with self._sessions_lock:
                self._sessions[session_id] = s
            extra = (f"Transport: RTP/AVP;unicast;client_port={client_rtp_port}-{client_rtp_port + 1};"
                     f"server_port={udp_port}-{udp_port + 1}\r\n"
                     f"Session: {session_id};timeout=60")

        self._reply(conn, cseq, extra=extra)
        return s

    # ---------- 推流 ----------

    def _start_streaming(self, session):
        if session.streaming:
            return
        session.streaming = True
        t = threading.Thread(target=self._stream_loop, args=(session,), daemon=True)
        t.start()
        session.thread = t

    def _stream_loop(self, session):
        last_pts = -1.0
        while self._running and session.streaming:
            with self._lock:
                nals = self._latest_nals
                pts = self._latest_pts
            if nals and pts != last_pts:
                last_pts = pts
                self._send_frame(session, nals)
            time.sleep(0.033)

    def _send_frame(self, session, nals):
        """把一帧的所有 NAL 打包成 RTP 发送。帧最后一个包设 M=1。"""
        session.seq = session.seq & 0xFFFF
        session.timestamp = (session.timestamp + 90000 // self.fps) & 0xFFFFFFFF

        total_nals = len(nals)
        for idx, nal in enumerate(nals):
            is_last = (idx == total_nals - 1)
            marker = 1 if is_last else 0

            if len(nal) <= 1400:
                # 单 NAL 单元模式
                rtp = self._rtp_packet(nal, session.seq, session.timestamp, marker)
                session.seq = (session.seq + 1) & 0xFFFF
                self._send_rtp(session, rtp)
            else:
                # FU-A 分片
                fu_indicator = (nal[0] & 0xE0) | 28
                nal_type = nal[0] & 0x1F
                data = nal[1:]
                total = len(data)
                offset = 0
                while True:
                    chunk = data[offset:offset + 1400 - 2]
                    offset += len(chunk)
                    end = offset >= total
                    fu_header = nal_type
                    if offset - len(chunk) == 0:
                        fu_header |= 0x80  # start
                    if end:
                        fu_header |= 0x40  # end
                    # marker：只有帧最后一个分片的最后一个包设 1
                    m = 1 if (is_last and end) else 0
                    rtp = self._rtp_packet(
                        bytes([fu_indicator, fu_header]) + chunk,
                        session.seq, session.timestamp, m)
                    session.seq = (session.seq + 1) & 0xFFFF
                    self._send_rtp(session, rtp)
                    if end:
                        break

    def _rtp_packet(self, payload, seq, timestamp, marker=0):
        # RTP header: V=2, P=0, X=0, CC=0, M=marker(bit7), PT=96(bit0-6)
        # 第二个字节: bit7=M 标志, bit0-6=PT(96=0x60)
        second = 0x60 | (0x80 if marker else 0)
        header = struct.pack(
            "!BBHII",
            0x80,           # V=2
            second,
            seq,
            timestamp,
            0x12345678,     # SSRC
        )
        return header + payload

    def _send_rtp(self, session, rtp):
        try:
            if session.transport == "tcp":
                ch = session.interleaved
                header = b"$" + bytes([ch]) + struct.pack("!H", len(rtp))
                session.conn.sendall(header + rtp)
            else:
                if session.udp_sock:
                    session.udp_sock.sendto(
                        rtp, (session.client_addr[0], session.client_rtp_port))
        except Exception:
            pass


# ============================================================
# 自测
# ============================================================

if __name__ == "__main__":
    import cv2
    import numpy as np
    from mpp_h264_encoder import MppH264Encoder

    w, h = 640, 480
    enc = MppH264Encoder(w, h, bitrate_kbps=2000, fps=30, gop=30)
    srv = RtspServer(port=8554, path="stream", width=w, height=h, fps=30)
    srv.start()

    print("播放: ffplay -rtsp_transport tcp rtsp://<本机IP>:8554/stream")
    print("测试运行 60 秒，Ctrl+C 退出")

    try:
        t0 = time.time()
        i = 0
        while time.time() - t0 < 60:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.circle(frame, (int(320 + 200 * np.sin(i * 0.1)), 240), 50,
                       (0, 0, 255), -1)
            cv2.putText(frame, f"frame {i}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            h264 = enc.encode(frame)
            if h264:
                srv.feed(h264)
            i += 1
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass

    enc.close()
    srv.stop()
    print("[*] 测试结束")
