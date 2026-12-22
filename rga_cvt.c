/*
 * rga_cvt.c - RGA 硬件 YUV -> BGR 颜色空间转换
 * ===============================================
 * 用 RK3588 的 RGA 硬件加速器把 MPP JPEG 解码输出的 YUV (NV12/NV16)
 * 转换成 BGR888，替代 OpenCV 的 cv2.cvtColor（CPU 软转）。
 *
 * 接口（供 Python ctypes 调用）：
 *   int rga_init();
 *   int rga_cvt_yuv2bgr(void *src, int w, int h, int wstride, int hstride,
 *                       int src_fmt, void *dst);
 *   void rga_deinit();
 *
 * src_fmt:
 *   0 -> NV12 (RK_FORMAT_YCbCr_420_SP = 0xa << 8)
 *   1 -> NV16 (RK_FORMAT_YCbCr_422_SP = 0x8 << 8)
 *
 * 编译:
 *   gcc -O2 -shared -fPIC rga_cvt.c -o rga_cvt.so -lrga
 * 或:  bash build_rga.sh
 *
 * 说明：
 *   - RGA 要求 wstride/hstride 按 16 对齐（某些格式要求 2/4/8/16）。
 *   - dst 是 w*h*3 字节的 BGR888 buffer（调用方负责分配）。
 */

#include <stdint.h>
#include <string.h>
#include <stdio.h>

#include <rga/im2d.h>

#define RK_FMT_NV12 (0xa << 8)  /* RK_FORMAT_YCbCr_420_SP */
#define RK_FMT_NV16 (0x8 << 8)  /* RK_FORMAT_YCbCr_422_SP */
#define RK_FMT_BGR888 (0x7 << 8) /* RK_FORMAT_BGR_888 */

static int s_inited = 0;

int rga_init(void)
{
    if (s_inited)
        return 0;
    /* im2d 的查询/初始化：querystring 会触发 RGA 设备打开与版本协商 */
    const char *ver = querystring(RGA_VENDOR);
    if (!ver) {
        /* querystring 失败不一定是致命错误，RGA 仍可能工作 */
    }
    s_inited = 1;
    return 0;
}

void rga_deinit(void)
{
    s_inited = 0;
}

int rga_cvt_yuv2bgr(void *src, int w, int h, int wstride, int hstride,
                    int src_fmt, void *dst)
{
    if (!src || !dst || w <= 0 || h <= 0)
        return -1;

    rga_buffer_t src_buf, dst_buf;

    if (src_fmt == 0) {
        /* NV12 -> BGR888 */
        src_buf = wrapbuffer_virtualaddr_t(src, w, h, wstride, hstride, RK_FMT_NV12);
    } else {
        /* NV16 -> BGR888 */
        src_buf = wrapbuffer_virtualaddr_t(src, w, h, wstride, hstride, RK_FMT_NV16);
    }

    dst_buf = wrapbuffer_virtualaddr_t(dst, w, h, w, h, RK_FMT_BGR888);

    /* imcvtcolor 宏返回 imcvtcolor_t 的结果，成功时为 IM_STATUS_SUCCESS(=1) */
    IM_STATUS status = imcvtcolor(src_buf, dst_buf, src_buf.format, dst_buf.format);
    if (status != IM_STATUS_SUCCESS)
        return (int)status;

    return 0;
}
