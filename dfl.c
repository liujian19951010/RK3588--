/*
 * DFL (Distribution Focal Loss) decode - C 加速扩展 (方案三)
 *
 * 布局约定（与 RKNN 输出 / main.py 内 box_process 一致）：
 *   input : (N, 64, H, W) row-major float32, NCHW 连续内存
 *   output: (N,  4, H, W) row-major float32
 *
 * 编译:
 *   gcc -O3 -fopenmp -shared -fPIC dfl.c -o dfl_core.so -lm
 * 或在仓库根目录执行:  bash build_dfl.sh
 *
 * 通过 ctypes 从 main.py 调用，加载失败会自动回退到纯 Python 实现。
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define DFL_MC 16

/* 预计算 softmax 权重 0..15 */
static float dfl_weights[DFL_MC];

static inline float dfl_one_pixel(const float *in_n, int c, long hw, int yx) {
    const float *in_c = in_n + (long)c * DFL_MC * hw;
    float max_val = in_c[yx];
    for (int k = 1; k < DFL_MC; k++) {
        float v = in_c[(long)k * hw + yx];
        if (v > max_val) max_val = v;
    }
    float sum_exp = 0.0f, weighted = 0.0f;
    for (int k = 0; k < DFL_MC; k++) {
        float e = expf(in_c[(long)k * hw + yx] - max_val);
        sum_exp += e;
        weighted += e * dfl_weights[k];
    }
    return weighted / sum_exp;
}

void dfl_forward(const float *input, float *output, int n, int h, int w) {
    const long hw = (long)h * w;
    const long total = (long)n * hw;
    for (int i = 0; i < DFL_MC; i++) dfl_weights[i] = (float)i;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long idx = 0; idx < total; idx++) {
        const int ni = (int)(idx / hw);
        const long yx = idx - (long)ni * hw;
        const float *in_n = input + (long)ni * 64 * hw;
        float *out_n = output + (long)ni * 4 * hw;
        for (int c = 0; c < 4; c++) {
            out_n[(long)c * hw + yx] = dfl_one_pixel(in_n, c, hw, (int)yx);
        }
    }
}

/*
 * 稀疏版：只对 ys/xs 指定的 N 个像素计算 DFL，其余位置保持 0。
 * ys, xs: 长度 N 的 int32 数组，yx = ys[i]*w + xs[i]。
 * output 需预先清零（调用方负责 memset/zeros）。
 */
void dfl_forward_mask(const float *input, float *output,
                      int n, int h, int w,
                      const int32_t *ys, const int32_t *xs, int npts) {
    const long hw = (long)h * w;
    for (int i = 0; i < DFL_MC; i++) dfl_weights[i] = (float)i;

    /* 只循环 n=0（YOLO 推理 batch 恒为 1），但按 n 通用处理 */
    for (int ni = 0; ni < n; ni++) {
        const float *in_n = input + (long)ni * 64 * hw;
        float *out_n = output + (long)ni * 4 * hw;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < npts; i++) {
            int yx = (int)((long)ys[i] * w + xs[i]);
            for (int c = 0; c < 4; c++) {
                out_n[(long)c * hw + yx] = dfl_one_pixel(in_n, c, hw, yx);
            }
        }
    }
}

/*
 * 融合解码（方案四）：一个尺度一次扫完，避免 numpy 临时数组
 *   box_out : (1, 64, H, W)  DFL 原始输出 (NCHW)
 *   cls_out : (1, ncls, H, W) 分类 logits (NCHW)
 *   boxes   : (H*W, 4)  xyxy，已乘 stride（未做 letterbox 反算）
 *   scores  : (H*W)    分类最大分数
 *   classes : (H*W)    argmax 类别
 */
void decode_scale(const float *box_out, const float *cls_out,
                  float *boxes, float *scores, int32_t *classes,
                  int h, int w, int stride_h, int stride_w, int ncls)
{
    const long hw = (long)h * w;
    for (int i = 0; i < DFL_MC; i++) dfl_weights[i] = (float)i;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long yx = 0; yx < hw; yx++) {
        const int row = (int)(yx / w);
        const int col = (int)(yx - (long)row * w);

        float d[4];
        for (int c = 0; c < 4; c++) {
            const float *in_c = box_out + (long)c * DFL_MC * hw;
            float max_val = in_c[yx];
            for (int k = 1; k < DFL_MC; k++) {
                float v = in_c[(long)k * hw + yx];
                if (v > max_val) max_val = v;
            }
            float sum_exp = 0.0f, weighted = 0.0f;
            for (int k = 0; k < DFL_MC; k++) {
                float e = expf(in_c[(long)k * hw + yx] - max_val);
                sum_exp += e;
                weighted += e * dfl_weights[k];
            }
            d[c] = weighted / sum_exp;
        }

        float *b = boxes + yx * 4;
        b[0] = ((float)col + 0.5f - d[0]) * (float)stride_w;
        b[1] = ((float)row + 0.5f - d[1]) * (float)stride_h;
        b[2] = ((float)col + 0.5f + d[2]) * (float)stride_w;
        b[3] = ((float)row + 0.5f + d[3]) * (float)stride_h;

        float best = -1e30f;
        int best_i = 0;
        for (int k = 0; k < ncls; k++) {
            float v = cls_out[(long)k * hw + yx];
            if (v > best) { best = v; best_i = k; }
        }
        scores[yx] = best;
        classes[yx] = best_i;
    }
}

/*
 * 带置信度早筛的融合解码（优化版）：
 *   - 先算每个 anchor 的类别最大分 best 和 objectness 的乘积
 *   - 只有 best * objectness >= conf_thresh 的 anchor 才做 DFL softmax
 *   - 其余 anchor 直接跳过 64 通道 DFL（占原 decode 的绝大部分耗时）
 *
 * 原 decode_scale 对全部 8400 个 anchor 都做 DFL，而最终只有
 * best * objectness >= OBJ_THRESH 的极少数 anchor 能进入 NMS。
 * 这里从数学上与原实现完全等价：被跳过的 anchor 的 combined_score 必小于阈值，
 * 后续 postprocess 的 mask 一定将其过滤掉，因此它们对应的 boxes 不再需要计算。
 * （boxes 中被跳过的位置保持调用方缓冲区原值，后续不会使用；为便于调试清零。）
 */
void decode_scale_filtered(const float *box_out, const float *cls_out,
                           const float *obj_out,
                           float *boxes, float *scores, int32_t *classes,
                           int h, int w, int stride_h, int stride_w,
                           int ncls, float conf_thresh)
{
    const long hw = (long)h * w;
    for (int i = 0; i < DFL_MC; i++) dfl_weights[i] = (float)i;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long yx = 0; yx < hw; yx++) {
        /* 先求类别最大分；该类别的扫描用于最终 mask，所有 anchor 都需要。 */
        const float *cls_col = cls_out + yx;
        float best = -1e30f;
        int best_i = 0;
        for (int k = 0; k < ncls; k++) {
            float v = cls_col[(long)k * hw];
            if (v > best) { best = v; best_i = k; }
        }
        scores[yx] = best;
        classes[yx] = best_i;

        float *b = boxes + yx * 4;
        if (best * obj_out[yx] < conf_thresh) {
            /* 该 anchor 不可能通过后续 OBJ_THRESH 过滤，跳过 DFL。 */
            b[0] = 0.0f; b[1] = 0.0f; b[2] = 0.0f; b[3] = 0.0f;
            continue;
        }

        const int row = (int)(yx / w);
        const int col = (int)(yx - (long)row * w);
        float d[4];
        for (int c = 0; c < 4; c++) {
            const float *in_c = box_out + (long)c * DFL_MC * hw;
            float max_val = in_c[yx];
            for (int k = 1; k < DFL_MC; k++) {
                float v = in_c[(long)k * hw + yx];
                if (v > max_val) max_val = v;
            }
            float sum_exp = 0.0f, weighted = 0.0f;
            for (int k = 0; k < DFL_MC; k++) {
                float e = expf(in_c[(long)k * hw + yx] - max_val);
                sum_exp += e;
                weighted += e * dfl_weights[k];
            }
            d[c] = weighted / sum_exp;
        }

        b[0] = ((float)col + 0.5f - d[0]) * (float)stride_w;
        b[1] = ((float)row + 0.5f - d[1]) * (float)stride_h;
        b[2] = ((float)col + 0.5f + d[2]) * (float)stride_w;
        b[3] = ((float)row + 0.5f + d[3]) * (float)stride_h;
    }
}

/*
 * 紧凑候选输出版：一次处理三个尺度的 9 个输出张量。
 *
 *   outs[0..8] : box0, cls0, obj0, box1, cls1, obj1, box2, cls2, obj2
 *                (均为 NCHW float32 连续内存)
 *   dims[0..5] : h0, w0, h1, w1, h2, w2
 *
 * 对每个 anchor 先算 class max 和 combined = class_max * objectness；
 * 只对 combined >= obj_thresh 的极少数候选 anchor 计算 DFL，并直接把
 * 候选框紧凑写入 out_boxes/out_scores/out_classes，返回候选数量。
 *
 * 这样 Python 侧不再需要为 8400 个 anchor 分配、拷贝、mask 多个大数组。
 * boxes 仍是模型输入坐标系下的 xyxy，需要在 Python 里做 class offset NMS
 * 和 letterbox 反算（与旧 postprocess 保持一致）。
 */
int postprocess_candidates(const float *const *outs, const int *dims,
                           float *out_boxes, float *out_scores,
                           int32_t *out_classes,
                           int ncls, float obj_thresh)
{
    static const float strides[3] = {8.0f, 16.0f, 32.0f};
    for (int i = 0; i < DFL_MC; i++) dfl_weights[i] = (float)i;

    int ncand = 0;
    for (int si = 0; si < 3; si++) {
        const float *box_out = outs[si * 3];
        const float *cls_out = outs[si * 3 + 1];
        const float *obj_out = outs[si * 3 + 2];
        const int h = dims[si * 2];
        const int w = dims[si * 2 + 1];
        const long hw = (long)h * w;
        const float stride = strides[si];

        for (long yx = 0; yx < hw; yx++) {
            const float *cls_col = cls_out + yx;
            float best = -1e30f;
            int best_i = 0;
            for (int k = 0; k < ncls; k++) {
                float v = cls_col[(long)k * hw];
                if (v > best) { best = v; best_i = k; }
            }
            const float sc = best * obj_out[yx];
            if (!(sc >= obj_thresh)) continue;

            const int row = (int)(yx / w);
            const int col = (int)(yx - (long)row * w);
            float d[4];
            for (int c = 0; c < 4; c++) {
                const float *in_c = box_out + (long)c * DFL_MC * hw;
                float max_val = in_c[yx];
                for (int k = 1; k < DFL_MC; k++) {
                    float v = in_c[(long)k * hw + yx];
                    if (v > max_val) max_val = v;
                }
                float sum_exp = 0.0f, weighted = 0.0f;
                for (int k = 0; k < DFL_MC; k++) {
                    float e = expf(in_c[(long)k * hw + yx] - max_val);
                    sum_exp += e;
                    weighted += e * dfl_weights[k];
                }
                d[c] = weighted / sum_exp;
            }
            float *b = out_boxes + (long)ncand * 4;
            const float cx = (float)col + 0.5f;
            const float cy = (float)row + 0.5f;
            b[0] = (cx - d[0]) * stride;
            b[1] = (cy - d[1]) * stride;
            b[2] = (cx + d[2]) * stride;
            b[3] = (cy + d[3]) * stride;
            out_scores[ncand] = sc;
            out_classes[ncand] = best_i;
            ncand++;
        }
    }
    return ncand;
}
