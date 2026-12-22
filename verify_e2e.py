import os
for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[e] = "1"
import glob
import cv2
import numpy as np
import main as M
from rknn.api import RKNN

M._load_dfl_c()
assert M._decode_scale_func is not None, "fused decode not loaded"

rknn = RKNN()
assert rknn.load_rknn("yolov8n_int8_official.rknn") == 0
assert rknn.init_runtime(target="rk3588", core_mask=RKNN.NPU_CORE_0_1_2) == 0

imgs = sorted(glob.glob("coco128/images/train2017/*.jpg"))[:8]
same = 0
for p in imgs:
    img = cv2.imread(p)
    blob, scale, dx, dy, ow, oh = M.preprocess(img)
    outs = rknn.inference(inputs=[blob], data_format="nhwc")

    fused = M._decode_scale_func
    M._decode_scale_func = None
    det_np = M.postprocess(outs, scale, dx, dy, ow, oh)
    M._decode_scale_func = fused
    det_c = M.postprocess(outs, scale, dx, dy, ow, oh)

    eq = det_np == det_c
    same += 1 if eq else 0
    print("%-45s numpy=%d fused=%d  %s" % (os.path.basename(p), len(det_np), len(det_c), "一致" if eq else "不一致"))
    if not eq:
        print("  numpy:", det_np)
        print("  fused:", det_c)

rknn.release()
print("RESULT: %d/%d 一致" % (same, len(imgs)))
