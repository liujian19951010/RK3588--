import os
for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[e] = "1"
import time
import numpy as np
from rknn.api import RKNN

MODEL = "yolov8n_int8_official.rknn"

def bench(core_mask, name, n=50):
    rknn = RKNN()
    assert rknn.load_rknn(MODEL) == 0
    assert rknn.init_runtime(target="rk3588", core_mask=core_mask) == 0
    blob = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)
    for _ in range(5):
        outs = rknn.inference(inputs=[blob], data_format="nhwc")
    t0 = time.perf_counter()
    for _ in range(n):
        outs = rknn.inference(inputs=[blob], data_format="nhwc")
    t1 = time.perf_counter()
    ms = (t1 - t0) / n * 1000.0
    print("%-10s 纯NPU: %6.2f ms  => 上限 %5.1f fps" % (name, ms, 1000.0 / ms))
    if name == "3核":
        print("           输出张量数: %d" % len(outs))
        for i, o in enumerate(outs):
            print("             out[%d] %s %s" % (i, o.shape, o.dtype))
    rknn.release()

bench(RKNN.NPU_CORE_0, "1核")
bench(RKNN.NPU_CORE_0_1, "2核")
bench(RKNN.NPU_CORE_0_1_2, "3核")
