import os, sys, time
for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[e] = "1"
import numpy as np
from rknn.api import RKNN

cores = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MODEL = "yolov8n_int8_official.rknn"
mask = {1: RKNN.NPU_CORE_0, 2: RKNN.NPU_CORE_0_1, 3: RKNN.NPU_CORE_0_1_2}[cores]

def freq():
    try:
        return int(open("/sys/class/devfreq/fdab0000.npu/cur_freq").read().strip()) / 1e6
    except Exception:
        return -1

rknn = RKNN()
assert rknn.load_rknn(MODEL) == 0
assert rknn.init_runtime(target="rk3588", core_mask=mask) == 0
blob = np.random.randint(0, 255, (1, 640, 640, 3), dtype=np.uint8)

for _ in range(20):
    rknn.inference(inputs=[blob], data_format="nhwc")

N = 100
t0 = time.perf_counter()
for _ in range(N):
    rknn.inference(inputs=[blob], data_format="nhwc")
t1 = time.perf_counter()
back = (t1 - t0) / N * 1000.0

t0 = time.perf_counter()
for _ in range(N):
    rknn.inference(inputs=[blob], data_format="nhwc")
    time.sleep(0.005)
t1 = time.perf_counter()
spaced = (t1 - t0) / N * 1000.0 - 5.0

print("%d核  连续推理: %6.2f ms (%.1f fps)   间隔5ms推理: %6.2f ms (%.1f fps)   NPU频率 %d MHz"
      % (cores, back, 1000.0 / back, spaced, 1000.0 / max(spaced, 0.01), freq()))
rknn.release()
