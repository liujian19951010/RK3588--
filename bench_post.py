import os
for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[e] = "1"
import ctypes, time
import numpy as np

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dfl_core.so"))
lib.dfl_forward.restype = None
lib.dfl_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]

gomp = ctypes.CDLL("libgomp.so.1")
gomp.omp_set_num_threads.argtypes = [ctypes.c_int]

def timeit(fn, n=20):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) / n * 1000.0

print("=== C DFL 全图 (各尺度) ===")
for th in (1, 2, 4):
    gomp.omp_set_num_threads(th)
    tot = 0.0
    for hw in (80, 40, 20):
        pos = np.random.rand(1, 64, hw, hw).astype(np.float32)
        out = np.empty((1, 4, hw, hw), dtype=np.float32)
        def f():
            lib.dfl_forward(pos.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), 1, hw, hw)
        ms = timeit(f)
        tot += ms
        print("  threads=%d  %dx%d: %.2f ms" % (th, hw, hw, ms))
    print("  threads=%d  合计: %.2f ms" % (th, tot))
gomp.omp_set_num_threads(1)

print()
print("=== numpy 分类 max/argmax 各写法 (80x80x80) ===")
cls = np.random.rand(1, 80, 80, 80).astype(np.float32)

def v_transpose():
    c = cls.transpose(0, 2, 3, 1).reshape(-1, 80)
    return c.max(axis=1), c.argmax(axis=1)
def v_nchw_axis1():
    return cls.max(axis=1), cls.argmax(axis=1)
def v_reshape_axis0():
    c = cls.reshape(80, -1)
    return c.max(axis=0), c.argmax(axis=0)

for name, fn in (("transpose->NHWC max(axis=1)", v_transpose),
                 ("NCHW max(axis=1)", v_nchw_axis1),
                 ("reshape(80,-1) max(axis=0)", v_reshape_axis0)):
    print("  %-32s %.2f ms" % (name, timeit(fn)))

print()
print("=== box decode numpy 部分 (grid + stride + concat) ===")
grid = np.zeros((1, 2, 80, 80), dtype=np.float32)
pos = np.random.rand(1, 4, 80, 80).astype(np.float32)
stride = np.array([8, 8], dtype=np.float32).reshape(1, 2, 1, 1)
def v_box():
    b1 = grid + 0.5 - pos[:, 0:2]
    b2 = grid + 0.5 + pos[:, 2:4]
    return np.concatenate((b1 * stride, b2 * stride), axis=1)
print("  box concat: %.2f ms" % timeit(v_box))

print()
print("=== 纯 numpy DFL (对照) 80x80 ===")
pos = np.random.rand(1, 64, 80, 80).astype(np.float32)
w = np.arange(16, dtype=np.float32).reshape(1, 1, 16, 1, 1)
def v_np_dfl():
    x = pos.reshape(1, 4, 16, 80, 80)
    r = np.empty((1, 4, 80, 80), dtype=np.float32)
    for ci in range(4):
        s = x[0, ci]
        m = np.max(s, axis=0, keepdims=True)
        e = np.exp(s - m)
        r[0, ci] = np.sum(e * w[0, 0], axis=0) / np.sum(e, axis=0)
    return r
print("  numpy DFL 80x80: %.2f ms" % timeit(v_np_dfl, 5))
