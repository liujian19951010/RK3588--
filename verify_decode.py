import os
for e in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[e] = "1"
import ctypes, numpy as np

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dfl_core.so"))
lib.decode_scale.restype = None
lib.decode_scale.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
vp = ctypes.c_void_p
ip = ctypes.POINTER(ctypes.c_int32)

DFL_MC = 16
W = np.arange(DFL_MC, dtype=np.float32).reshape(1, 1, DFL_MC, 1, 1)

def ref_decode(box_out, cls_out, sh, sw):
    n, c, h, w = box_out.shape
    x = box_out.reshape(n, 4, DFL_MC, h, w)
    d = np.empty((n, 4, h, w), dtype=np.float32)
    for ci in range(4):
        s = x[0, ci]
        m = np.max(s, axis=0, keepdims=True)
        e = np.exp(s - m)
        d[0, ci] = np.sum(e * W[0, 0], axis=0) / np.sum(e, axis=0)
    col, row = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    col = col.reshape(1, 1, h, w); row = row.reshape(1, 1, h, w)
    x1 = (col + 0.5 - d[:, 0:1]) * sw
    y1 = (row + 0.5 - d[:, 1:2]) * sh
    x2 = (col + 0.5 + d[:, 2:3]) * sw
    y2 = (row + 0.5 + d[:, 3:4]) * sh
    boxes = np.concatenate((x1, y1, x2, y2), axis=1).reshape(4, -1).T
    c2 = cls_out.transpose(0, 2, 3, 1).reshape(-1, cls_out.shape[1])
    return boxes, c2.max(axis=1), c2.argmax(axis=1)

np.random.seed(0)
ok = True
for (h, w, sh, sw) in ((80, 80, 8, 8), (40, 40, 16, 16), (20, 20, 32, 32)):
    box_out = np.random.rand(1, 64, h, w).astype(np.float32)
    cls_out = np.random.rand(1, 80, h, w).astype(np.float32)
    hw = h * w
    bx = np.empty((hw, 4), dtype=np.float32)
    sc = np.empty((hw,), dtype=np.float32)
    cl = np.empty((hw,), dtype=np.int32)
    lib.decode_scale(box_out.ctypes.data_as(vp), cls_out.ctypes.data_as(vp),
                     bx.ctypes.data_as(vp), sc.ctypes.data_as(vp), cl.ctypes.data_as(ip),
                     h, w, sh, sw, 80)
    rb, rs, rc = ref_decode(box_out, cls_out, sh, sw)
    db = float(np.abs(bx - rb).max())
    ds = float(np.abs(sc - rs).max())
    dc = int((cl != rc).sum())
    print("%dx%d  box_maxdiff=%.6f  score_maxdiff=%.6f  class_mismatch=%d" % (h, w, db, ds, dc))
    if db > 1e-3 or ds > 1e-4 or dc != 0:
        ok = False
print("RESULT:", "PASS" if ok else "FAIL")
