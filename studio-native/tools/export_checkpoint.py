#!/usr/bin/env python3
"""Export a native/*.npz full checkpoint to ADNL Studio binary (.adnlbin.gz).

Format shared with src/brain.hpp (ADNLBIN1). Provenance is written into the
file and shown in the app: Alpha is the native-from-scratch individual
(seed 7 lineage, checkpoint_g3v2), NOT an imported/base model.
Usage: export_checkpoint.py <in.npz> <out.adnlbin.gz> [name] [provenance]
"""
import gzip, struct, sys
import numpy as np

def main():
    src, dst = sys.argv[1], sys.argv[2]
    name = sys.argv[3] if len(sys.argv) > 3 else "Alpha"
    prov = sys.argv[4] if len(sys.argv) > 4 else "原生从头发育 · seed7 谱系 · checkpoint_g3v2"
    z = np.load(src)
    n_hid = int(z["n_hid"])
    out = gzip.open(dst, "wb", compresslevel=6)
    w = lambda b: out.write(b)
    w(b"ADNLBIN1")
    for s in (name, prov):
        b = s.encode("utf-8"); w(struct.pack("<i", len(b))); w(b)
    w(struct.pack("<iqq", int(z["seed"]), int(z["tick"]), int(z["spikes_total"])))
    w(struct.pack("<iiii", 20000, n_hid, 10000, 10000))
    for m in ("W_sh", "W_hh", "W_mh", "W_hmod", "W_modh"):
        shape = z[m + "_shape"]; rows, cols = int(shape[0]), int(shape[1])
        data = z[m + "_data"].astype("<f4"); idx = z[m + "_indices"].astype("<i4")
        indptr = z[m + "_indptr"].astype("<i4")
        w(struct.pack("<iiq", rows, cols, len(data)))
        w(indptr.tobytes())
        idx16 = 1 if cols < 65536 else 0
        w(struct.pack("<i", idx16))
        w(idx.astype("<u2").tobytes() if idx16 else idx.tobytes())
        w(data.tobytes())
        print(m, rows, cols, len(data))
    for k in ("v_h", "v_m", "v_mod", "thr_h", "thr_m", "trace_sens", "elig_hid", "rate_hid"):
        v = z[k].astype("<f4")
        w(struct.pack("<q", len(v))); w(v.tobytes())
    w(z["motor_rate"].astype("<f4").tobytes())
    out.close()
    print("wrote", dst)

if __name__ == "__main__":
    main()
