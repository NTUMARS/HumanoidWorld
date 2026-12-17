"""Minimal reader/writer for 3DGS PLY files (SH degree 0, binary little endian)."""
import numpy as np

SH_C0 = 0.28209479177387814


def read(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").rstrip("\n")
            header.append(line)
            if line == "end_header":
                break
        names = [l.split()[2] for l in header if l.startswith("property float")]
        count = int(next(l for l in header if l.startswith("element vertex")).split()[2])
        data = np.frombuffer(f.read(), dtype=np.dtype([(n, "<f4") for n in names]), count=count)
    return header, data


def write(path, header, data):
    keep = [l for l in header if not l.startswith(("element vertex", "comment min", "comment max", "end_header"))]
    xyz = np.stack([data["x"], data["y"], data["z"]], 1)
    lo, hi = xyz.min(0), xyz.max(0)
    out = []
    for l in keep:
        out.append(l)
        if l.startswith("format"):
            out.append(f"element vertex {len(data)}")
            out += [f"comment min{a} {v:.7f}" for a, v in zip("xyz", lo)]
            out += [f"comment max{a} {v:.7f}" for a, v in zip("xyz", hi)]
    out.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(data).tobytes())


def xyz(d):
    return np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)


def rgb(d):
    c = np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1) * SH_C0 + 0.5
    return np.clip(c, 0, 1)


def alpha(d):
    return 1 / (1 + np.exp(-d["opacity"].astype(np.float64)))


def scale(d):
    return np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1).astype(np.float64))
