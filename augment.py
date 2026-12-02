import numpy as np

# Vector 132 số: [0:63] tay A | [63:126] tay B | [126:130] quan hệ hai tay (dx, dy, thumb, index) | [130:132] cờ có tay A, có tay B
A0, B0, EX0, FL0 = 0, 63, 126, 130


def mirror_feat(f):
    """Lật gương một vector 132 số (như đưa tay trái thành tay phải). Dùng được cho một tay và hai tay."""
    f = np.array(f, dtype=np.float32, copy=True)
    a = f[A0:A0 + 63].reshape(21, 3).copy()
    b = f[B0:B0 + 63].reshape(21, 3).copy()
    a[:, 0] *= -1
    b[:, 0] *= -1
    if f[FL0 + 1] > 0.5:                      # hai tay: tay trái và tay phải đổi chỗ, dy đổi dấu
        a, b = b, a
        f[EX0 + 1] *= -1
    f[A0:A0 + 63] = a.ravel()
    f[B0:B0 + 63] = b.ravel()
    return f


def _rot(roll, yaw, pitch):
    """Ma trận xoay 3D (N,3,3) từ các góc (radian)."""
    cz, sz = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    n = len(roll)
    Rz = np.zeros((n, 3, 3)); Ry = np.zeros((n, 3, 3)); Rx = np.zeros((n, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cz, -sz, sz, cz, 1
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 2, 0], Ry[:, 2, 2], Ry[:, 1, 1] = cy, sy, -sy, cy, 1
    Rx[:, 1, 1], Rx[:, 1, 2], Rx[:, 2, 1], Rx[:, 2, 2], Rx[:, 0, 0] = cx, -sx, sx, cx, 1
    return Rz @ Ry @ Rx


def augment(X, rng=None, p_keep=0.3, p_mirror=0.5, roll=15, yaw=15, pitch=15,
            scale=0.08, z_scale=0.3, noise=0.01):
    """Tăng đa dạng cho một batch vector 132 số (numpy, shape (N, 132)). Trả về mảng mới, không sửa X.
    Mỗi mẫu có xác suất p_keep được giữ nguyên, còn lại bị biến đổi:
    - lật gương (tay trái <-> tay phải), xác suất p_mirror
    - xoay 3D: roll (xoay trong mặt phẳng ảnh), yaw/pitch (nghiêng tay), góc tối đa tính theo độ
    - co giãn x, y riêng (±scale) và co giãn z (±z_scale)
    - nhiễu Gaussian từng điểm (xy: noise, z: 2*noise); cổ tay luôn là gốc toạ độ
    Sau đó chuẩn hoá lại (chia cho max |xy|) đúng như normalize() trong common.py."""
    rng = rng or np.random.default_rng()
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    out = X.copy()

    # 1. lật gương
    mir = rng.random(n) < p_mirror
    for i in np.where(mir)[0]:
        out[i] = mirror_feat(out[i])

    has = [np.ones(n, bool), out[:, FL0 + 1] > 0.5]          # tay B có hay không
    rad = np.deg2rad
    R = _rot(rng.uniform(-rad(roll), rad(roll), n),
             rng.uniform(-rad(yaw), rad(yaw), n),
             rng.uniform(-rad(pitch), rad(pitch), n))
    sx = rng.uniform(1 - scale, 1 + scale, n)[:, None]
    sy = rng.uniform(1 - scale, 1 + scale, n)[:, None]
    sz = rng.uniform(1 - z_scale, 1 + z_scale, n)[:, None]

    for h, base in enumerate((A0, B0)):
        pts = out[:, base:base + 63].reshape(n, 21, 3).astype(np.float64)
        pts = np.einsum("nij,nkj->nki", R, pts)              # xoay quanh cổ tay (gốc toạ độ)
        pts[:, :, 0] *= sx
        pts[:, :, 1] *= sy
        pts[:, :, 2] *= sz
        e = rng.normal(0, noise, pts.shape)
        e[:, :, 2] *= 2
        e[:, 0, :] = 0                                         # cổ tay giữ ở gốc
        pts += e
        m = np.abs(pts[:, :, :2]).max(axis=(1, 2))
        ok = has[h] & (m > 1e-6)
        pts[ok] /= m[ok][:, None, None]
        pts[~has[h]] = 0
        out[:, base:base + 63] = pts.reshape(n, 63)

    # quan hệ hai tay: xoay theo roll, co giãn x/y (khoảng cách hai đầu ngón giữ nguyên)
    two = has[1]
    dx, dy = out[:, EX0].astype(np.float64), out[:, EX0 + 1].astype(np.float64)
    nx = R[:, 0, 0] * dx + R[:, 0, 1] * dy
    ny = R[:, 1, 0] * dx + R[:, 1, 1] * dy
    out[two, EX0] = (nx * sx[:, 0])[two]
    out[two, EX0 + 1] = (ny * sy[:, 0])[two]

    keep = rng.random(n) < p_keep
    out[keep] = X[keep]
    return out.astype(np.float32)