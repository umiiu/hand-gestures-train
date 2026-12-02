"""Augmentation trên ẢNH: tách tay khỏi nền, đổi nền (ảnh trong backgrounds/), đổi màu tay, dời-xoay-phóng to/thu nhỏ tay
trong khung, thêm nhiễu kiểu webcam. Ảnh biến thể được lưu vào aug_data/<class>/<tên ảnh gốc>_aug<k>.jpg
và landmark của chúng vào landmarks_aug.npz (train_onnx.py tự nạp).
Mỗi class ra ĐÚNG bằng số ảnh của class đó trong dataset/ (ví dụ 1500). Nền được chọn NGẪU NHIÊN từ backgrounds/ cho từng ảnh,
không cần dùng hết.
Thứ tự: extract_frames -> balance_dataset -> extract_landmarks -> augment_images -> train_onnx.
(Cần landmarks.npz để biết danh sách class và hand_modes.txt để biết class nào một tay/hai tay.)"""
import argparse
import random
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

DATASET = Path("dataset")
BG_DIR = Path("backgrounds")            # (tuỳ chọn) ảnh nền thật: phòng, bàn làm việc... không có tay
CACHE = Path("aug_cache")
AUG_DIR = Path("aug_data")
OUT = Path("landmarks_aug.npz")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_W = 640

FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)]
PALM = [0, 1, 5, 9, 13, 17]


# ---------------------------------------------------------------- mặt nạ bàn tay
def hand_masks(shape, hands_px):
    """Mặt nạ mềm (0..1) của (các) bàn tay, vẽ từ khung xương landmark: lòng bàn tay + từng ngón dày theo cỡ tay.
    Không phải mặt nạ chính xác từng pixel, mép sẽ hơi thô."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    soft = 3
    for pts in hands_px:
        p = np.round(pts).astype(np.int32)
        size = max(float(np.hypot(*(pts[0] - pts[9]))), 8.0)
        t = max(3, int(0.26 * size))
        cv2.fillConvexPoly(m, p[PALM], 255)
        cv2.polylines(m, [p[PALM]], True, 255, max(1, t // 2), cv2.LINE_AA)
        for chain in FINGERS:
            for a, b in zip(chain[:-1], chain[1:]):
                cv2.line(m, tuple(p[a]), tuple(p[b]), 255, t, cv2.LINE_AA)
                cv2.circle(m, tuple(p[b]), t // 2, 255, -1, cv2.LINE_AA)
        soft = max(soft, int(0.10 * size) | 1)
    return cv2.GaussianBlur(m, (soft, soft), 0).astype(np.float32)[..., None] / 255.0



# ---------------------------------------------------------------- tách tay thật (GrabCut)
GC_W = 320                                   # GrabCut chạy trên ảnh thu nhỏ rộng 320 px cho nhanh


def _kernel(px):
    k = max(3, int(px) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def grabcut_mask(img, skel, hands_px):
    """Tách bàn tay theo màu thật bằng GrabCut, dùng khung xương làm điểm xuất phát:
    - lõi (chắc chắn là tay): khung xương co lại
    - vùng khung xương cũ: có thể là tay
    - vành quanh khung xương (rộng khoảng nửa cỡ tay): có thể là nền, GrabCut quyết định theo màu
    - ngoài vành: chắc chắn là nền (tay không bao giờ lan ra xa khung xương)
    Trả về mặt nạ uint8 0..255 ở kích thước thu nhỏ (rộng <= 320), hoặc None nếu thất bại
    (khi đó dùng mặt nạ khung xương)."""
    h, w = img.shape[:2]
    k = min(1.0, GC_W / w)
    sw, sh = max(16, int(w * k)), max(16, int(h * k))
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    base = cv2.resize((skel[..., 0] > 0.5).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    size = max(float(np.mean([np.hypot(*(p[0] - p[9])) for p in hands_px])) * k, 6.0)
    core = cv2.erode(base, _kernel(0.10 * size))
    zone = cv2.dilate(base, _kernel(0.60 * size))
    if core.sum() < 20 or base.sum() == 0:
        return None
    gc = np.full((sh, sw), cv2.GC_BGD, np.uint8)
    gc[zone > 0] = cv2.GC_PR_BGD
    gc[base > 0] = cv2.GC_PR_FGD
    gc[core > 0] = cv2.GC_FGD
    try:
        cv2.grabCut(small, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab = cv2.connectedComponents(fg)                     # chỉ giữ phần dính với lõi
    fg = np.isin(lab, np.unique(lab[core > 0])) & (lab > 0)
    fg = fg.astype(np.uint8) | core
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, cnts, -1, 1, -1)                # lấp lỗ bên trong (nhẫn, móng tay...)
    fg = cv2.erode(filled, np.ones((3, 3), np.uint8))        # co 1 px để không dính viền nền cũ
    if fg.sum() < 0.5 * base.sum() or fg.sum() > 3.0 * base.sum():
        return None                                          # kết quả bất thường: dùng khung xương
    soft = max(3, int(0.08 * size) | 1)
    return (cv2.GaussianBlur(fg.astype(np.float32), (soft, soft), 0) * 255).astype(np.uint8)


def full_mask(small, shape):
    h, w = shape
    m = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (5, 5), 0).astype(np.float32)[..., None] / 255.0


# ---------------------------------------------------------------- đổi màu tay
def recolor(img, mask, rng):
    """Đổi sắc độ trong vùng tay: sáng/tối hơn, ngả vàng-đỏ khác nhau (như nhiều màu da); 10% là màu lạ (như găng tay)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= rng.uniform(0.6, 1.25)
    lab[..., 1] = 128 + (lab[..., 1] - 128) * rng.uniform(0.8, 1.2) + rng.uniform(-6, 6)
    lab[..., 2] = 128 + (lab[..., 2] - 128) * rng.uniform(0.8, 1.2) + rng.uniform(-8, 8)
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if rng.random() < 0.10:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
        hsv[..., 0] = (hsv[..., 0] + int(rng.integers(0, 180))) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1.0, 2.0), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return (img * (1 - mask) + out * mask).astype(np.uint8)


# ---------------------------------------------------------------- nền
def synthetic_bg(h, w, rng, clutter=True):
    kind = int(rng.integers(0, 5 if clutter else 4))
    if kind == 0:                                              # màu đặc
        return np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
    if kind == 1:                                              # chuyển màu
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, w if rng.random() < 0.5 else h, dtype=np.float32)
        g = (a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None])
        g = np.repeat(g[None], h, 0) if len(t) == w else np.repeat(g[:, None], w, 1)
        return g.astype(np.uint8)
    if kind == 2:                                              # nhiễu màu mờ (giống tường/vải)
        small = rng.integers(0, 256, (int(rng.integers(3, 12)), int(rng.integers(3, 12)), 3)).astype(np.uint8)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == 3:                                              # sọc / ô
        bg = np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
        c = rng.integers(0, 256, 3).tolist()
        step = int(rng.integers(12, 60))
        for x in range(0, w, step * 2):
            cv2.rectangle(bg, (x, 0), (x + step, h), c, -1)
        if rng.random() < 0.5:
            for y in range(0, h, step * 2):
                cv2.rectangle(bg, (0, y), (w, y + step), c, -1)
        return bg
    bg = synthetic_bg(h, w, rng, clutter=False)                    # nền + vài hình lộn xộn
    for _ in range(int(rng.integers(3, 10))):
        c = rng.integers(0, 256, 3).tolist()
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.rectangle(bg, (x, y), (x + int(rng.integers(20, w // 3)), y + int(rng.integers(20, h // 3))), c, -1)
        else:
            cv2.ellipse(bg, (x, y), (int(rng.integers(10, w // 6)), int(rng.integers(10, h // 6))),
                        int(rng.integers(0, 180)), 0, 360, c, -1)
    return cv2.GaussianBlur(bg, (5, 5), 0)


def background(h, w, rng, bg_files):
    if bg_files and rng.random() < 0.95:
        img = cv2.imread(str(bg_files[int(rng.integers(len(bg_files)))]))
        if img is not None:
            ih, iw = img.shape[:2]
            ch = int(ih * rng.uniform(0.5, 1.0))
            cw = min(iw, int(ch * w / h))
            y0, x0 = int(rng.integers(0, ih - ch + 1)), int(rng.integers(0, iw - cw + 1))
            img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h))
            return cv2.flip(img, 1) if rng.random() < 0.5 else img
    return synthetic_bg(h, w, rng)


# ---------------------------------------------------------------- dời / xoay / phóng to tay trong khung
def random_affine(shape, pts_all, rng, scale=(0.7, 1.3), rot=20, margin=0.02):
    """Ma trận 2x3: phóng/thu + xoay quanh tâm ảnh + dời ngẫu nhiên, sao cho TOÀN BỘ landmark vẫn nằm trong khung."""
    h, w = shape
    center = np.array([w / 2, h / 2])
    for _ in range(12):
        s, a = rng.uniform(*scale), np.deg2rad(rng.uniform(-rot, rot))
        A = np.array([[np.cos(a) * s, -np.sin(a) * s], [np.sin(a) * s, np.cos(a) * s]])
        P = (pts_all - center) @ A.T + center
        lo, hi = P.min(0), P.max(0)
        tx0, tx1 = margin * w - lo[0], (1 - margin) * w - hi[0]
        ty0, ty1 = margin * h - lo[1], (1 - margin) * h - hi[1]
        if tx0 <= tx1 and ty0 <= ty1:
            t = np.array([rng.uniform(tx0, tx1), rng.uniform(ty0, ty1)])
            return np.hstack([A, (center - A @ center + t)[:, None]]).astype(np.float32)
    return np.float32([[1, 0, 0], [0, 1, 0]])


# ---------------------------------------------------------------- nhiễu kiểu webcam
def photo_jitter(img, rng):
    out = img.astype(np.float32)
    out = out * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)                 # tương phản, độ sáng
    out *= rng.uniform(0.92, 1.08, 3)[None, None, :]                         # lệch cân bằng trắng
    out = np.clip(out, 0, 255)
    out = 255 * (out / 255) ** rng.uniform(0.75, 1.3)                        # gamma
    out = out.astype(np.uint8)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.15:                                                  # mờ do chuyển động
        k = int(rng.integers(5, 12))
        kern = np.zeros((k, k), np.float32)
        kern[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
        kern = cv2.warpAffine(kern, M, (k, k))
        out = cv2.filter2D(out, -1, kern / max(1e-6, float(kern.sum())))
    sigma = rng.uniform(0, 8)
    if sigma > 0.5:
        out = np.clip(out.astype(np.float32) + rng.normal(0, sigma, out.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def make_variant(img, hands_px, rng, bg_files, p_color=0.7, p_bg=0.6, p_move=0.9, mask=None):
    """img: ảnh BGR; hands_px: list mảng (21,2) toạ độ pixel; mask: mặt nạ bàn tay (mặc định vẽ từ khung xương). Trả về (ảnh biến thể, ma trận 2x3 đã dùng để dời/xoay/phóng tay)."""
    h, w = img.shape[:2]
    if mask is None:
        mask = hand_masks((h, w), hands_px)
    if rng.random() < p_color:
        img = recolor(img, mask, rng)
    if rng.random() < p_move:
        M = random_affine((h, w), np.concatenate(hands_px), rng)
    else:
        M = np.float32([[1, 0, 0], [0, 1, 0]])
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < p_bg:
        wmask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        bg = background(h, w, rng, bg_files)
        warped = (warped * wmask + bg * (1 - wmask)).astype(np.uint8)
    return photo_jitter(warped, rng), M


# ---------------------------------------------------------------- chạy
def read_img(p):
    img = cv2.imread(str(p))
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > MAX_W:
        img = cv2.resize(img, (MAX_W, int(h * MAX_W / w)))
    return img


def detect(hands, img):
    h, w = img.shape[:2]
    res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    found = res.multi_hand_landmarks or []
    return [f.landmark for f in found], [np.array([[p.x * w, p.y * h] for p in f.landmark]) for f in found]


def landmarks_shift(px_src, M, px_new):
    """Độ lệch trung bình giữa landmark MediaPipe đọc lại trên ảnh biến thể (px_new) và landmark gốc đã biến đổi theo M,
    chia cho cỡ tay (cổ tay -> gốc ngón giữa). Nhỏ = hình bàn tay trong ảnh biến thể vẫn như ảnh gốc;
    lớn = mặt nạ cắt méo bàn tay nên MediaPipe đọc ra tư thế khác."""
    src = [cv2.transform(p[None].astype(np.float32), M)[0] for p in px_src]
    src = sorted(src, key=lambda p: p[0, 0])                 # ghép tay theo vị trí cổ tay (trái -> phải)
    new = sorted(px_new, key=lambda p: p[0, 0])
    worst = 0.0
    for a, b in zip(src, new):
        size = max(float(np.hypot(*(a[0] - a[9]))), 8.0)
        worst = max(worst, float(np.linalg.norm(a - b, axis=1).mean()) / size)
    return worst


def preview(args, classes, modes, hands, bg_files):
    """Lưu vài ảnh xem thử mỗi class vào aug_preview/: gốc | mặt nạ khung xương | mặt nạ GrabCut | ảnh biến thể.
    Dùng để nhìn chất lượng tách tay trước khi chạy cả bộ. Không tạo ảnh aug_data/, không đụng cache."""
    out = Path("aug_preview")
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    made = 0
    for ci, cls in enumerate(classes):
        if args.classes and cls not in args.classes:
            continue
        srcs = sorted(p for p in (DATASET / cls).glob("*") if p.suffix.lower() in EXTS and "_dup" not in p.stem) if (DATASET / cls).exists() else []
        if not srcs:
            continue
        rng.shuffle(srcs)
        got = 0
        for p in srcs:
            if got >= args.preview:
                break
            img = read_img(p)
            px = detect(hands, img)[1] if img is not None else []
            if len(px) != modes[ci]:
                continue
            h, w = img.shape[:2]
            skel = hand_masks((h, w), px)
            small = grabcut_mask(img, skel, px)
            gmask = skel if small is None else full_mask(small, (h, w))
            var, _ = make_variant(img, px, rng, bg_files,
                                  p_color=0.0 if args.no_color else 0.7, p_bg=1.0 if not args.no_bg else 0.0,
                                  p_move=0.0 if args.no_move else 0.9,
                                  mask=gmask if args.mask == "grabcut" else None)

            def overlay(m):
                red = np.zeros_like(img)
                red[..., 2] = 255
                return (img * (1 - 0.55 * m) + red * 0.55 * m).astype(np.uint8)

            panels = [img, overlay(skel), overlay(gmask), var]
            tag = "" if small is not None else " (GrabCut thất bại)"
            for panel, name in zip(panels, ["goc", "khung xuong", "GrabCut" + tag, "ket qua"]):
                cv2.putText(panel, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(panel, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.imwrite(str(out / f"{cls}_{got}.jpg"), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 92])
            got += 1
            made += 1
    print(f"Đã lưu {made} ảnh xem thử vào {out}/ (từ trái sang phải: gốc | mặt nạ khung xương | mặt nạ GrabCut | ảnh biến thể). "
          f"Mặt nạ tô đỏ: so xem vùng đỏ có phủ đúng bàn tay không.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=1.0, help="số ảnh augmentation = ratio x số ảnh của class trong dataset/ (mặc định 1.0: bằng nhau)")
    ap.add_argument("--max-tries", type=float, default=4.0, help="thử tối đa max-tries x số ảnh cần làm (một số biến thể bị bỏ vì MediaPipe mất tay)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", nargs="*", help="chỉ xử lý các class này")
    ap.add_argument("--force", action="store_true", help="xoá aug_data/ và cache của các class được chọn rồi làm lại")
    ap.add_argument("--no-refill", action="store_true", help="không làm bù: giữ đúng số ảnh aug còn trên đĩa (chỉ lọc landmarks_aug.npz). Class chưa từng làm aug vẫn được tạo đủ")
    ap.add_argument("--max-shift", type=float, default=0.15, help="bỏ ảnh biến thể mà landmark MediaPipe đọc lại lệch quá ngưỡng này so với landmark gốc (tính theo cỡ tay; 0 = không kiểm tra)")
    ap.add_argument("--mask", choices=["grabcut", "skeleton"], default="grabcut", help="cách tách tay khỏi nền: grabcut (theo màu thật, mặc định) hoặc skeleton (vẽ từ khung xương, thô)")
    ap.add_argument("--preview", type=int, default=0, help="chỉ lưu N ảnh xem thử mỗi class vào aug_preview/ (gốc | mặt nạ khung xương | mặt nạ GrabCut | kết quả) rồi thoát, không tạo ảnh aug")
    ap.add_argument("--allow-synthetic-bg", action="store_true", help="cho phép chạy khi backgrounds/ trống (dùng nền tự sinh)")
    ap.add_argument("--no-bg", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-move", action="store_true")
    args = ap.parse_args()

    bg_files = sorted(p for p in BG_DIR.rglob("*") if p.suffix.lower() in EXTS) if BG_DIR.exists() else []
    if not bg_files and not args.no_bg and not args.allow_synthetic_bg:
        sys.exit(f"Thư mục {BG_DIR}/ trống hoặc chưa có. Bỏ ảnh nền (phòng, bàn làm việc, tường... không có tay) vào đó, "
                 f"hoặc chạy với --allow-synthetic-bg để dùng nền tự sinh, hoặc --no-bg để không đổi nền.")
    print(f"Ảnh nền trong {BG_DIR}/: {len(bg_files)} (mỗi ảnh augmentation chọn ngẫu nhiên 1 nền, không dùng hết)")

    import mediapipe as mp
    from common import feature_one, feature_two

    d = np.load("landmarks.npz")
    classes = [str(c) for c in d["classes"]]
    modes = [int(x) for x in open("hand_modes.txt", encoding="utf-8").read().split()]
    if len(modes) != len(classes):
        sys.exit("hand_modes.txt lệch landmarks.npz: chạy lại extract_landmarks.py")

    CACHE.mkdir(exist_ok=True)
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

    if args.preview:
        preview(args, classes, modes, hands, bg_files)
        return

    for ci, cls in enumerate(classes):
        if args.classes and cls not in args.classes:
            continue
        folder, out_dir, cache = DATASET / cls, AUG_DIR / cls, CACHE / f"{cls}.npz"
        all_imgs = [p for p in folder.glob("*") if p.suffix.lower() in EXTS] if folder.exists() else []
        srcs = sorted(p for p in all_imgs if "_dup" not in p.stem)           # nguồn: chỉ ảnh gốc, không lấy bản sao
        if not srcs:
            print(f"{cls:20s} không có ảnh trong {folder}/")
            continue
        target = int(round(len(all_imgs) * args.ratio))                      # đúng bằng số ảnh của class trong dataset/
        if args.force:
            for f in out_dir.glob("*_aug*.jpg") if out_dir.exists() else []:
                f.unlink()
            if cache.exists():
                cache.unlink()
        X, names = [], []
        if cache.exists():                                                   # làm tiếp: chỉ giữ ảnh còn trên đĩa
            c = np.load(cache)
            for x, n in zip(c["X"], c["names"]):
                if Path(str(n)).exists():
                    X.append(x)
                    names.append(str(n))
        rr = random.Random(args.seed + ci)
        if args.no_refill and cache.exists():                                # không làm bù, không bớt: giữ nguyên số ảnh còn lại
            target = len(names)
        if len(names) > target:                                              # dataset/ giảm: bớt ảnh aug cho khớp
            drop = set(rr.sample(range(len(names)), len(names) - target))
            for i in drop:
                Path(names[i]).unlink(missing_ok=True)
            X = [x for i, x in enumerate(X) if i not in drop]
            names = [n for i, n in enumerate(names) if i not in drop]
        out_dir.mkdir(parents=True, exist_ok=True)

        used = {}                                                            # số biến thể đã có của từng ảnh nguồn
        for n in names:
            stem = Path(n).stem.rsplit("_aug", 1)[0]
            used[stem] = max(used.get(stem, 0), int(Path(n).stem.rsplit("_aug", 1)[1]) + 1)
        rr.shuffle(srcs)
        queue = deque(sorted(srcs, key=lambda p: used.get(p.stem, 0)))       # ảnh nguồn ít biến thể nhất đi trước -> chia đều
        rng = np.random.default_rng(args.seed * 1000 + ci + len(names))
        need, tries, max_tries = modes[ci], 0, int(args.max_tries * max(target, 1))
        px_cache, bad = {}, set()
        start = len(names)
        lost = shifted = fallback = 0
        while len(names) < target and queue and tries < max_tries:
            p = queue.popleft()
            if p in bad:
                continue
            if p not in px_cache:
                img0 = read_img(p)
                px = detect(hands, img0)[1] if img0 is not None else []
                if len(px) != need:                                          # ảnh gốc không đúng số tay của class: bỏ hẳn
                    bad.add(p)
                    continue
                small = None
                if args.mask == "grabcut":
                    small = grabcut_mask(img0, hand_masks(img0.shape[:2], px), px)
                    if small is None:
                        fallback += 1                                        # GrabCut thất bại: dùng mặt nạ khung xương
                px_cache[p] = (px, small)
            hands_src, small = px_cache[p]
            img = read_img(p)
            k = used.get(p.stem, 0)
            used[p.stem] = k + 1
            tries += 1
            var, M = make_variant(img, hands_src, rng, bg_files,
                                  p_color=0.0 if args.no_color else 0.7,
                                  p_bg=0.0 if args.no_bg else 0.9,
                                  p_move=0.0 if args.no_move else 0.9,
                                  mask=None if small is None else full_mask(small, img.shape[:2]))
            f = out_dir / f"{p.stem}_aug{k}.jpg"
            cv2.imwrite(str(f), var, [cv2.IMWRITE_JPEG_QUALITY, 95])
            var = cv2.imread(str(f))                                         # đo trên đúng ảnh đã lưu
            lms, px_new = detect(hands, var)
            queue.append(p)
            if len(lms) != need:                                             # MediaPipe mất tay hoặc thấy thừa: bỏ ảnh này
                f.unlink()
                lost += 1
                continue
            if args.max_shift > 0 and landmarks_shift(hands_src, M, px_new) > args.max_shift:
                f.unlink()                                                   # hình tay bị méo: MediaPipe đọc ra tư thế khác ảnh gốc
                shifted += 1
                continue
            h, w = var.shape[:2]
            X.append(feature_one(lms[0]) if need == 1 else feature_two(lms, w, h))
            names.append(f"{AUG_DIR.as_posix()}/{cls}/{f.name}")
            if (len(names) - start) % 200 == 0:
                print(f"  {cls}: {len(names)}/{target}", flush=True)
                np.savez(cache, X=np.array(X, np.float32).reshape(-1, 132), names=np.array(names))
        np.savez(cache, X=np.array(X, np.float32).reshape(-1, 132), names=np.array(names))
        note = "" if len(names) >= target else f"  <-- THIẾU {target - len(names)} (MediaPipe hay mất tay, hoặc ít ảnh gốc hợp lệ)"
        print(f"{cls:20s} {len(names):5d}/{target} ảnh trong {out_dir}/ (làm thêm {len(names) - start}, thử {tries}; loại: mất tay {lost}, lệch landmark {shifted}; GrabCut thất bại {fallback} ảnh nguồn){note}")

    # gộp mọi class
    Xs, ys, ps = [], [], []
    for ci, cls in enumerate(classes):
        f = CACHE / f"{cls}.npz"
        if f.exists():
            c = np.load(f)
            keep = [i for i, n in enumerate(c["names"]) if Path(str(n)).exists()]
            if keep:
                Xs.append(c["X"][keep])
                ys += [ci] * len(keep)
                ps += [str(c["names"][i]) for i in keep]
    if not Xs:
        sys.exit("Không có mẫu augmentation nào.")
    np.savez(OUT, X=np.concatenate(Xs), y=np.array(ys, dtype=np.int64), paths=np.array(ps), classes=np.array(classes))
    print(f"\nĐã lưu {OUT}: {len(ys)} mẫu, {len(set(ys))} class. Xem ảnh trong {AUG_DIR}/ ; xoá ảnh xấu rồi chạy lại là được (sẽ làm bù cho đủ số lượng).")


if __name__ == "__main__":
    main()