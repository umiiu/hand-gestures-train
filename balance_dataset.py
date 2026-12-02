import argparse
import random
import re
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def norm_class(name: str) -> str:
    """'one (2)' -> 'one'. Windows tự thêm ' (2)' khi sao chép tên trùng, đó không phải class mới."""
    return re.sub(r"\s*\(\d+\)\s*$", "", name).strip()


def is_zone(p: Path) -> bool:
    return p.is_file() and p.name.endswith(":Zone.Identifier")


def images_in(d: Path):
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS)


def is_dup(p: Path) -> bool:
    return re.search(r"_dup\d+$", p.stem) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="frames", help="nguồn: CHỈ ĐỌC, không bao giờ bị sửa ảnh")
    ap.add_argument("--dst", default="dataset", help="đích: nơi gộp và cân bằng")
    ap.add_argument("--max", type=int, default=1500, help="số ảnh mỗi class trong dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delete", action="store_true",
                    help="xoá hẳn ảnh dư (mặc định: chuyển sang <dst>_removed/ để khôi phục được)")
    ap.add_argument("--no-upsample", action="store_true", help="không nhân bản ảnh cho class thiếu")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in ra, không thay đổi gì")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    removed_root = Path(args.dst + "_removed")
    random.seed(args.seed)
    dst.mkdir(exist_ok=True)

    def removed_names(cls):
        """Tên ảnh đã bị bỏ bớt của class này (gộp cả thư mục kiểu 'one (2)' trong dataset_removed/)."""
        names = set()
        if removed_root.exists():
            for d in removed_root.iterdir():
                if d.is_dir() and norm_class(d.name) == cls:
                    names |= {p.name for p in images_in(d)}
        return names

    # ---- 1. Xoá file Zone.Identifier (rác của Windows, không phải ảnh) ----
    zones = [p for r in (src, dst) if r.exists() for p in r.rglob("*") if is_zone(p)]
    print(f"Zone.Identifier: {len(zones)} file")
    if not args.dry_run:
        for p in zones:
            p.unlink()

    # ---- 1b. Gộp thư mục kiểu "one (2)" trong dataset/ vào "one" ----
    for d in sorted(p for p in dst.iterdir() if p.is_dir()):
        base = norm_class(d.name)
        if base == d.name or not base:
            continue
        print(f"Gộp {d.name}/ -> {base}/")
        if args.dry_run:
            continue
        target = dst / base
        target.mkdir(exist_ok=True)
        for p in d.iterdir():
                if not p.is_file():
                    continue
                dest = target / p.name
                if not dest.exists():
                    shutil.move(str(p), str(dest))
                elif dest.stat().st_size == p.stat().st_size:
                    p.unlink()                          # cùng tên, cùng dung lượng: cùng một ảnh, bỏ bản trùng
                else:
                    k = 1                               # cùng tên nhưng khác ảnh: đổi tên để giữ cả hai
                    while (target / f"{p.stem}_m{k}{p.suffix}").exists():
                        k += 1
                    shutil.move(str(p), str(target / f"{p.stem}_m{k}{p.suffix}"))
        try:
            d.rmdir()
        except OSError:
            print(f"   (còn file lạ trong {d}/, mình không xoá thư mục này)")

    # ---- 2. Đẩy frames/ sang dataset/ (copy, frames/ giữ nguyên) ----
    # Thư mục nguồn kiểu "one (2)" được đẩy vào cùng class "one".
    # Ảnh nào trước đây đã bị bỏ bớt (nằm trong dataset_removed/) thì không copy lại
    src_classes = sorted(p for p in src.iterdir() if p.is_dir())
    copied = {}
    for cls_dir in src_classes:
        cls = norm_class(cls_dir.name) or cls_dir.name
        out = dst / cls
        gone = removed_names(cls)
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
        n = 0
        for img in images_in(cls_dir):
            if img.name in gone or (out / img.name).exists():
                continue
            if not args.dry_run:
                shutil.copy(img, out / img.name)
            n += 1
        copied[cls] = copied.get(cls, 0) + n

    # ---- 3. Cân bằng mọi class trong dataset/ về --max ảnh ----
    names = sorted({norm_class(p.name) or p.name for p in dst.iterdir() if p.is_dir()} | set(copied))
    print(f"\n[{src}/ -> {dst}/, cân bằng mỗi class về {args.max} ảnh]")
    print(f"{'class':22s} {'từ frames':>10s} {'trước':>7s} {'sau':>7s} {'bỏ bớt':>7s} {'nhân bản':>9s}")

    total_removed = total_dup = 0
    for name in names:
        cls_dir = dst / name
        # bản nhân bản cũ xoá đi để chạy lại không bị chồng
        if not args.dry_run and cls_dir.exists():
            for p in images_in(cls_dir):
                if is_dup(p):
                    p.unlink()

        originals = [p for p in images_in(cls_dir) if not is_dup(p)]
        before = len(originals) + (copied.get(name, 0) if args.dry_run else 0)
        removed = dup = 0

        if before > args.max:
            if args.dry_run:
                removed = before - args.max
            else:
                random.shuffle(originals)
                extra = originals[args.max:]
                removed = len(extra)
                for p in extra:
                    if args.delete:
                        p.unlink()
                    else:
                        d = removed_root / name
                        d.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(p), str(d / p.name))

        elif 0 < before < args.max and not args.no_upsample:
            dup = args.max - before
            if not args.dry_run:
                pool = originals[:]
                random.shuffle(pool)
                for n in range(dup):
                    s = pool[n % len(pool)]
                    round_no = n // len(pool) + 1
                    shutil.copy2(s, cls_dir / f"{s.stem}_dup{round_no}{s.suffix}")

        total_removed += removed
        total_dup += dup
        after = args.max if (dup or before > args.max) else before
        print(f"{name:22s} {copied.get(name, 0):10d} {before:7d} {after:7d} {removed:7d} {dup:9d}")

    where = "xoá hẳn" if args.delete else f"chuyển sang {removed_root}/"
    note = " (dry-run, chưa thay đổi gì)" if args.dry_run else ""
    print(f"\nTổng bỏ bớt: {total_removed} ({where}), tổng nhân bản: {total_dup}{note}")
    print(f"{src}/ không bị thay đổi ảnh nào. Nhớ chạy lại extract_landmarks.py và train_onnx.py.")


if __name__ == "__main__":
    main()