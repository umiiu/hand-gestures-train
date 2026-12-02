"""Chạy cả quy trình bằng 1 lệnh.   python run_all.py            -> frames, balance, landmarks, augment, train
   python run_all.py --no-aug      -> bỏ bước augmentation ảnh
   python run_all.py --from landmarks   -> chạy từ bước 'landmarks' trở đi
   python run_all.py --only train       -> chỉ chạy 1 bước
Các bước: frames, balance, landmarks, augment, train. Lỗi ở bước nào thì dừng ngay ở đó."""
import argparse
import subprocess
import sys

STEPS = [
    ("frames", ["extract_frames.py"]),
    ("balance", ["balance_dataset.py"]),
    ("landmarks", ["extract_landmarks.py"]),
    ("augment", ["augment_images.py"]),
    ("train", ["train_onnx.py"]),
]
names = [n for n, _ in STEPS]

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", choices=names, default=names[0], help="bắt đầu từ bước này")
ap.add_argument("--only", choices=names, help="chỉ chạy một bước")
ap.add_argument("--no-aug", action="store_true", help="bỏ bước augment ảnh")
ap.add_argument("--force-aug", action="store_true", help="làm lại augment từ đầu (augment_images.py --force)")
ap.add_argument("--no-refill", action="store_true", help="augment: giữ đúng số ảnh còn lại, không làm bù ảnh đã xoá")
ap.add_argument("--max", type=int, help="balance: số ảnh mỗi class trong dataset/ (không đặt thì balance_dataset.py dùng 1500)")
ap.add_argument("--aug-ratio", type=float, help="augment: số ảnh aug = tỉ lệ này x số ảnh của class trong dataset/ (không đặt thì 1.0, bằng nhau)")
args = ap.parse_args()

todo = [(n, c) for n, c in STEPS if (n == args.only if args.only else names.index(n) >= names.index(args.start))]
if args.no_aug:
    todo = [(n, c) for n, c in todo if n != "augment"]

for n, cmd in todo:
    if n == "augment" and args.force_aug:
        cmd = cmd + ["--force"]
    if n == "augment" and args.no_refill:
        cmd = cmd + ["--no-refill"]
    if n == "augment" and args.aug_ratio is not None:
        cmd = cmd + ["--ratio", str(args.aug_ratio)]
    if n == "balance" and args.max:
        cmd = cmd + ["--max", str(args.max)]
    print(f"\n===== [{n}] python {' '.join(cmd)} =====", flush=True)
    if subprocess.run([sys.executable] + cmd).returncode != 0:
        sys.exit(f"\nBước '{n}' bị lỗi, dừng. Sửa xong chạy tiếp: python run_all.py --from {n}")
print("\nXong toàn bộ quy trình.")