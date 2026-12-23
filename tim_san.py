"""Tìm sân trong một video:  python tim_san.py tran01.mp4
Tạo ra: tran01_san.jpg (vạch sân vẽ đè để kiểm tra bằng mắt) và tran01_goc.json (4 góc sân, pixel)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from court_detect import CORNERS, SEGMENTS, detect_from_frames, frame_score, project


def lay_khung(path, n=40):
    """Lấy n khung rải đều trong video."""
    cap = cv2.VideoCapture(str(path))
    tong = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    khung = []
    for i in np.linspace(0, tong - 1, n + 2).astype(int)[1:-1]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        if ok:
            khung.append(im)
    cap.release()
    return khung


def ve_san(im, H):
    im = im.copy()
    for a, b in SEGMENTS:
        p, q = project(H, [a, b]).round().astype(int)
        cv2.line(im, tuple(map(int, p)), tuple(map(int, q)), (0, 0, 255), 2, cv2.LINE_AA)
    return im


if __name__ == "__main__":
    video = Path(sys.argv[1])
    khung = lay_khung(video)
    if not khung:
        sys.exit(f"Không đọc được video: {video}")
    H, phieu = detect_from_frames(khung)
    if H is None or phieu < 3:
        sys.exit(f"KHÔNG CHẮC (chỉ {phieu} khung đồng ý) -> hãy click 4 góc bằng tay.")
    diem = [frame_score(k, H) for k in khung]
    cv2.imwrite(f"{video.stem}_san.jpg", ve_san(khung[int(np.argmax(diem))], H))
    goc = project(H, CORNERS).round(1).tolist()
    ten = ["tren_trai", "tren_phai", "duoi_phai", "duoi_trai"]
    Path(f"{video.stem}_goc.json").write_text(json.dumps(dict(zip(ten, goc)), indent=2))
    print(f"Tìm thấy sân: {phieu}/{len(khung)} khung đồng ý, điểm khớp cao nhất {max(diem):.2f}")
    print("4 góc:", dict(zip(ten, goc)))
