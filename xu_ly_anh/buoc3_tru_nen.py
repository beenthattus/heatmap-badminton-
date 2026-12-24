"""Buoc 3: tao anh SAN TRONG, roi tru nen. Chay sau buoc 2.

Y tuong: camera dung yen, nen tai mot pixel, mat san hien ra o da so anh, nguoi
chi di ngang qua o vai anh. Xep cac gia tri cua pixel do tu nho den lon roi lay
gia tri O GIUA (trung vi) thi duoc mau mat san.
    Vi du: 90 91 90 230 89  ->  trung vi 90 (mat san).  Trung binh lai ra 118 (sai).

Chay voi 8 tran:   python xu_ly_anh/buoc3_tru_nen.py
    du_lieu/nen/tran01.png                anh san trong
    du_lieu/kiem_tra/tru_nen_tran01.jpg   anh goc | san trong | anh hieu
Chay voi 1 video:  python xu_ly_anh/buoc3_tru_nen.py video/2.mp4
    du_lieu/nen/2.png                     anh san trong
    du_lieu/kiem_tra/tru_nen_2.mp4        video goc | video hieu, 5 khung/giay
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from buoc2_tim_goc import (FPS, GOC, KHOP_SAN, RA_KT, doc_H, doc_nhan, duyet_video,
                           ghi_anh, lay_khung)
from tim_san import frame_score

RA_NEN = GOC / "du_lieu" / "nen"
SO_ANH = 100


def tao_nen(ds_anh):
    """Danh sach anh mau cung kich thuoc -> anh san trong (trung vi tung pixel)."""
    return np.median(np.stack(ds_anh), axis=0, overwrite_input=True).astype(np.uint8)


def anh_hieu(anh, nen):
    """|anh - nen|, tra ve 1 kenh 0-255. Sang = khac san trong = co the la nguoi.

    Tru rieng 3 kenh mau roi lay kenh khac nhieu nhat: ao do tren san xanh co the
    trung do sang (doi sang xam roi moi tru thi mat), nhung khac han ve mau.
    Dung cv2.absdiff vi kieu uint8 khong co so am: 90 - 230 cua numpy ra 116, sai.
    """
    return cv2.absdiff(anh, nen).max(axis=2)


def lam(ten, nguon):
    H = doc_H(ten)
    # Chi giu khung dung goc quay. Can canh, replay lan vao thi san trong bi sai.
    tot = [k for k in lay_khung(nguon, SO_ANH) if frame_score(k, H) >= KHOP_SAN]
    if not tot:
        raise SystemExit(f"LOI: {ten} khong co khung nao dung goc quay")
    nen = tao_nen(tot)
    ghi_anh(RA_NEN / f"{ten}.png", nen)
    print(f"{ten:8} dung {len(tot)}/{SO_ANH} khung de tao san trong", flush=True)
    if len(tot) < 20:
        print("CANH BAO: qua it khung, san trong co the con vet nguoi")

    if isinstance(nguon, list):                                # 8 tran: 3 anh dau, giua, cuoi
        hang = []
        for i in np.linspace(0, len(tot) - 1, 5).astype(int)[1:4]:
            hieu = cv2.cvtColor(anh_hieu(tot[i], nen), cv2.COLOR_GRAY2BGR)
            hang.append(np.hstack([cv2.resize(a, (640, 360)) for a in (tot[i], nen, hieu)]))
        ghi_anh(RA_KT / f"tru_nen_{ten}.jpg", np.vstack(hang))
        return
    cao, rong = nen.shape[:2]
    ra = cv2.VideoWriter(str(RA_KT / f"tru_nen_{ten}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS, (rong * 2, cao))
    for k in duyet_video(nguon):
        if frame_score(k, H) >= KHOP_SAN:
            ra.write(np.hstack([k, cv2.cvtColor(anh_hieu(k, nen), cv2.COLOR_GRAY2BGR)]))
    ra.release()


if __name__ == "__main__":
    RA_KT.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        lam(Path(sys.argv[1]).stem, Path(sys.argv[1]))
    else:
        nhan = doc_nhan()
        with ProcessPoolExecutor(2) as nhom:                   # chi 2 tran mot luc vi ton RAM
            list(nhom.map(lam, nhan, nhan.values()))
    print("Mo tru_nen_* trong", RA_KT)
