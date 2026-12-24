"""Buoc 4: cat lay NUA SAN GAN (tu luoi den vach cuoi gan), dua ve 320 x 192.

Chay sau buoc 2 va buoc 3.
Chay voi 8 tran:   python xu_ly_anh/buoc4_cat_san.py
    du_lieu/cat/tran01.npz                anh da cat + nhan moi, dung de train
    du_lieu/kiem_tra/cat_tran01.jpg       20 anh da cat, cham do = nhan chan A
Chay voi 1 video:  python xu_ly_anh/buoc4_cat_san.py video/2.mp4
    du_lieu/kiem_tra/cat_2.mp4            kenh xam | kenh hieu, da cat

Doc file npz:
    d = np.load("du_lieu/cat/tran01.npz")
    d["anh"]    (so anh, 192, 320, 2) so nguyen 0-255, CHIA 255 truoc khi dua vao model
    d["nhan"]   (so anh, 2) x, y tren anh da cat; NaN = anh Null
    d["dung"]   (so anh,) True = dung goc quay, va nhan khong nam ngoai vung cat
"""
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from buoc2_tim_goc import FPS, GOC, KHOP_SAN, RA_KT, doc_anh, doc_H, doc_nhan, duyet_video, ghi_anh
from buoc3_tru_nen import RA_NEN, anh_hieu
from tim_san import L, W, frame_score, project

RONG, CAO = 320, 192        # kich thuoc anh dua vao model
# 4 goc nua san gan (met): luoi o y = L / 2 = 6.7, vach cuoi gan o y = L = 13.4
NUA_SAN = [(0, L / 2), (W, L / 2), (W, L), (0, L)]
RA_CAT = GOC / "du_lieu" / "cat"


def tinh_khung_cat(H, rong_anh, cao_anh):
    """Hinh chu nhat (x0, y0, x1, y1) vua khit nua san gan.

    Canh tren nam dung duong luoi, nen A dung sat luoi se bi cat mat than tren.
    Khong sao, vi model chi can tim CHAN, ma chan luon nam trong nua san nay.
    """
    p = project(H, NUA_SAN)
    x0, y0 = np.floor(p.min(axis=0)).astype(int).tolist()
    x1, y1 = np.ceil(p.max(axis=0)).astype(int).tolist()
    return max(0, x0), max(0, y0), min(rong_anh, x1), min(cao_anh, y1)


def tien_xu_ly(anh, nen, khung_cat):
    """Anh goc -> dau vao cua model: (192, 320, 2), gia tri 0-1.

    Anh luc train va khung video luc chay that deu phai di qua ham nay.
    """
    x0, y0, x1, y1 = khung_cat
    anh, nen = anh[y0:y1, x0:x1], nen[y0:y1, x0:x1]
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    hai_kenh = [cv2.resize(k, (RONG, CAO), interpolation=cv2.INTER_AREA)
                for k in (xam, anh_hieu(anh, nen))]
    return np.dstack(hai_kenh).astype(np.float32) / 255


def goc_sang_cat(x, y, khung_cat):
    """Diem tren anh goc -> tren anh da cat: tru goc khung cat, roi nhan ti le co."""
    x0, y0, x1, y1 = khung_cat
    return (x - x0) * RONG / (x1 - x0), (y - y0) * CAO / (y1 - y0)


def cat_sang_goc(x, y, khung_cat):
    """Nguoc lai: ket qua cua model -> anh goc."""
    x0, y0, x1, y1 = khung_cat
    return x * (x1 - x0) / RONG + x0, y * (y1 - y0) / CAO + y0


def chuan_bi(ten):
    """Lay ket qua cua buoc 2 va buoc 3: goc san, san trong; tinh khung cat."""
    H = doc_H(ten)
    if not (RA_NEN / f"{ten}.png").exists():
        raise SystemExit(f"LOI: chua co san trong cua {ten}. Chay buoc3_tru_nen.py truoc.")
    nen = doc_anh(RA_NEN / f"{ten}.png")
    return H, nen, tinh_khung_cat(H, nen.shape[1], nen.shape[0])


def lam_1_tran(ten, ds):
    H, nen, khung_cat = chuan_bi(ten)

    def lam_1_anh(d):
        anh = doc_anh(GOC / d["duong_dan"])
        x = tien_xu_ly(anh, nen, khung_cat)
        return np.round(x * 255).astype(np.uint8), frame_score(anh, H) >= KHOP_SAN

    with ThreadPoolExecutor(2) as nhom:                 # 2 anh mot luc cho nhanh
        anh_cat, dung_goc = zip(*nhom.map(lam_1_anh, ds))
    anh_cat, dung_goc = np.stack(anh_cat), np.array(dung_goc)
    nhan = np.array([goc_sang_cat(float(d["x"]), float(d["y"]), khung_cat) if d["x"] != ""
                     else (np.nan, np.nan) for d in ds], np.float32)
    ngoai = ((nhan < 0) | (nhan >= (RONG, CAO))).any(axis=1)     # NaN so sanh luon ra False
    dung = dung_goc & ~ngoai
    np.savez_compressed(RA_CAT / f"{ten}.npz", anh=anh_cat, nhan=nhan, dung=dung)

    # Anh kiem tra: 20 anh rai deu, cham do = nhan
    co = np.flatnonzero(dung & ~np.isnan(nhan[:, 0]))
    o = []
    for i in co[np.linspace(0, len(co) - 1, 20).astype(int)]:
        a = cv2.cvtColor(anh_cat[i, :, :, 0], cv2.COLOR_GRAY2BGR)
        cv2.circle(a, np.round(nhan[i]).astype(int).tolist(), 3, (0, 0, 255), -1)
        o.append(cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    ghi_anh(RA_KT / f"cat_{ten}.jpg", np.vstack([np.hstack(o[k:k + 5]) for k in range(0, 20, 5)]))
    print(f"{ten:8} {str(khung_cat):24} {len(ds):6} {(~dung_goc).sum():9} "
          f"{(dung_goc & ngoai).sum():11} {dung.sum():9}", flush=True)


def lam_video(video):
    H, nen, khung_cat = chuan_bi(video.stem)
    ra = cv2.VideoWriter(str(RA_KT / f"cat_{video.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS, (RONG * 2, CAO))
    xet = dung = 0
    for k in duyet_video(video):
        xet += 1
        if frame_score(k, H) >= KHOP_SAN:
            dung += 1
            x = np.round(tien_xu_ly(k, nen, khung_cat) * 255).astype(np.uint8)
            ra.write(cv2.cvtColor(np.hstack([x[:, :, 0], x[:, :, 1]]), cv2.COLOR_GRAY2BGR))
    ra.release()
    print(f"Khung cat {khung_cat}. Da cat {dung}/{xet} khung, bo {xet - dung} khung khac goc quay")


if __name__ == "__main__":
    RA_CAT.mkdir(exist_ok=True, parents=True)
    RA_KT.mkdir(exist_ok=True, parents=True)
    if len(sys.argv) > 1:
        lam_video(Path(sys.argv[1]))
    else:
        nhan = doc_nhan()
        print("tran     khung cat (x0,y0,x1,y1)  so anh  khac goc  ngoai vung  dung duoc", flush=True)
        with ProcessPoolExecutor(3) as nhom:            # 3 tran mot luc cho nhanh
            list(nhom.map(lam_1_tran, nhan, nhan.values()))
    print("Mo cat_* trong", RA_KT)
