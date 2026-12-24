"""Buoc 2: tim 4 goc san.

Chay voi 8 tran:   python xu_ly_anh/buoc2_tim_goc.py
Chay voi 1 video:  python xu_ly_anh/buoc2_tim_goc.py video/2.mp4
Tao ra: goc_san.json                        4 goc cua tung tran / video (pixel anh goc)
        du_lieu/kiem_tra/goc_tran01.jpg     4 goc (vang) va vach ca san (do)
"""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

GOC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GOC))                # de goi duoc tim_san.py o thu muc ngoai
from tim_san import CORNERS, detect_court, frame_score, project, ve_san

RA_KT = GOC / "du_lieu" / "kiem_tra"
FILE_GOC = GOC / "goc_san.json"
TEN_GOC = ["tren_trai", "tren_phai", "duoi_phai", "duoi_trai"]   # cung thu tu voi CORNERS
SO_KHUNG = 40            # lay 40 khung rai deu de bo phieu
SO_LAN_TIM = 15          # tim san tren toi da 15 khung (moi lan vai giay)
KHOP_SAN = 0.7           # khop vach san duoi muc nay = can canh, replay, goc quay khac
FPS = 5                  # voi video: xu ly 5 khung/giay


# ----- Ham dung chung cho ca 3 buoc -----
def doc_anh(duong_dan):
    """Nhu cv2.imread nhung chiu duoc duong dan co dau tieng Viet tren Windows."""
    return cv2.imdecode(np.fromfile(str(duong_dan), np.uint8), cv2.IMREAD_COLOR)


def ghi_anh(duong_dan, anh):
    duong_dan.parent.mkdir(exist_ok=True, parents=True)
    cv2.imencode(duong_dan.suffix, anh)[1].tofile(str(duong_dan))


def doc_nhan():
    """nhan.csv -> {"tran01": [cac dong], ...}, da xep theo thoi gian."""
    theo_tran = {}
    with open(GOC / "du_lieu" / "nhan.csv", encoding="utf-8") as f:
        for d in csv.DictReader(f):
            theo_tran.setdefault(d["tran"], []).append(d)
    return theo_tran


def lay_khung(nguon, so_khung):
    """Lay cac khung rai deu. nguon = danh sach dong trong nhan.csv, hoac duong dan video."""
    if isinstance(nguon, list):
        vi_tri = np.linspace(0, len(nguon) - 1, min(so_khung, len(nguon))).astype(int)
        return [doc_anh(GOC / nguon[i]["duong_dan"]) for i in vi_tri]
    cap = cv2.VideoCapture(str(nguon))
    khung = []
    for i in np.linspace(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 1, so_khung).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, k = cap.read()
        if ok:
            khung.append(k)
    cap.release()
    if not khung:
        raise SystemExit(f"LOI: khong doc duoc video {nguon}")
    return khung


def duyet_video(duong_dan):
    """Tra ve lan luot 5 khung moi giay cua video."""
    cap = cv2.VideoCapture(str(duong_dan))
    buoc = max(1, round(cap.get(cv2.CAP_PROP_FPS) / FPS))
    i = 0
    while cap.grab():                       # grab: di qua khung, chua giai ma mau nen nhanh
        if i % buoc == 0:
            ok, k = cap.retrieve()
            if ok:
                yield k
        i += 1
    cap.release()


def doc_H(ten):
    """Doc goc_san.json -> H, doi MET tren san thanh PIXEL tren anh goc."""
    goc_san = json.loads(FILE_GOC.read_text(encoding="utf-8")) if FILE_GOC.exists() else {}
    if ten not in goc_san:
        raise SystemExit(f"LOI: chua co goc san cua {ten}. Chay buoc2_tim_goc.py truoc.")
    return cv2.getPerspectiveTransform(CORNERS, np.float32([goc_san[ten][t] for t in TEN_GOC]))


# ----- Viec rieng cua buoc 2 -----
def tim_goc_quay(khung):
    """Nhieu khung -> (H, so phieu) cua goc quay xuat hien nhieu nhat.

    Khong tin 1 khung vi no co the la can canh. detect_court cham, frame_score nhanh,
    nen khung nao da khop voi san tim duoc roi thi khong tim lai.
    """
    for phan_che in (0, 0.3):
        # Lan 1 dung nguyen anh. Khong thay thi lan 2 che 30% phia tren, vi khan dai va
        # bien quang cao nhieu net trang, may de ghep nham san vao do (gap o tran08).
        ds_H = []
        for i in np.linspace(0, len(khung) - 1, min(SO_LAN_TIM, len(khung))).astype(int):
            if any(frame_score(khung[i], H) >= KHOP_SAN for H in ds_H):
                continue
            anh = khung[i].copy()
            anh[:int(phan_che * len(anh))] = 0
            H, _ = detect_court(anh)
            # Quay tu sau san thi vach cuoi GAN phai o nua duoi anh. Khong thi la ghep nham
            # vao khan dai. Bo phieu khong bat duoc loi nay vi khan dai cung dung yen.
            if H is not None and project(H, CORNERS)[2:, 1].min() > 0.5 * len(anh):
                ds_H.append(H)
        if ds_H:
            phieu = [sum(frame_score(k, H) >= KHOP_SAN for k in khung) for H in ds_H]
            if max(phieu) >= 0.1 * len(khung):
                return ds_H[int(np.argmax(phieu))], max(phieu)
    return None, 0


def lam(ten, nguon):
    khung = lay_khung(nguon, SO_KHUNG)
    H, phieu = tim_goc_quay(khung)
    if H is None:
        raise SystemExit(f"LOI: khong tim thay san trong {ten}")
    goc = np.round(project(H, CORNERS), 1)
    anh = max(khung, key=lambda k: frame_score(k, H))          # khung khop nhat de ve
    ve = ve_san(anh, H)
    for x, y in goc:
        cv2.circle(ve, (round(x), round(y)), anh.shape[1] // 100, (0, 255, 255), 3)
    ghi_anh(RA_KT / f"goc_{ten}.jpg", ve)
    print(f"{ten:8} {phieu:3}/{len(khung)} khung cung goc quay, do khop {frame_score(anh, H):.2f}"
          f"   goc: {goc.tolist()}", flush=True)
    return {"kich_thuoc": [anh.shape[1], anh.shape[0]],
            **{t: g for t, g in zip(TEN_GOC, goc.tolist())}}


if __name__ == "__main__":
    goc_san = json.loads(FILE_GOC.read_text(encoding="utf-8")) if FILE_GOC.exists() else {}
    if len(sys.argv) > 1:
        video = Path(sys.argv[1])
        goc_san[video.stem] = lam(video.stem, video)
    else:
        nhan = doc_nhan()
        with ProcessPoolExecutor(3) as nhom:                   # 3 tran mot luc cho nhanh
            goc_san.update(zip(nhan, nhom.map(lam, nhan, nhan.values())))
    FILE_GOC.write_text(json.dumps(goc_san, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Da luu goc_san.json. Mo anh goc_*.jpg trong", RA_KT)
