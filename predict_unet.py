"""Dong goi U-Net thanh ham predict() theo giao dien chung. Phan cua Tu.

Giao dien nay ca ba nhom (U-Net, CNN, Random Forest) deu phai viet giong nhau,
de ben ghep chuong trinh thay model nao vao cung chay (claude.md muc 6):

    from predict_unet import predict
    x, y, do_tin_cay = predict(anh)

Chay thu:  python predict_unet.py
"""
from pathlib import Path

import numpy as np
import torch

from unet import UNet, dua_vao_model, lay_diem

# Duong dan TUYET DOI (tinh tu vi tri file nay), khong phai tuong doi: nguoi dung
# co the chay chuong trinh tu bat ki thu muc nao.
GOC = Path(__file__).resolve().parent
MAC_DINH = GOC / "model_da_train" / "unet.pt"
_model = None
_thong_tin = None


def nap(duong_dan=MAC_DINH):
    """Nap model tu file .pt. Goi mot lan, cac lan predict sau dung lai."""
    global _model, _thong_tin
    d = torch.load(duong_dan, map_location="cpu", weights_only=True)
    m = UNet(d["noi_tat"])
    m.load_state_dict(d["trong_so"])
    m.eval()
    _model, _thong_tin = m, {k: v for k, v in d.items() if k != "trong_so"}
    return _thong_tin


def predict(anh):
    """anh: (192, 320, 2) gia tri 0-1, kenh 0 = xam, kenh 1 = anh hieu.

    Tra ve (x, y, do_tin_cay): x, y la pixel tren ANH DA CAT; do_tin_cay 0-1,
    gan 0 nghia la khong thay A (can canh, replay, A ra ngoai khung).
    """
    if _model is None:
        nap()
    with torch.no_grad():
        ban_do = _model(dua_vao_model(anh, chia=1))[0].numpy()   # anh da la 0-1
    x, y, tin = lay_diem(ban_do)
    return x, y, min(1.0, max(0.0, tin))      # giao dien quy dinh 0-1; dau ra model
                                              # khong qua sigmoid nen dinh co the > 1


def predict_nhieu(ds_anh, lo=32):
    """Nhu predict nhung cho nhieu anh mot luc, nhanh hon han khi chay video."""
    if _model is None:
        nap()
    ra = []
    with torch.no_grad():
        for i in range(0, len(ds_anh), lo):
            for b in _model(dua_vao_model(np.asarray(ds_anh[i:i + lo]), chia=1)).numpy():
                x, y, tin = lay_diem(b)
                ra.append((x, y, min(1.0, max(0.0, tin))))
    return ra


if __name__ == "__main__":
    import time

    print("Thong tin model:", nap())
    d = np.load(GOC / "Data" / "tran06.npz")
    lay = d["dung"] & ~np.isnan(d["nhan"][:, 0])
    anh, nhan = d["anh"][lay][:64].astype(np.float32) / 255, d["nhan"][lay][:64]

    x, y, tin = predict(anh[0])
    print(f"\n1 anh: doan ({x:.1f}, {y:.1f}) tin cay {tin:.3f} | nhan that "
          f"({nhan[0][0]:.1f}, {nhan[0][1]:.1f})")

    t = time.perf_counter()
    kq = predict_nhieu(anh)
    giay = time.perf_counter() - t
    sai = np.linalg.norm(np.array([k[:2] for k in kq]) - nhan, axis=1)
    print(f"64 anh: sai so trung vi {np.median(sai):.2f} px | "
          f"do tin cay thap nhat {min(k[2] for k in kq):.3f}")
    print(f"Toc do: {giay / len(anh) * 1000:.0f} ms moi anh tren CPU")
