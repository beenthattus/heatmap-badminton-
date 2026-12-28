"""Cham diem cuoi cung cho cac model, tren tap val hoac tap TEST.

    python cham_test.py val      # tran06. Chay bao nhieu lan cung duoc.
    python cham_test.py test     # tran07 + tran08. CHI CHAY MOT LAN.

Vi sao chi mot lan: tap test tra loi cau "model chay tren tran chua tung thay
thi duoc bao nhieu". No chi tra loi dung khi ta CHUA nhin vao no. Nhin roi thi
se vo thuc chinh model theo, va con so khong con y nghia nua.
Nen che do test TU CHOI chay neu ket_qua/diem_test.md da ton tai.

Ghi chu ve Random Forest: file model_da_train/random_forest.joblib da hoc CA 8
TRAN nen khong duoc cham. Script nay dung random_forest_chi_5_tran.joblib,
ban chi hoc tran01-05. Tao lai bang scripts trong NHAT_KY muc 28/12 neu mat.
"""
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parent
sys.path[:0] = [str(GOC), str(GOC / "xu_ly_anh"), str(GOC / "random_forest"), str(GOC / "cnn")]
from cham_diem import NGUONG_M, THU_MUC_DL, sang_met       # noqa: E402

RA = GOC / "ket_qua"
MODEL = GOC / "model_da_train"
TAP = {"val": ["tran06"], "test": ["tran07", "tran08"]}


def ma_bam(f):
    """8 ky tu dau cua SHA-256. De sau nay chung minh da cham dung file nao."""
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()[:8] if Path(f).exists() else "----"


def nap_cac_model():
    """Tra ve [(ten, ham predict, duong dan file)]. Thieu file nao thi bo qua file do."""
    ds = []

    import torch
    from unet import UNet, dua_vao_model, lay_diem

    def lam_unet(f):
        d = torch.load(f, map_location="cpu", weights_only=True)
        m = UNet(d["noi_tat"])
        m.load_state_dict(d["trong_so"])
        m.eval()

        def doan(anh):
            with torch.no_grad():
                b = m(dua_vao_model(anh, chia=1))[0].numpy()
            x, y, tin = lay_diem(b)
            return x, y, min(1.0, max(0.0, tin))
        return doan

    for ten, f in [("U-Net", MODEL / "unet.pt"),
                   ("U-Net khong noi tat", MODEL / "unet_khong_noi_tat.pt")]:
        if f.exists():
            ds.append((ten, lam_unet(f), f))

    f = MODEL / "random_forest_chi_5_tran.joblib"
    if f.exists():
        import joblib
        import random_forest as rf
        m = joblib.load(f)

        def doan_rf(anh):
            dt = rf.rut_gon(anh[:, :, 1])
            if dt.max() == 0:                       # anh hieu toi den: khong co ai
                return 0.0, 0.0, 0.0
            cay = np.array([c.predict(dt[None].astype(np.float32), check_input=False)[0]
                            for c in m.estimators_])
            x, y = cay.mean(axis=0)
            return float(x), float(y), float(rf.do_tin_cay(cay))
        ds.append(("Random Forest", doan_rf, f))

    f = MODEL / "cnn.pt"
    if f.exists():
        import predict_cnn
        predict_cnn.nap(f)
        ds.append(("CNN", predict_cnn.predict, f))
    return ds


def doc_tran(ten):
    d = np.load(THU_MUC_DL / f"{ten}.npz")
    lay = d["dung"] & ~np.isnan(d["nhan"][:, 0])
    return d["anh"][lay].astype(np.float32) / 255, d["nhan"][lay]


def sai_so_met(ten, doan, nhan):
    """Mang khoang cach (met) giua diem doan va nhan that, tung anh."""
    return np.linalg.norm(sang_met(ten, doan) - sang_met(ten, nhan), axis=1)


def chi_so(sai):
    return (f"| {np.median(sai):.3f} m | {(sai < NGUONG_M).mean():.1%} | "
            f"{sai.max():.2f} m | {len(sai)} |")


def main(che_do):
    cac_tran = TAP[che_do]
    ra_file = RA / f"diem_{che_do}.md"

    if che_do == "test" and ra_file.exists():
        raise SystemExit(
            f"DUNG LAI: {ra_file} da ton tai, tuc tap test DA MO ROI.\n"
            "Tap test chi duoc mo mot lan. Muon chay lai thi phai tu tay xoa file do,\n"
            "va phai ghi ro trong bao cao la da mo tap test nhieu lan.")

    models = nap_cac_model()
    if not models:
        raise SystemExit("Khong tim thay model nao trong model_da_train/")

    dong = [f"# Diem tren tap {che_do.upper()}: {', '.join(cac_tran)}", "",
            f"Chay luc {datetime.now():%H:%M ngay %d/%m/%Y}.", "",
            "| Model | File | Ma bam |", "| :--- | :--- | :--- |"]
    for ten, _, f in models:
        dong.append(f"| {ten} | `{f.name}` | `{ma_bam(f)}` |")
    dong += ["", "| Model | Tran | Trung vi | < 0,5 m | Xau nhat | So anh |",
             "| :--- | :--- | ---: | ---: | ---: | ---: |"]

    du_lieu = {t: doc_tran(t) for t in cac_tran}
    for t in cac_tran:
        print(f"{t}: {len(du_lieu[t][1])} anh co nhan")

    for ten, doan_ham, _ in models:
        gop = []
        for t in cac_tran:
            anh, nhan = du_lieu[t]
            t0 = time.perf_counter()
            kq = np.array([doan_ham(a)[:2] for a in anh])
            ms = (time.perf_counter() - t0) / len(anh) * 1000
            sai = sai_so_met(t, kq, nhan)
            gop.append(sai)
            dong.append(f"| {ten} | {t} {chi_so(sai)}")
            print(f"  {ten:22} {t}  trung vi {np.median(sai):.3f} m | "
                  f"<0,5m {(sai < NGUONG_M).mean():5.1%} | xau nhat {sai.max():.2f} m | {ms:.0f} ms/anh")
        if len(cac_tran) > 1:
            sai = np.concatenate(gop)
            dong.append(f"| {ten} | **gop** {chi_so(sai)}")
            print(f"  {ten:22} GOP   trung vi {np.median(sai):.3f} m | "
                  f"<0,5m {(sai < NGUONG_M).mean():5.1%} | xau nhat {sai.max():.2f} m")

    dong += ["", "> Random Forest cham o day la ban **chi hoc tran01-05**.",
             "> File `random_forest.joblib` dem nop da hoc ca 8 tran nen khong cham duoc."]
    RA.mkdir(exist_ok=True)
    ra_file.write_text("\n".join(dong) + "\n", encoding="utf-8")
    print(f"\nDa ghi {ra_file}")


if __name__ == "__main__":
    che_do = sys.argv[1] if len(sys.argv) > 1 else ""
    if che_do not in TAP:
        raise SystemExit(__doc__)
    main(che_do)
