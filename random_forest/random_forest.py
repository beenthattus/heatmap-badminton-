"""Model Random Forest: nhin anh da cat, doan vi tri chan VDV A.

Cai thu vien:  pip install scikit-learn
Train:         python random_forest/random_forest.py
Tao ra: model_da_train/random_forest.joblib   model da train
        du_lieu/kiem_tra/rf_val_test.jpg      24 anh val, test: do = nhan, xanh = model doan

Dung o noi khac:  from random_forest import predict

Y tuong: 1 cay quyet dinh hoi lien tiep cac cau kieu "cot 30 co sang hon 12 khong?"
roi dua ra vi tri. 1 cay de hoc vet, nen ta trong 200 cay, moi cay hoc tren mot phan
du lieu khac nhau, roi lay TRUNG BINH cau tra loi. Do la "rung ngau nhien".
"""
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

GOC = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(GOC / "xu_ly_anh"), str(GOC)]
from buoc2_tim_goc import RA_KT, ghi_anh
from buoc4_cat_san import CAO, RONG

FILE_MODEL = GOC / "model_da_train" / "random_forest.joblib"
NGUONG = 25 / 255           # anh hieu toi hon muc nay la nhieu, coi nhu bang 0
SO_CAY, MOI_LAN = 200, 10   # trong toi da 200 cay, cu them 10 cay thi do lai mot lan
TRAIN = ["tran01", "tran02", "tran03", "tran04", "tran05"]
VAL = ["tran06"]
TEST = ["tran07", "tran08"]


def rut_gon(hieu):
    """Anh hieu (192, 320), gia tri 0-1 -> 112 con so (goi la "dac trung").

    Chia anh thanh 64 dai doc va 48 dai ngang, lay do sang trung binh tung dai.
    Dai doc nao sang -> A dung o cot do -> doan x.  Dai ngang sang thap nhat -> chan -> doan y.
    Khong dua thang ca anh vao, vi 61.440 pixel la qua nhieu so voi khoang 1.700 anh.
    """
    # "Phep mo": xoa moi net sang manh hon 5 pixel. Chu watermark, logo net manh thi mat,
    # chan nguoi day hon nen con. Khong co dong nay thi tran07 bi chu watermark keo lech.
    hieu = cv2.morphologyEx(np.ascontiguousarray(hieu), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    d = np.where(hieu > NGUONG, hieu, 0)
    doc = d.reshape(CAO, 64, RONG // 64).mean(axis=(0, 2))
    ngang = d.reshape(48, CAO // 48, RONG).mean(axis=(1, 2))
    return np.concatenate([doc, ngang])


def doc_tran(ten):
    """Doc 1 tran, bo anh khac goc quay va anh Null. Tra ve (anh hieu 0-1, nhan, so mau ban dau)."""
    d = np.load(GOC / "du_lieu" / "cat" / f"{ten}.npz")
    print(ten, d["dung"].sum(), "mau")
    ok = d["dung"] & ~np.isnan(d["nhan"][:, 0])
    hieu, nhan = d["anh"][ok][:, :, :, 1].astype(np.float32) / 255, d["nhan"][ok]
    if ten == "tran05":                         # tran nay chup day gap doi, lay cach mot anh
        hieu, nhan = hieu[::2], nhan[::2]
    return hieu, nhan, int(d["dung"].sum())


def do_tin_cay(tung_cay):
    """Cac cay tra loi gan nhau -> chac chan (gan 1). Moi cay noi mot kieu -> gan 0."""
    do_tan = np.linalg.norm(tung_cay.std(axis=0), axis=-1)       # pixel
    return np.exp(-do_tan / 50)


_model = None


def predict(anh):
    """anh: (192, 320, 2), gia tri 0-1 -> (x, y, do_tin_cay). Giong het 2 model kia."""
    global _model
    if _model is None:                          # chi doc file model 1 lan
        _model = joblib.load(FILE_MODEL)
    dac_trung = rut_gon(anh[:, :, 1])
    if dac_trung.max() == 0:                    # anh hieu toi den: san trong, khong co ai
        return 0.0, 0.0, 0.0
    # check_input=False: khoi kiem tra lai dau vao 200 lan, nhanh hon ma ket qua y het
    dac_trung = dac_trung[None].astype(np.float32)
    tung_cay = np.array([cay.predict(dac_trung, check_input=False)[0] for cay in _model.estimators_])
    x, y = tung_cay.mean(axis=0)
    return float(x), float(y), float(do_tin_cay(tung_cay))


def tao_xy(cac_tran, lat=False):
    """Danh sach (anh hieu, nhan) cua cac tran -> bang dac trung X va bang nhan Y."""
    X, Y = [], []
    for hieu, nhan in cac_tran:
        X += [rut_gon(h) for h in hieu]
        Y.append(nhan)
        if lat:     # Them ban LAT NGANG de gap doi du lieu. Nhan cung lat: x moi = 320 - x.
            X += [rut_gon(h[:, ::-1]) for h in hieu]
            Y.append(np.stack([RONG - nhan[:, 0], nhan[:, 1]], axis=1))
    return np.array(X), np.concatenate(Y)


def tao_rung(so_cay):
    # random_state co dinh de chay lai ra dung ket qua cu.
    # warm_start: goi fit lan nua thi giu cay cu, chi trong them cay moi.
    return RandomForestRegressor(so_cay, min_samples_leaf=2, max_features=0.3,
                                 random_state=0, n_jobs=-1, warm_start=True)


def sai_so(model, X, Y):
    """Khoang cach trung binh giua cho model doan va nhan, pixel tren anh da cat 320 x 192."""
    return np.linalg.norm(model.predict(X) - Y, axis=1).mean()


def train(X, Y, X_val, Y_val):
    """Trong dan tung 10 cay, in loss va sai so val, giu so cay tot nhat tren val.

    Random Forest khong co epoch: no khong sua cay cu ma chi trong them cay moi.
    loss = trung binh binh phuong sai so tren tap train (px^2).
    """
    model = tao_rung(0)
    tot_nhat, so_cay_tot = np.inf, 0
    for so_cay in range(MOI_LAN, SO_CAY + 1, MOI_LAN):
        model.n_estimators = so_cay
        model.fit(X, Y)
        loss = ((model.predict(X) - Y) ** 2).mean()
        val = sai_so(model, X_val, Y_val)
        print(f"cay {so_cay:3d} | loss {loss:.2f} | sai so val {val:.2f} px")
        if val < tot_nhat:
            tot_nhat, so_cay_tot = val, so_cay
    model.estimators_ = model.estimators_[:so_cay_tot]
    model.n_estimators = so_cay_tot
    return model, tot_nhat


def main():
    doc = {ten: doc_tran(ten) for ten in TRAIN + VAL + TEST}
    du_lieu = {ten: (hieu, nhan) for ten, (hieu, nhan, _) in doc.items()}
    tap = {"train": TRAIN, "val": VAL, "test": TEST}
    print({ten: sum(doc[t][2] for t in cac_tran) for ten, cac_tran in tap.items()})
    for ten, cac_tran in tap.items():
        giu = sum(len(du_lieu[t][1]) for t in cac_tran)
        print(f"{ten} giu {giu} | bo {sum(doc[t][2] for t in cac_tran) - giu}")

    # 1. Hoc 5 tran train, chon so cay theo val, roi cham test. Val, test la tran CHUA HOC.
    model, val_tot_nhat = train(*tao_xy([du_lieu[t] for t in TRAIN], lat=True),
                                *tao_xy([du_lieu[t] for t in VAL]))
    print(f"Sai so VAL tot nhat: {val_tot_nhat:.2f} px ({model.n_estimators} cay)")
    print(f"Sai so TEST: {sai_so(model, *tao_xy([du_lieu[t] for t in TEST])):.2f} px")

    # Anh kiem tra bang mat: moi tran val, test 8 anh
    o = []
    for ten in VAL + TEST:
        hieu, nhan = du_lieu[ten]
        for i in np.linspace(0, len(hieu) - 1, 8).astype(int):
            x, y = model.predict(rut_gon(hieu[i])[None])[0]
            a = cv2.cvtColor(np.uint8(hieu[i] * 255), cv2.COLOR_GRAY2BGR)
            cv2.circle(a, np.round(nhan[i]).astype(int).tolist(), 4, (0, 0, 255), -1)
            cv2.circle(a, (round(x), round(y)), 6, (0, 255, 0), 2)
            cv2.putText(a, ten, (8, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            o.append(cv2.copyMakeBorder(a, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    ghi_anh(RA_KT / "rf_val_test.jpg", np.vstack([np.hstack(o[k:k + 6]) for k in range(0, 24, 6)]))

    # 2. Train ban cuoi bang ca 8 tran de dem di dung. Khong cham lai ban nay, vi no da hoc
    #    ca val va test, sai so se thap gia.
    model = tao_rung(model.n_estimators).fit(*tao_xy(list(du_lieu.values()), lat=True))
    model.n_jobs = 1
    FILE_MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model, FILE_MODEL, compress=3)
    print("Model da luu:", FILE_MODEL)
    print("Mo anh", RA_KT / "rf_val_test.jpg")


if __name__ == "__main__":
    main()
