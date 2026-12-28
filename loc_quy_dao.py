"""Loc quy dao VDV A: cat doan tai cho chuyen canh + loc toc do (Greedy va UCS).

Dung chung mot ham cho ca ba model (U-Net, CNN, Random Forest), theo HUONG_DAN_MUC_6.md:
    from loc_quy_dao import loc_quy_dao
    diem_loc, so_doan = loc_quy_dao(H, diem_px)

Tu kiem tra:  python loc_quy_dao.py
"""
import heapq

import numpy as np

from heatmap_bev import image_to_court

KHE_TOI_DA = 0.3        # giay: model doan moi 0.2s, cach > 0.3s la co khung bi bo -> cat doan
NGUONG_TOC_DO = 7.0     # m/s: nguong vat ly (xem bang phan vi muc 2 HUONG_DAN_MUC_6.md)
PHI_BO = 1.2            # chi phi bo 1 khung trong UCS (de khong bo oan diem that)
PHAT_VUOT = 100.0       # phat rat lon khi toc do vuot NGUONG_TOC_DO


def cat_doan(diem, khe_toi_da=KHE_TOI_DA):
    """Cat danh sach diem (x, y, tin_cay, giay) thanh cac doan lien tuc.

    Khong noi qua cho chuyen canh / replay hoac khoang khung bi TIN_CAY loai.
    """
    if not diem:
        return []
    doan, hien_tai = [], [diem[0]]
    for truoc, sau in zip(diem, diem[1:]):
        if sau[3] - truoc[3] > khe_toi_da:          # dung '>' khong dung '>='
            doan.append(hien_tai)
            hien_tai = []
        hien_tai.append(sau)
    doan.append(hien_tai)
    return doan


def loc_toc_do(doan_met, nguong=NGUONG_TOC_DO):
    """Ban don gian (Greedy): trong 1 doan lien tuc (x_met, y_met, tin_cay, giay),
    loai cac diem co toc do so voi diem giu gan nhat vuot nguong (m/s).
    """
    if len(doan_met) <= 1:
        return list(doan_met)
    giu = [doan_met[0]]
    for d in doan_met[1:]:
        truoc = giu[-1]
        thoi_gian = d[3] - truoc[3]
        if thoi_gian <= 0:
            continue
        quang_duong = float(np.hypot(d[0] - truoc[0], d[1] - truoc[1]))
        if quang_duong / thoi_gian <= nguong:
            giu.append(d)
    return giu


def loc_ucs(doan_met, nguong=NGUONG_TOC_DO, phi_bo=PHI_BO, phat=PHAT_VUOT, buoc_nhay_max=10):
    """Ban Search (Uniform Cost Search): tim duong di chi phi nho nhat qua ca doan.

    - State: chi so khung duoc giu gan nhat u in {-1, 0, ..., n-1, n}
      (-1 la bat dau chua giu diem nao; n la dich het doan).
    - Hanh dong: tu u nhay sang khung duoc giu tiep theo v > u
      (tuc bo (v - u - 1) khung o giua).
    - Chi phi canh u -> v:
        phi bo khung giua + 0.15 * khoang_cach_met + (1 - tin_cay[v]) + phat (neu > 7 m/s).
      Trong so 0.15 va phi_bo = 1.2 duoc can chinh de pha lao ra cuu cau roi giat ve
      hop le (<= 6.5 m/s) van re hon bo khung, trong khi diem nhay > 7 m/s chac chan bi bo.
    """
    n = len(doan_met)
    if n <= 1:
        return list(doan_met)

    pq = [(0.0, -1)]                # hang doi uu tien: (tong_chi_phi, state)
    chi_phi = {-1: 0.0}
    truoc = {}

    while pq:
        cost, u = heapq.heappop(pq)
        if cost > chi_phi.get(u, float("inf")):
            continue
        if u == n:
            break

        gioi_han = min(n, u + buoc_nhay_max + 1)
        cac_v = list(range(u + 1, gioi_han))
        if n not in cac_v:
            cac_v.append(n)

        for v in cac_v:
            if v == n:
                c_canh = (n - 1 - u) * phi_bo
            elif u == -1:
                c_canh = v * phi_bo + (1.0 - doan_met[v][2])
            else:
                thoi_gian = doan_met[v][3] - doan_met[u][3]
                if thoi_gian <= 0:
                    continue
                quang_duong = float(np.hypot(doan_met[v][0] - doan_met[u][0],
                                             doan_met[v][1] - doan_met[u][1]))
                vuot = phat if (quang_duong / thoi_gian) > nguong else 0.0
                c_canh = ((v - u - 1) * phi_bo + 0.15 * quang_duong
                          + (1.0 - doan_met[v][2]) + vuot)

            moi = cost + c_canh
            if moi < chi_phi.get(v, float("inf")):
                chi_phi[v] = moi
                truoc[v] = u
                heapq.heappush(pq, (moi, v))

    chi_so = []
    cur = truoc.get(n, -1)
    while cur >= 0:
        chi_so.append(cur)
        cur = truoc.get(cur, -1)
    chi_so.reverse()
    return [doan_met[i] for i in chi_so]


def loc_quy_dao(H, diem_px, dung_ucs=True, khe_toi_da=KHE_TOI_DA, nguong=NGUONG_TOC_DO):
    """Pipeline day du: cat doan -> doi sang met -> loc tung doan.

    diem_px: list (x_px, y_px, tin_cay, giay) da qua bo loc TIN_CAY.
    Tra ve (diem_loc_met, so_doan), moi phan tu la (x_met, y_met, tin_cay, giay).
    """
    cac_doan = cat_doan(diem_px, khe_toi_da=khe_toi_da)
    ham_loc = loc_ucs if dung_ucs else loc_toc_do
    diem_loc = []
    for doan in cac_doan:
        met = image_to_court(H, [d[:2] for d in doan])      # doi sang met TRUOC khi loc
        doan_met = [(float(m[0]), float(m[1]), d[2], d[3]) for m, d in zip(met, doan)]
        diem_loc.extend(ham_loc(doan_met, nguong=nguong))
    return diem_loc, len(cac_doan)


if __name__ == "__main__":
    # 1. Kiem tra cat_doan: 2 doan cach nhau 1.0s
    mau_px = [
        (100, 200, 0.9, 0.0), (105, 202, 0.9, 0.2), (110, 205, 0.9, 0.4),
        (300, 400, 0.9, 1.4), (305, 402, 0.9, 1.6),
    ]
    cac_doan = cat_doan(mau_px)
    assert len(cac_doan) == 2 and sum(len(d) for d in cac_doan) == len(mau_px)

    # 2. Diem nhay vo ly o giua (25 m/s) -> ca Greedy va UCS deu bo dung diem do
    doan_giua = [
        (3.0, 10.0, 0.9, 0.0),
        (3.2, 10.0, 0.9, 0.2),
        (8.2, 10.0, 0.6, 0.4),   # nhay 5m trong 0.2s = 25 m/s (outlier)
        (3.4, 10.0, 0.9, 0.6),
        (3.6, 10.0, 0.9, 0.8),
    ]
    assert len(loc_toc_do(doan_giua)) == 4
    assert len(loc_ucs(doan_giua)) == 4
    assert all(d[3] != 0.4 for d in loc_ucs(doan_giua))

    # 3. Diem dau doan bi sai -> UCS tu bo diem dau, giu tron 4 diem that sau do
    doan_dau = [
        (8.5, 10.0, 0.6, 0.0),   # outlier ngay khung dau
        (3.0, 10.0, 0.9, 0.2),
        (3.3, 10.0, 0.9, 0.4),
        (3.6, 10.0, 0.9, 0.6),
        (3.9, 10.0, 0.9, 0.8),
    ]
    kq_ucs = loc_ucs(doan_dau)
    assert len(kq_ucs) == 4 and kq_ucs[0][3] == 0.2

    # 4. Pha lao ra cuu cau roi giat ve (chu V, 6 m/s) -> UCS giu nguyen
    doan_v = [
        (3.0, 10.0, 0.9, 0.0),
        (4.2, 10.0, 0.5, 0.2),   # 6 m/s, do tin cay thap nhat van qua nguong 0.5
        (3.0, 10.0, 0.9, 0.4),   # 6 m/s quay lai
    ]
    assert len(loc_ucs(doan_v)) == 3

    print("OK: Tat ca cac test co ban cua loc_quy_dao.py deu dat.")
