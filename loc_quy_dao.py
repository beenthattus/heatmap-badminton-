"""Loc quy dao VDV A sau khi model doan tung khung hinh (Muc 6).

Tai sao can loc:
- Ca 3 model (U-Net, CNN, Random Forest) deu nhin tung khung rieng le, khong nho
  khung truoc A dung o dau. Thinh thoang model bam nham vao logo, bong do hoac khan gia
  voi do tin cay cao (>= 0.5), tao ra diem lech vai met (toc do > 20 m/s).
- Ngoai ra, khi VDV di ra ngoai vung thi dau (2 vung ngoai bien trai/phai hoac sau
  vach cuoi san), ben trong san trong rong nen ca 3 model de track lung tung (nhat la
  CNN luon tra do tin cay = 1.0). Ta ket hop 2 lop bao ve dung chung cho ca 3 model:
    Lop 1: co_vdv_trong_san()   - kiem tra anh hieu ben trong da giac nua san gan
    Lop 2: trong_vung_thi_dau() - kiem tra toa do du doan nam trong [0, 6.10] x [6.70, 13.40] m

Quy trinh (lam dung thu tu sau khi da loc can canh, ngoai san va TIN_CAY >= 0.5):
  1. cat_doan()   : cat tai khe thoi gian > 0.3s (can canh / ngoai san / khung bi bo)
  2. Doi sang met : image_to_court(H, ...) TRUOC khi loc (khong loc bang pixel)
  3. Loc tung doan:
     - loc_toc_do(): ban don gian (tham lam), loai diem co toc do > 7 m/s
     - loc_ucs()   : ban Search (Uniform Cost Search), tim quy dao tong chi phi nho nhat

Chay kiem tra nhanh:  python loc_quy_dao.py
"""
import heapq
import math

import cv2
import numpy as np

from heatmap_bev import image_to_court
from tim_san import L, W, project

# 5 khung/giay -> 2 khung lien tiep cach nhau 0.2s.
# Qua 0.3s chac chan o giua co khung bi bo (can canh, ngoai san, hoac do tin cay thap) -> cat doan.
KHE_TOI_DA = 0.3

# Can cu tu bang phan vi tren thu_2phut.mp4 (muc 2 HUONG_DAN_MUC_6.md):
# 95% cap khung <= 3.86 m/s, 99% nhay vot len 8.31 m/s; VDV bat lao toi da ~5-6 m/s.
NGUONG_TOC_DO = 7.0          # m/s

# Ranh gioi vung thi dau hop le cua VDV A (nua san gan camera, tinh bang met):
# bo 2 vung ngoai bien trai/phai (x < 0, x > 6.10) va ngoai vach luoi / vach cuoi gan.
X_MIN, X_MAX = 0.0, W        # 0.0 .. 6.10 m (bien ngoai cung san doi)
Y_MIN, Y_MAX = L / 2, L      # 6.70 .. 13.40 m (tu luoi den vach cuoi gan)

# Nguong phat hien con VDV trong vung thi dau tu anh hieu (tren anh cat 320x192):
# - Do tren 1.944 anh co A (8 tran): 99.5% co cum sang lon nhat >= 168 px; ke ca luc
#   A dung sat luoi bi cat mat than tren van dat ~90-180 px.
# - Khi VDV di ra ngoai bien san, anh hieu trong da giac san tut ve 0 px.
# - Chon 60 px (sau phep mo 5x5 xoa nhieu manh) de giu tron pha sat luoi ma chan sach san trong.
NGUONG_HIEU_VDV = 25 / 255
DIEN_TICH_VDV_TOI_THIEU = 60

# Tham so cho Uniform Cost Search (Buoc 4):
# - Giu 1 khung hop le (toc do <= 7 m/s trong 0.2s -> quang duong <= 1.4m, 1 - tin_cay <= 0.5)
#   co chi phi toi da ~1.9. Chon CHI_PHI_BO = 2.5 (> 1.9) de UCS khong bo oan khung chay
#   nhanh hop le, nhung van nho hon rat nhieu so voi PHAT_TOC_DO = 100 de luon loai diem nhay.
CHI_PHI_BO = 2.5
PHAT_TOC_DO = 100.0
BO_LIEN_TIEP_TOI_DA = 40     # chan so khung bo lien tiep trong 1 nhanh de UCS chay nhanh O(N)


# ----- Bao ve vung thi dau (dung chung cho ca 3 model) -----
def tao_mat_na_san(H, khung_cat, kich_thuoc=(192, 320)):
    """Tao mat na nhi phan (cao, rong) = 1 ben trong da giac nua san gan [0, W] x [L/2, L].

    Chi can tinh 1 lan cho moi video. Giup loai bo hoan toan 2 vung tam giac ngoai bien
    trai/phai khi kiem tra xem co VDV trong san hay khong.
    """
    cao, rong = kich_thuoc
    x0, y0, x1, y1 = khung_cat
    goc_met = [(X_MIN, Y_MIN), (X_MAX, Y_MIN), (X_MAX, Y_MAX), (X_MIN, Y_MAX)]
    p = project(H, goc_met)
    p[:, 0] = (p[:, 0] - x0) * rong / (x1 - x0)
    p[:, 1] = (p[:, 1] - y0) * cao / (y1 - y0)
    mask = np.zeros((cao, rong), np.uint8)
    cv2.fillConvexPoly(mask, np.round(p).astype(np.int32), 1)
    return mask


def co_vdv_trong_san(anh, mask_san, nguong_hieu=NGUONG_HIEU_VDV,
                     dien_tich_toi_thieu=DIEN_TICH_VDV_TOI_THIEU):
    """Kiem tra co VDV ben trong vung thi dau khong, dua vao kenh anh hieu (kenh 1).

    anh      : (192, 320, 2) gia tri 0-1 tu tien_xu_ly().
    mask_san : mat na nhi phan tu tao_mat_na_san().
    Tra ve True neu trong da giac san co cum chuyen dong du lon co nguoi, False neu san trong.
    """
    hieu = anh[:, :, 1]
    nhi_phan = ((hieu > nguong_hieu).astype(np.uint8) & mask_san) * 255
    # Phep mo 5x5: xoa nhieu manh (vach san rung, luoi, cau, chu watermark), chi giu khoi nguoi
    sach = cv2.morphologyEx(nhi_phan, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    so_cum, _, thong_ke, _ = cv2.connectedComponentsWithStats(sach)
    if so_cum <= 1:
        return False
    return int(thong_ke[1:, cv2.CC_STAT_AREA].max()) >= dien_tich_toi_thieu


def trong_vung_thi_dau(x_met, y_met):
    """True neu diem (x_met, y_met) nam trong nua san thi dau cua VDV A."""
    return (X_MIN <= x_met <= X_MAX) and (Y_MIN <= y_met <= Y_MAX)


# ----- Buoc 2: cat quy dao thanh tung doan lien tuc -----
def cat_doan(diem, khe_toi_da=KHE_TOI_DA):
    """Cat danh sach diem thanh cac doan lien tuc, khong noi qua cho chuyen canh.

    diem: list (x, y, tin_cay, giay) da sap theo thoi gian tang dan.
    Dung '>' (khong dung '>=') vi khoang cach binh thuong la 0.2s.
    """
    if not diem:
        return []
    doan, hien_tai = [], [diem[0]]
    for truoc, sau in zip(diem, diem[1:]):
        if sau[3] - truoc[3] > khe_toi_da:   # co khung bi bo o giua -> cat
            doan.append(hien_tai)
            hien_tai = []
        hien_tai.append(sau)
    doan.append(hien_tai)
    return doan


# ----- Buoc 3: bo loc toc do, ban don gian (tham lam) -----
def loc_toc_do(doan_met, nguong=NGUONG_TOC_DO):
    """Loc bang nguong toc do trong MOT doan lien tuc (tinh bang met).

    doan_met: list (x_met, y_met, giay) hoac (x_met, y_met, tin_cay, giay).
    Tra ve danh sach cac diem giu lai (giu nguyen dang tuple dau vao).
    """
    if not doan_met:
        return []
    giu = [doan_met[0]]
    for d in doan_met[1:]:
        truoc = giu[-1]
        quang_duong = math.hypot(d[0] - truoc[0], d[1] - truoc[1])
        thoi_gian = d[-1] - truoc[-1]
        if thoi_gian > 0 and quang_duong / thoi_gian <= nguong:
            giu.append(d)
        # vuot nguong -> bo diem nay, diem sau se so voi `truoc` cu
    return giu


# ----- Buoc 4: nang len bai toan Search bang Uniform Cost Search -----
def loc_ucs(doan_met, nguong=NGUONG_TOC_DO, chi_phi_bo=CHI_PHI_BO,
            phat_toc_do=PHAT_TOC_DO, bo_lien_tiep_toi_da=BO_LIEN_TIEP_TOI_DA):
    """Tim quy dao co tong chi phi nho nhat trong MOT doan bang Uniform Cost Search.

    doan_met: list (x_met, y_met, tin_cay, giay) — neu chi co 3 so (x, y, giay) thi
              mac dinh tin_cay = 1.0.

    Bai toan Search:
    - State     : (i, truoc)
                  i     = chi so khung sap xet (0..n), dich khi i == n
                  truoc = chi so khung duoc giu gan nhat (-1 neu chua giu khung nao)
    - Hanh dong :
        1. Giu khung i -> sang (i + 1, i):
           chi phi = quang_duong_met + (1 - tin_cay) + phat (neu toc do > nguong)
           (neu la diem dau tien duoc giu thi quang_duong = 0)
        2. Bo khung i  -> sang (i + 1, truoc):
           chi phi = chi_phi_bo (co dinh, de chuong trinh khong bo bua)
    - Uu diem so voi loc_toc_do (tham lam): xu ly duoc ca truong hop khung DAU TIEN
      cua doan bi doan sai (tham lam luon mac dinh giu khung 0).
    """
    n = len(doan_met)
    if n == 0:
        return []

    # Chuan hoa tam ve (x, y, tin_cay, giay) de tinh chi phi
    chuan = [(d[0], d[1], d[2], d[3]) if len(d) >= 4 else (d[0], d[1], 1.0, d[2])
             for d in doan_met]

    bat_dau = (0, -1)
    # Hang doi uu tien: (tong_chi_phi, i, truoc) — UCS luon lay state re nhat ra truoc
    hang_doi = [(0.0, 0, -1)]
    chi_phi_tot = {bat_dau: 0.0}
    vet = {}                # state -> (state_cha, da_giu_khung_nay)

    dich = None
    while hang_doi:
        g, i, truoc = heapq.heappop(hang_doi)
        if g > chi_phi_tot.get((i, truoc), math.inf):
            continue
        if i == n:          # lan dau cham dich -> chac chan la duong re nhat
            dich = (i, truoc)
            break

        x, y, tin_cay, giay = chuan[i]

        # Hanh dong 1: GIU khung i
        chi_phi_giu = 1.0 - tin_cay
        if truoc != -1:
            px, py, _, p_giay = chuan[truoc]
            quang_duong = math.hypot(x - px, y - py)
            thoi_gian = giay - p_giay
            toc_do = quang_duong / thoi_gian if thoi_gian > 0 else math.inf
            chi_phi_giu += quang_duong
            if toc_do > nguong:
                chi_phi_giu += phat_toc_do

        g_giu = g + chi_phi_giu
        sau_giu = (i + 1, i)
        if g_giu < chi_phi_tot.get(sau_giu, math.inf):
            chi_phi_tot[sau_giu] = g_giu
            vet[sau_giu] = ((i, truoc), True)
            heapq.heappush(hang_doi, (g_giu, i + 1, i))

        # Hanh dong 2: BO khung i (chan so khung bo lien tiep de giu toc do nhanh)
        so_da_bo = i - truoc - 1
        if so_da_bo < bo_lien_tiep_toi_da:
            g_bo = g + chi_phi_bo
            sau_bo = (i + 1, truoc)
            if g_bo < chi_phi_tot.get(sau_bo, math.inf):
                chi_phi_tot[sau_bo] = g_bo
                vet[sau_bo] = ((i, truoc), False)
                heapq.heappush(hang_doi, (g_bo, i + 1, truoc))

    # Truy vet tu dich nguoc ve bat_dau de lay danh sach chi so khung duoc giu
    giu_idx = []
    cur = dich
    while cur is not None and cur != bat_dau:
        cha, da_giu = vet[cur]
        if da_giu:
            giu_idx.append(cha[0])
        cur = cha
    giu_idx.reverse()
    return [doan_met[idx] for idx in giu_idx]


# ----- Ham tong cho chay_video.py va ca 3 model goi chung -----
def loc_quy_dao(diem_px, H, phuong_phap="ucs", khe_toi_da=KHE_TOI_DA,
                nguong=NGUONG_TOC_DO):
    """Doi sang met -> bo diem ngoai vung thi dau -> cat doan -> loc quy dao.

    diem_px     : list (x_px, y_px, tin_cay, giay) da qua bo loc TIN_CAY.
    H           : ma tran homography (met -> pixel) tu buoc tim goc san.
    phuong_phap : "ucs" (Buoc 4 - Uniform Cost Search) hoac "toc_do" (Buoc 3 - tham lam).

    Tra ve (diem_loc, thong_ke):
      diem_loc : list (x_met, y_met, tin_cay, giay) da loc sach diem ngoai san va diem vo ly.
      thong_ke : dict chua so doan, do dai cac doan, so diem bi loai.
    """
    if not diem_px:
        return [], {
            "tong_vao": 0, "so_ngoai_san": 0, "tong_ra": 0, "so_bo": 0,
            "so_doan": 0, "do_dai_max": 0, "do_dai_min": 0, "so_doan_1_diem": 0,
        }

    # Phai doi sang MET truoc khi loc, khong loc bang pixel
    met = image_to_court(H, [d[:2] for d in diem_px])
    trong_san = [
        (float(m[0]), float(m[1]), float(d[2]), float(d[3]))
        for m, d in zip(met, diem_px)
        if trong_vung_thi_dau(float(m[0]), float(m[1]))
    ]
    so_ngoai_san = len(diem_px) - len(trong_san)

    cac_doan = cat_doan(trong_san, khe_toi_da=khe_toi_da)
    diem_loc = []
    for doan_met in cac_doan:
        if phuong_phap == "ucs":
            diem_loc += loc_ucs(doan_met, nguong=nguong)
        elif phuong_phap == "toc_do":
            diem_loc += loc_toc_do(doan_met, nguong=nguong)
        else:
            raise ValueError(f"Phuong phap khong hop le: {phuong_phap!r} (chi nhan 'ucs' hoac 'toc_do')")

    do_dai = [len(d) for d in cac_doan]
    thong_ke = {
        "tong_vao": len(diem_px),
        "so_ngoai_san": so_ngoai_san,
        "tong_ra": len(diem_loc),
        "so_bo": len(trong_san) - len(diem_loc),
        "so_doan": len(cac_doan),
        "do_dai_max": max(do_dai) if do_dai else 0,
        "do_dai_min": min(do_dai) if do_dai else 0,
        "so_doan_1_diem": sum(1 for n in do_dai if n == 1),
    }
    return diem_loc, thong_ke


if __name__ == "__main__":
    # Tu kiem tra nhanh cac truong hop dien hinh cua vung thi dau va Buoc 2, 3, 4
    print("=== Kiem tra vung thi dau (trong_vung_thi_dau & co_vdv_trong_san) ===")
    assert trong_vung_thi_dau(3.05, 10.0)
    assert trong_vung_thi_dau(0.0, 6.70) and trong_vung_thi_dau(6.10, 13.40)
    assert not trong_vung_thi_dau(-0.23, 7.86)   # ngoai bien trai
    assert not trong_vung_thi_dau(6.35, 9.50)    # ngoai bien phai
    assert not trong_vung_thi_dau(3.0, 13.80)    # sau vach cuoi gan
    assert not trong_vung_thi_dau(3.0, 6.20)     # ben kia luoi

    mask_test = np.zeros((192, 320), np.uint8)
    mask_test[:, 60:260] = 1
    anh_ngoai = np.zeros((192, 320, 2), np.float32)
    anh_ngoai[50:120, 10:45, 1] = 0.8            # nguoi dung o vung ngoai bien trai
    assert not co_vdv_trong_san(anh_ngoai, mask_test)
    anh_trong = np.zeros((192, 320, 2), np.float32)
    anh_trong[80:110, 140:160, 1] = 0.8          # nguoi dung trong san (30x20 = 600 px)
    assert co_vdv_trong_san(anh_trong, mask_test)
    print("OK: phan biet dung VDV trong san vs ngoai 2 vung bien")

    print("\n=== Kiem tra cat_doan (Buoc 2) ===")
    mau = [
        (3.0, 10.0, 0.90, 0.0),
        (3.2, 10.1, 0.90, 0.2),
        (3.4, 10.2, 0.90, 0.4),
        # chuyen canh 1.0s -> phai cat o day, khong noi 0.4s voi 1.4s
        (1.0, 12.0, 0.85, 1.4),
        (1.2, 11.9, 0.85, 1.6),
    ]
    cac_doan = cat_doan(mau)
    assert len(cac_doan) == 2 and sum(len(d) for d in cac_doan) == len(mau)
    print(f"OK: {len(cac_doan)} doan, do dai {[len(d) for d in cac_doan]}")

    print("\n=== Kiem tra loc_toc_do vs loc_ucs: 3 khung bam nham logo TikTok ===")
    doan_logo = [
        (3.0, 10.0, 0.90, 0.0),
        (3.3, 10.1, 0.88, 0.2),
        (3.6, 10.2, 0.92, 0.4),
        (0.1, 13.3, 0.60, 0.6),   # logo TikTok -> ~23 m/s
        (0.1, 13.3, 0.62, 0.8),   # logo TikTok
        (0.1, 13.3, 0.61, 1.0),   # logo TikTok
        (3.9, 10.3, 0.91, 1.2),
        (4.1, 10.4, 0.89, 1.4),
    ]
    kq_td = loc_toc_do(doan_logo)
    kq_ucs = loc_ucs(doan_logo)
    assert len(kq_td) == 5 and len(kq_ucs) == 5
    assert [d[3] for d in kq_ucs] == [0.0, 0.2, 0.4, 1.2, 1.4]
    print(f"OK: ca loc_toc_do ({len(kq_td)}/8) va loc_ucs ({len(kq_ucs)}/8) deu bo dung 3 khung logo")

    print("\n=== Kiem tra diem manh cua UCS: khung DAU TIEN bi doan sai ===")
    doan_dau_sai = [
        (0.1, 13.3, 0.60, 0.0),   # khung 0 bi nham vao logo!
        (3.0, 10.0, 0.90, 0.2),
        (3.2, 10.1, 0.91, 0.4),
        (3.4, 10.2, 0.92, 0.6),
        (3.6, 10.3, 0.89, 0.8),
        (3.8, 10.4, 0.90, 1.0),
    ]
    kq_td2 = loc_toc_do(doan_dau_sai)
    kq_ucs2 = loc_ucs(doan_dau_sai)
    print(f"  loc_toc_do (tham lam): giu {len(kq_td2)}/6 khung (thoi diem: {[d[3] for d in kq_td2]})")
    print(f"  loc_ucs    (Search)  : giu {len(kq_ucs2)}/6 khung (thoi diem: {[d[3] for d in kq_ucs2]})")
    assert [d[3] for d in kq_ucs2] == [0.2, 0.4, 0.6, 0.8, 1.0]
    print("OK: UCS tu bo khung 0 bi sai va giu tron 5 khung dung phia sau!")
