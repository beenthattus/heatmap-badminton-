# Diem tren tap VAL: tran06

Chay luc 10:20 ngay 28/12/2026.

| Model | File | Ma bam |
| :--- | :--- | :--- |
| U-Net | `unet.pt` | `4057b861` |
| U-Net khong noi tat | `unet_khong_noi_tat.pt` | `18106ee2` |
| Random Forest | `random_forest_chi_5_tran.joblib` | `e89628a7` |
| CNN | `cnn.pt` | `e175f968` |

| Model | Tran | Trung vi | < 0,5 m | Xau nhat | So anh |
| :--- | :--- | ---: | ---: | ---: | ---: |
| U-Net | tran06 | 0.085 m | 98.8% | 2.02 m | 246 |
| U-Net khong noi tat | tran06 | 0.092 m | 98.4% | 1.92 m | 246 |
| Random Forest | tran06 | 0.179 m | 88.2% | 2.47 m | 246 |
| CNN | tran06 | 0.133 m | 96.3% | 1.20 m | 246 |

> Random Forest cham o day la ban **chi hoc tran01-05**.
> File `random_forest.joblib` dem nop da hoc ca 8 tran nen khong cham duoc.
