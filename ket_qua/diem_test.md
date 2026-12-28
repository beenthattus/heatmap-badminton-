# Diem tren tap TEST: tran07, tran08

Chay luc 21:24 ngay 28/12/2026.

| Model | File | Ma bam |
| :--- | :--- | :--- |
| U-Net | `unet.pt` | `4057b861` |
| U-Net khong noi tat | `unet_khong_noi_tat.pt` | `18106ee2` |
| Random Forest | `random_forest_chi_5_tran.joblib` | `e89628a7` |
| CNN | `cnn.pt` | `e175f968` |

| Model | Tran | Trung vi | < 0,5 m | Xau nhat | So anh |
| :--- | :--- | ---: | ---: | ---: | ---: |
| U-Net | tran07 | 0.118 m | 76.5% | 3.02 m | 115 |
| U-Net | tran08 | 0.090 m | 98.1% | 1.59 m | 161 |
| U-Net | **gop** | 0.101 m | 89.1% | 3.02 m | 276 |
| U-Net khong noi tat | tran07 | 0.140 m | 67.0% | 5.32 m | 115 |
| U-Net khong noi tat | tran08 | 0.094 m | 97.5% | 1.43 m | 161 |
| U-Net khong noi tat | **gop** | 0.105 m | 84.8% | 5.32 m | 276 |
| Random Forest | tran07 | 0.382 m | 53.0% | 3.72 m | 115 |
| Random Forest | tran08 | 0.172 m | 93.8% | 2.93 m | 161 |
| Random Forest | **gop** | 0.223 m | 76.8% | 3.72 m | 276 |
| CNN | tran07 | 0.510 m | 48.7% | 4.19 m | 115 |
| CNN | tran08 | 0.175 m | 96.3% | 1.30 m | 161 |
| CNN | **gop** | 0.229 m | 76.4% | 4.19 m | 276 |

> Random Forest cham o day la ban **chi hoc tran01-05**.
> File `random_forest.joblib` dem nop da hoc ca 8 tran nen khong cham duoc.
