# Model CNN

CNN hồi quy tọa độ chân VĐV A. Đầu vào 2 kênh như hai model kia (xám, ảnh hiệu);
model tự ghép thêm 2 kênh tọa độ x, y (CoordConv).

| File | Việc |
| :--- | :--- |
| `train_cnn.py` | Train trên Google Colab (có GPU) |
| `model_cnn.py` | Kiến trúc mạng |
| `predict_cnn.py` | Hàm `predict(anh) -> x, y, độ_tin_cậy` |
| `../model_da_train/cnn.pt` | Model đã train |

## Chạy video bằng CNN

Cài thư viện: `pip install -r requirements.txt`

Trong `chay_video.py`:

1. Thêm `str(GOC / "cnn")` vào danh sách `sys.path`:

       sys.path[:0] = [str(GOC / "xu_ly_anh"), str(GOC / "random_forest"), str(GOC / "cnn")]

2. Đổi dòng import model:

       from predict_cnn import predict

3. Chạy:

       python chay_video.py duong/dan/video.mp4

Kết quả nằm trong `ket_qua/`.

CNN hồi quy không tính độ tin cậy (luôn trả về 1.0), nên ngưỡng `TIN_CAY`
không loại được khung nào.

## Train lại

Chép `tran01.npz` … `tran08.npz` lên Google Drive, mở Colab, bật GPU, sửa `THU_MUC`
ở đầu `train_cnn.py` cho đúng thư mục rồi dán cả file vào một ô và chạy.
Model được lưu trong `THU_MUC` với tên `cnn_chan_toi_uu.pt`;
chép vào `model_da_train/` và đổi tên thành `cnn.pt`.

Train: `tran01`–`tran05` (dùng toàn bộ `tran05`). Val: `tran06`. Test: `tran07`, `tran08`.

## Kết quả trên val (`tran06`, 246 ảnh, chấm bằng `cham_diem.py`)

| Sai số trung vị | Sai số dưới 0,5 m | Xấu nhất |
| ---: | ---: | ---: |
| 0,135 m | 97,2 % | 1,04 m |
