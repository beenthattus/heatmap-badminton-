# Dự án: Heatmap vùng hoạt động VĐV cầu lông

Cập nhật 20:10 ngày 23/12/2026. Bài cuối kì môn Introduction to AI, nhóm 5 sinh viên.

## 1. Cách làm việc với tôi

- Tôi là **Tú**: quản lý dự án, phụ trách **U-Net**. Phần xử lý ảnh do Nam Phong và Vũ làm, không làm thay họ. Tôi chưa quen Python, OpenCV, PyTorch.
- Trả lời bằng **tiếng Việt, dễ hiểu**, giải thích thuật ngữ khi dùng lần đầu.
- Mục tiêu là **học**: mỗi đoạn code phải kèm giải thích ngắn vì sao làm vậy. Tôi phải tự giải thích được với thầy.
- Làm **từng bước nhỏ**. Mỗi bước có cách kiểm tra bằng mắt hoặc bằng số, đạt rồi mới sang bước sau.
- Code đơn giản, ít file, không thêm tính năng tôi chưa yêu cầu.
- Không tự bịa kết quả. Chưa chạy thì nói chưa chạy.
- Mỗi khi gặp vấn đề hoặc ra quyết định, ghi thêm vào `NHAT_KY.md` theo mẫu: **Vấn đề → Các lựa chọn → Chọn gì, vì sao → Kết quả → Sai ở đâu, sửa thế nào → Bài học**.

## 2. Đề bài

- Đầu vào: video đánh đơn khoảng 10 phút, quay từ **phía sau sân** (truyền hình).
- Đầu ra: heatmap **2D nhìn từ trên xuống** của **VĐV A = người ở nửa sân gần camera**. Hai VĐV đổi sân thì vẫn tính người ở sân gần.
- Phải nộp: báo cáo ≤ 10 trang, GitHub (code + model đã train + hướng dẫn chạy), video demo < 2 phút.
- Thầy sẽ tự chạy trên **private data**. Lúc đầu nhóm ghi nhận private data có thể gồm cả video tự quay camera cố định; dữ liệu train hiện chỉ có truyền hình.
- Hạn: trước 0h ngày 30/12/2026. Nhóm nộp lúc **22h ngày 29/12**.
- Thầy không đòi accuracy cao; cần áp dụng kiến thức đã học và hiểu lối suy nghĩ.

### Ràng buộc

- Không dùng YOLO, thư viện pose có sẵn (MediaPipe...), pre-trained weights. Train từ đầu.
- Thầy chỉ cấm *một phần* trong ba thứ trên, **chưa rõ phần nào**. Trong lúc chờ hỏi lại, coi như cấm cả ba.
- Không train và không dùng Auto Label trên Roboflow, chỉ dùng để gán nhãn.
- Không có GPU rời, train trên Google Colab / Kaggle. Bản nộp phải chạy được trên máy **không có GPU**.

## 3. Ba nhóm, ba model

| Việc | Người làm |
| :--- | :--- |
| Quản lý dự án | Tú |
| Xử lý ảnh: tìm 4 góc sân, trừ nền, cắt nửa sân | Nam Phong, Vũ cùng làm |
| Model U-Net | Tú |
| Model CNN | Tùng, Vũ |
| Model Random Forest | Nam Phong, Thanh Phong |
| Phần còn lại sau khi model xong: chấm điểm, lọc quỹ đạo, heatmap, ghép chương trình, video | Vũ, Tùng, Thanh Phong |

Giữ đúng phân công này, không tự chia nhỏ hay thêm việc cho từng người.

Chỉ **model** được khác nhau. Dữ liệu, đầu vào và cách chấm điểm phải giống hệt.

## 4. Dữ liệu

Roboflow: workspace `tran-tuan-tu`, project `hahahaha-yhw60`, loại Object Detection, class **`point`**.

| Mã | Lô Roboflow | Nhận biết trong tên ảnh | Số ảnh | Tập |
| :--- | :--- | :--- | :---: | :--- |
| tran01 | Tus 1 | `Alwi Farhan (INA) vs Kunlavut` | 248 | Train |
| tran02 | TPhong 1 | `Denmark-Open-2025` | 221 | Train |
| tran03 | NPhong1 | `Shi Yu Qi (CHN) vs Kunlavut` | 247 | Train |
| tran04 | Tung 2 | `Kunlavut Vitidsarn (THA) vs Christo Popov` | 297 | Train |
| tran05 | Vu 1 | `videoplayback` | 491 | Train, lấy cách một ảnh |
| tran06 | Tung 1 | `Christo Popov (FRA) vs Jonatan Christie` | 246 | **Val** |
| tran07 | TPhong 2 | `Lee Zii Jia vs Viktor Axelsen` | 118 | **Test** |
| tran08 | NPhong2 | `Kento Momota vs Lee Chong Wei` | 163 | **Test** |

- Kích thước ảnh: 1280 × 720, riêng tran05 là **1920 × 1080**.
- Tên ảnh kết thúc bằng `_mp4-0029.jpg`; Roboflow có thể thêm đuôi khi xuất, nên nhận biết bằng chuỗi con như bảng trên.
- Tình trạng: 7 lô đã label 1.857/1.868 ảnh. **tran08 chưa label (163 ảnh)**. Chưa lô nào bấm Add to Dataset.
- **Chia theo trận, không trộn ngẫu nhiên.** Tập test chỉ mở một lần, khi cả ba nhóm đã chốt model.
- Một số VĐV xuất hiện ở nhiều tập (Axelsen, Popov). Đây là hạn chế cần nêu trong báo cáo.
- Cả 8 video đều là highlight. Cần thêm một trận đầy đủ > 10 phút để chạy thử chương trình.

### Ý nghĩa của nhãn

- Nhãn là một khung nhỏ, nhưng ta chỉ dùng **tâm khung** = điểm A đứng trên mặt sân: `x = (xmin+xmax)/2`, `y = (ymin+ymax)/2`.
- A đang nhảy: tâm khung nằm trên **mặt sân bên dưới**, không ở giày.
- Ảnh Null = cận cảnh, replay hoặc không thấy A.
- Khi xuất từ Roboflow: **tắt Resize, tắt Augmentation**, chọn CSV.

## 5. Quy trình (5.1–5.3 do Nam Phong và Vũ làm, tôi chỉ duyệt kết quả)

```
Ảnh/video → 4 góc sân → trừ nền → cắt nửa sân A → MODEL → điểm chân
          → đổi về ảnh gốc → đổi sang mét → lọc quỹ đạo → heatmap 2D
```

Ảnh dữ liệu và video lúc chạy thật phải đi qua **cùng một hàm tiền xử lý**.

### 5.1. Góc sân

- Lấy 4 góc **ngoài cùng** (biên đánh đôi): sân **6,10 × 13,40 m**. Biên đơn nằm bên trong, tại x = 0,46 và 5,64 m. Không nhầm với 5,18 m.
- Tọa độ sân (mét): x từ 0 (trái) đến 6,10 (phải); y từ 0 (vạch cuối **xa**) qua lưới 6,70 đến 13,40 (vạch cuối **gần**).
- Mỗi trận một bộ góc, dùng chung cho mọi ảnh, vì camera chính đứng yên. Kiểm tra bằng cách vẽ lên ảnh đầu, giữa, cuối trận.
- Góc sân **không phải thứ model học**. Chỉ dùng để cắt ảnh và đổi pixel sang mét.
- Homography chỉ đúng với điểm trên mặt sân, nên phải tìm chân.
- Lưu vào file `goc_san.json`, tọa độ theo kích thước ảnh gốc (số dưới đây là ví dụ):

```json
{"tran01": {"kich_thuoc": [1280, 720],
  "tren_trai": [415, 211], "tren_phai": [892, 211],
  "duoi_phai": [1060, 684], "duoi_trai": [244, 684]}}
```

### 5.2. Trừ nền

- Ảnh sân trống = trung vị từng pixel của khoảng 100 ảnh rải đều **cùng trận**. Khi làm dữ liệu, dùng luôn ảnh có nhãn trên Roboflow, bỏ ảnh Null.
- `hiệu = |ảnh hiện tại − ảnh sân trống|`.
- Camera xê dịch thì ảnh hiệu bị nhiễu.

### 5.3. Cắt nửa sân A (đề xuất, chưa thử trên ảnh thật)

- Chiếu vùng x từ −1,0 đến 7,1 m, y từ 6,7 đến 14,9 m lên ảnh, lấy khung bao.
- Cạnh trên nâng thêm khoảng một thân người ở vị trí lưới (~1,9 m theo tỉ lệ pixel/mét của đường lưới), để không cắt mất đầu A.
- Giới hạn trong ảnh, rồi đưa về **320 × 192**.
- Lưu lại vị trí cắt và tỉ lệ co để đổi điểm qua lại giữa ảnh cắt và ảnh gốc.
- Kiểm tra: vẽ nhãn mới lên 20 ảnh đã cắt, chấm phải nằm đúng chân A.

### 5.4. Sau model

- Lọc quỹ đạo: mỗi vị trí khả nghi là một state, chi phí = khoảng cách di chuyển + độ không chắc chắn, tìm đường rẻ nhất bằng Uniform Cost Search hoặc A*. Tốc độ vượt khoảng 7 m/s là đáng ngờ. Không nối qua chỗ chuyển cảnh.
- Heatmap: lề 1,5 m quanh sân, làm mờ sigma khoảng 0,3 m, in kèm tỉ lệ khung dùng được.
- Chạy video ở 5 khung/giây.

## 6. Giao diện chung và chấm điểm

```python
def predict(anh):
    # anh: ảnh đã cắt, shape (192, 320, 2), kênh 0 = xám, kênh 1 = ảnh hiệu, giá trị 0-1
    return x, y, do_tin_cay   # pixel trên ảnh đã cắt; do_tin_cay 0-1, gần 0 = không thấy A
```

- Thước đo: sai số trung vị (m), tỉ lệ sai < 0,5 m, hai chỉ số đó riêng cho ảnh nhảy, số trọng số, thời gian một ảnh.
- So model gốc trước, sau đó mới thêm lọc quỹ đạo giống nhau cho cả ba.

## 7. U-Net (phần của tôi)

- Vào: 2 × 192 × 320. Kênh 16 → 32 → 64 → 128, rồi lên 64 → 32. Ra: 1 × 96 × 160. Khoảng 0,5 triệu tham số.
- Đáp án: đốm Gaussian sigma 2–3 pixel tại chân A (tọa độ chia 2). Ảnh Null: bản đồ toàn 0.
- Loss: MSE, tăng trọng số quanh đốm sáng, vì nền chiếm gần hết ảnh nên model dễ đoán toàn 0.
- Lấy điểm: `argmax` rồi trung bình có trọng số quanh đỉnh, nhân 2. Độ tin cậy = giá trị đỉnh.
- Train: Adam, lr 0,001, batch 32, 50–100 epoch, giữ bản tốt nhất trên val.
- Augmentation: đổi sáng (chỉ kênh xám), lật ngang, dịch và phóng nhẹ (cả hai kênh **và** tọa độ).
- **Kiểm tra đầu tiên:** học thuộc 20 ảnh. Không được thì code có lỗi, chưa train tiếp.
- Thí nghiệm: có và không có đường nối tắt (skip connection).

## 8. Code đã có

| File | Việc | Đã kiểm tra tới đâu |
| :--- | :--- | :--- |
| `court_detect.py` | Tự tìm sân: lọc vạch trắng → Hough → thử ghép với bản vẽ sân → chấm điểm → tinh chỉnh | **Chỉ trên ảnh mô phỏng:** 57/60 đúng (< 10 cm); 3 ảnh mất vạch cuối sân gần thì báo không chắc. Chưa thử ảnh thật |
| `tim_san.py` | `python tim_san.py tran01.mp4` → `tran01_san.jpg` và `tran01_goc.json` | Chạy đúng trên một video mô phỏng |
| `heatmap_bev.py` | `draw_heatmap(diem_met)` vẽ heatmap; `image_to_court(H, diem_px)` đổi sang mét | Chạy đúng với điểm giả |

Cần thư viện `numpy`, `opencv-python`. Trong `court_detect.py`, `H` đổi **mét → pixel**; muốn pixel → mét thì dùng nghịch đảo. Vạch mờ thì thử giảm ngưỡng `22` (có ở hai chỗ).

Các file này thuộc phần của các bạn khác, tôi chuyển cho họ dùng. **Còn thiếu:** click 4 góc khi máy không chắc; tìm sân từ thư mục ảnh; gộp 8 trận thành `goc_san.json`.

## 9. Việc của tôi, theo thứ tự

1. [ ] Code U-Net, hàm tạo đốm Gaussian, hàm lấy điểm từ bản đồ. **Làm được ngay, không cần chờ dữ liệu chung.**
2. [ ] Học thuộc 20 ảnh của tran01. Trong lúc chưa có ảnh trừ nền, dùng ảnh gốc thu về 320 × 192, kênh 1 để toàn 0 (chỉ để kiểm tra code).
3. [ ] Hỏi thầy cấm cụ thể phần nào (24/12).
4. [ ] Duyệt ảnh kiểm tra của Nam Phong và Vũ: vạch sân trùng, sân trống sạch, chấm nhãn đúng chân A (24/12).
5. [ ] Nhận bộ dữ liệu chung (tối 24/12), train, thử có và không có skip connection, có bảng điểm trên val (26/12).
6. [ ] Đóng gói model thành hàm `predict` ở mục 6, gửi nhóm ghép chương trình.
7. [ ] Gộp báo cáo, nộp bài (29/12).

**Bắt đầu từ việc 1.** Hỏi tôi thư mục ảnh và file CSV đang nằm ở đâu.

## 10. Quyết định đã có, dùng cho báo cáo

| Quyết định | Vì sao |
| :--- | :--- |
| Dự đoán điểm, không dự đoán khung hay segment | Heatmap chỉ cần vị trí đứng; gán nhãn nhanh hơn |
| Label dưới đất khi A nhảy | Homography chỉ đúng trên mặt sân; label vào giày làm vị trí bị đẩy ra xa |
| Map sang 6,10 m thay vì 5,18 m | Bản kế hoạch đầu nhầm biên đơn với biên đôi |
| Trừ nền bằng trung vị thay vì MOG2 | MOG2 cần khung liên tiếp; trung vị dùng được với ảnh rời |
| Chia theo trận | Ảnh cùng trận quá giống nhau, trộn vào sẽ làm điểm cao giả |
| Click góc trước, tự nhận diện sau | Các bước sau đều cần góc sân; tự nhận diện là điểm cộng |
| Bầu chọn trên nhiều khung khi tìm sân | Khung đầu có thể là intro hoặc cận cảnh |

Liên hệ môn học: AI Agent (đoán từng ảnh = simple reflex; thêm lịch sử = model-based), Search (lọc quỹ đạo), Xác suất (heatmap chuẩn hóa là phân phối vị trí; marginal trái/phải), Learning (Random Forest, CNN, loss, augmentation).
