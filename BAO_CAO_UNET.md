# Phần 4. Mô hình U-Net

*Người thực hiện: Trần Tuấn Tú. Bản nháp 28/12/2026 — chờ gộp vào báo cáo chung.*

## 4.1. Bài toán và cách đặt vấn đề

Đầu vào của mô hình là ảnh đã qua tiền xử lý chung của nhóm: ảnh **192 × 320 × 2**,
giá trị 0–1, trong đó kênh 0 là ảnh xám và kênh 1 là ảnh hiệu với sân trống. Đầu ra
cần có là toạ độ điểm chân của VĐV A trên ảnh này.

Cách trực tiếp nhất là để mạng trả về thẳng hai số `x, y`. Chúng tôi **không** chọn
cách đó. Khi mạng đoán sai, tín hiệu phản hồi duy nhất nó nhận được là một con số
"sai bao nhiêu pixel", không cho biết sai ở vị trí nào trên ảnh.

Thay vào đó mô hình được huấn luyện để sinh ra một **bản đồ nhiệt** (heatmap) kích
thước 96 × 160: mỗi pixel trả lời câu hỏi riêng *"chân VĐV A có ở đây không"*. Nhờ
vậy hàm mất mát phạt được từng vị trí cụ thể, và mạng biết hướng để điều chỉnh.

## 4.2. Nhãn huấn luyện: đốm Gaussian

Đáp án cho mỗi ảnh là một **đốm Gaussian** (σ = 2,5 pixel) đặt tại chân VĐV A, toạ độ
chia đôi cho khớp với độ phân giải đầu ra. Ảnh Null (cận cảnh, replay, không thấy A)
có đáp án là bản đồ toàn 0.

Lý do dùng đốm mờ thay vì một pixel sáng: bản đồ có 96 × 160 = 15.360 pixel. Nếu đáp
án chỉ gồm một pixel sáng, mô hình chỉ cần dự đoán toàn 0 là đã đúng trên 99,99% số
pixel, và sẽ hội tụ về nghiệm tầm thường đó. Đốm mờ cấp "điểm thưởng" cho dự đoán
gần đúng, tạo ra gradient có hướng để mô hình cải thiện dần.

Cùng lý do, hàm mất mát là **MSE có trọng số**: `w = 1 + 10 × đáp_án`, tức pixel càng
sáng trong đáp án thì sai số tại đó càng bị phạt nặng.

## 4.3. Kiến trúc

| Tầng | Kích thước | Số kênh |
| :--- | :--- | ---: |
| Đầu vào | 192 × 320 | 2 |
| Mã hoá 1 | 192 × 320 | 16 |
| Mã hoá 2 | 96 × 160 | 32 |
| Mã hoá 3 | 48 × 80 | 64 |
| Đáy | 24 × 40 | 128 |
| Giải mã 3 | 48 × 80 | 64 |
| Giải mã 2 | 96 × 160 | 32 |
| Đầu ra | 96 × 160 | 1 |

Mỗi khối gồm hai lớp tích chập 3 × 3, kèm BatchNorm và ReLU. Giảm kích thước bằng
max-pooling, tăng lại bằng tích chập chuyển vị. Tổng **473.569 trọng số**.

Nhánh đi xuống thu nhỏ ảnh để mỗi nơ-ron ở tầng sâu "nhìn" được vùng rộng trên ảnh
gốc — cần thiết để phân biệt người với nhiễu, nhưng làm mờ thông tin vị trí. Nhánh đi
lên khôi phục độ phân giải. **Đường nối tắt** (skip connection) nối thẳng tầng nông
sang tầng sâu, kết hợp thông tin vị trí chính xác của tầng nông với thông tin ngữ
nghĩa của tầng sâu. Mục 4.6 trình bày thí nghiệm đo tác dụng của đường nối tắt này.

Đầu ra **không** qua hàm sigmoid, để hàm MSE kéo giá trị tự do.

## 4.4. Trích xuất toạ độ từ bản đồ nhiệt

Hai bước: lấy `argmax` để tìm pixel sáng nhất, rồi tính **trung bình có trọng số**
trong ô vuông bán kính 4 quanh đỉnh, coi độ sáng là trọng số. Bước hai cho độ chính
xác dưới mức một pixel. Giá trị tại đỉnh được dùng làm **độ tin cậy**.

Chúng tôi đo sai số của riêng cặp hàm mã hoá/giải mã này (sinh đốm rồi trích ngược
lại, không liên quan mô hình) trên 500 nhãn ngẫu nhiên:

| Vị trí nhãn | Sai số trung vị |
| :--- | ---: |
| Cách mép ảnh > 20 px | 0,244 px |
| Cách mép ảnh < 5 px | 1,832 px |

Sai số ở sát mép là do đốm Gaussian bị cắt mất một phần, kéo lệch tâm vào trong.
Đây là mất mát thông tin thật, không khắc phục được bằng thuật toán. **0,264 px là
giới hạn trên của độ chính xác** mà bất kỳ mô hình nào dùng cách mã hoá này đạt được.

## 4.5. Huấn luyện

Dữ liệu chia **theo trận**, không trộn ngẫu nhiên: train 1.207 ảnh (tran01–05),
validation 246 ảnh (tran06), test 276 ảnh (tran07–08). Tập test chỉ mở một lần khi cả
ba nhóm mô hình đã chốt.

Tăng cường dữ liệu (augmentation) gồm ba phép, áp dụng ngẫu nhiên mỗi vòng:

1. **Lật ngang** — sân đối xứng trái phải. Nhãn lật theo.
2. **Dịch và phóng nhẹ** (±4%, tỉ lệ 0,95–1,05) — camera mỗi trận đặt khác nhau. Nhãn biến đổi theo.
3. **Đổi độ sáng** (±30) — **chỉ trên kênh 0**. Kênh 1 là hiệu số với sân trống, cộng
   thêm độ sáng vào đó sẽ làm sai ý nghĩa của kênh.

Tối ưu bằng Adam, tốc độ học 0,001 giảm dần theo cosine, lô 32 ảnh, 100 vòng. Sau mỗi
vòng mô hình được chấm trên tập validation **bằng mét** và chỉ lưu lại khi lập kỷ lục
mới, vì bản ở vòng cuối không nhất thiết là bản tốt nhất.

**Chấm điểm bằng mét, không bằng pixel.** Do phối cảnh, một pixel gần lưới ứng với
0,0248 m trong khi một pixel ở cuối sân gần chỉ ứng với 0,0193 m — chênh 28%. Chấm
bằng pixel sẽ đánh giá sai lệch có lợi cho các dự đoán ở gần lưới.

### Kiểm tra trước khi huấn luyện thật

Trước khi chạy trên toàn bộ dữ liệu, chúng tôi bắt mô hình **học thuộc đúng 20 ảnh**
(không augmentation, không validation). Mô hình đạt sai số trung vị 0,35 pixel sau 120
vòng — rất sát giới hạn lý thuyết 0,264 pixel ở mục 4.4, xác nhận toàn bộ đường ống
không có lỗi lập trình trước khi tốn thời gian huấn luyện thật.

Phép thử này cũng cho một quan sát đáng chú ý: trong 10 vòng đầu, hàm mất mát giảm 13
lần (0,366 → 0,028) nhưng sai số vị trí vẫn ở mức 45 pixel; đến vòng 20–40 hàm mất mát
tiếp tục giảm trong khi sai số vị trí **tăng** lên 75 pixel. Nguyên nhân là giai đoạn
đầu mô hình mới chỉ học được việc dự đoán nền tối, đủ để hạ hàm mất mát nhưng chưa
sinh ra đốm nào. **Hàm mất mát không phải thước đo mục tiêu; phải theo dõi song song
chỉ số thật.**

## 4.6. Kết quả

Đo trên tập validation (tran06, 246 ảnh, mô hình chưa từng thấy trận này):

| Mô hình | Số trọng số | Vòng tốt nhất | Sai số trung vị | Tỉ lệ sai < 0,5 m | Sai số lớn nhất |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Có đường nối tắt** | 473.569 | 48 | **0,0855 m** | **98,8%** | 2,02 m |
| Không có đường nối tắt | 427.489 | 28 | 0,0920 m | 98,4% | 1,92 m |

Hai lần huấn luyện giữ nguyên mọi tham số khác: cùng dữ liệu, 100 vòng, cùng tốc độ
học, cùng hạt giống ngẫu nhiên; chỉ thay đổi duy nhất đường nối tắt.

**Đường nối tắt giảm sai số 0,0065 m (7,1%)**, đổi lại tốn thêm 46.080 trọng số
(+10,8%).

Quan sát đáng chú ý hơn nằm ở đường học. Bản không có đường nối tắt đạt kết quả tốt
nhất ở vòng 28 rồi **không cải thiện thêm trong 72 vòng còn lại**; bản có đường nối
tắt tiếp tục tiến bộ đến vòng 48. Đường nối tắt không chỉ cho kết quả tốt hơn mà còn
duy trì được khả năng học của mô hình lâu hơn.

Thời gian suy luận: **37–57 ms mỗi ảnh trên CPU** (không GPU). Với video 10 phút xử lý
ở 5 khung/giây (3.000 khung), tổng thời gian khoảng 2 phút — đáp ứng yêu cầu chương
trình nộp chạy được trên máy không có GPU. Huấn luyện thực hiện trên GPU của Google
Colab (16 phút mỗi mô hình); suy luận hoàn toàn trên CPU.

## 4.7. Hạn chế

1. **Tập validation chỉ gồm một trận.** Kết quả 0,0855 m chưa đảm bảo mô hình tổng quát
   tốt sang điều kiện quay khác, đặc biệt là video camera cố định tự quay.
2. **Một số VĐV xuất hiện ở nhiều tập** (Axelsen, Popov), làm giảm tính độc lập giữa
   các tập.
3. **Chưa tách riêng chỉ số cho ảnh VĐV đang nhảy** như kế hoạch ban đầu, vì dữ liệu
   gán nhãn trên Roboflow chỉ có một lớp `point`, không có cờ đánh dấu ảnh nhảy.
4. **Toàn bộ dữ liệu huấn luyện là video truyền hình highlight.** Các ngưỡng và giả
   định hình học đều được điều chỉnh cho loại nguồn này.
5. Sai số lớn nhất còn ở mức 2,02 m, tức vẫn có những khung bị đoán lệch hẳn.

## 4.8. Liên hệ kiến thức môn học

- **Learning:** hồi quy bản đồ nhiệt, hàm mất mát có trọng số để xử lý mất cân bằng
  lớp, augmentation để chống học thuộc, chia tập theo trận để tránh rò rỉ dữ liệu,
  chọn mô hình theo tập validation.
- **AI Agent:** mô hình dự đoán độc lập từng khung là một *simple reflex agent*. Bước
  lọc quỹ đạo phía sau bổ sung lịch sử, đưa hệ thống lên mức *model-based agent*.
- **Xác suất:** bản đồ nhiệt đầu ra, sau chuẩn hoá, là một phân phối xác suất vị trí
  trên mặt sân; giá trị đỉnh được dùng làm độ tin cậy để quyết định giữ hay loại khung.
