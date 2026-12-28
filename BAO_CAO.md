# Heatmap vùng hoạt động của vận động viên cầu lông

*Báo cáo cuối kì môn Introduction to AI · 28/12/2026*
*Nhóm thực hiện: Trần Tuấn Tú, Nam Phong, Thanh Phong, Tùng, Vũ*

> **Ghi chú nội bộ — không in vào bản nộp.**
>
> File này gộp từ `Bao cao Heatmap.docx` (28/12, 21h), đã sửa lỗi số liệu, thêm mục 5.2
> (kết quả tập test) và mục 6.4 (chạy thử video thật). Hình ảnh vẫn nằm trong bản Word.
>
> **Độ dài: ước khoảng 12,5 trang, giới hạn là 10 — cần cắt khoảng 1.000 từ.**
> Mục dài nhất: 4.3 U-Net 784 từ (đã cắt từ 919), 4.1 Random Forest 703, 4.2 CNN 537.
> Mục 4 chiếm 40% báo cáo nên chỗ cắt phải nằm ở đó.

---

**Tóm tắt.** Nhóm em xây dựng chương trình nhận một video cầu lông đánh đơn và trả về
heatmap nhìn từ trên xuống, cho biết vận động viên (VĐV) ở nửa sân gần camera hay đứng
ở đâu. Bước cốt lõi là tìm điểm chân của VĐV trên từng khung hình, được giải bằng ba mô
hình trên cùng dữ liệu, cùng tiền xử lý và cùng thước đo. Trên hai trận chưa từng thấy,
sai số trung vị là 0,223 m với Random Forest, 0,229 m với CNN và **0,101 m với U-Net**.
Cả ba mô hình đều được huấn luyện từ đầu và chạy được trên máy không có GPU.

---

# 1. Đặt vấn đề

## 1.1. Bài toán

Biết một VĐV hay đứng ở đâu giúp huấn luyện viên thấy được vùng sân bị bỏ trống và thói
quen di chuyển. Bài toán của nhóm là tự động hoá việc đó từ video truyền hình.

- **Đầu vào:** video đánh đơn khoảng 10 phút, quay từ phía sau sân.
- **Đầu ra:** heatmap 2D nhìn từ trên xuống của VĐV A, là người ở nửa sân gần camera.
  Khi hai bên đổi sân, A vẫn là người ở nửa sân gần.
- **Ràng buộc:** không dùng YOLO, thư viện nhận diện tư thế hay trọng số huấn luyện sẵn;
  bản nộp phải chạy được trên CPU.

Nhóm em chỉ dự đoán **một điểm**, là vị trí chân A trên mặt sân, thay vì khung bao hay
đường viền cơ thể. Heatmap chỉ cần vị trí đứng, và phép đổi từ pixel sang mét chỉ đúng
với những điểm nằm trên mặt sân.

## 1.2. Quy trình

Với mỗi khung hình, chương trình tìm bốn góc sân, trừ nền, cắt nửa sân gần rồi đưa cho
mô hình tìm chân A (Hình 1). Vị trí tìm được đổi sang mét và đưa vào một danh sách. Hết
video, các vị trí được chấm lên sơ đồ sân rồi làm mờ: chỗ nào đậm là chỗ A hay đứng.
Video 10 phút cho tối đa khoảng 3.000 vị trí, vì chương trình xét 5 khung mỗi giây.

*Hình 1. Quy trình xử lý từ video đến heatmap.*

## 1.3. Vì sao làm ba mô hình

Nhóm em giải cùng một bài toán bằng ba mô hình: **Random Forest** (con người chọn đặc
trưng), **CNN** (máy tự học đặc trưng rồi trả về toạ độ) và **U-Net** (máy chấm điểm
từng vị trí trên ảnh). Báo cáo trình bày theo thứ tự này vì nhóm em dự đoán độ chính xác
sẽ tăng dần. Dữ liệu, cách xử lý ảnh và cách chấm điểm giữ giống nhau, để chênh lệch kết
quả nói lên sự khác nhau của bản thân mô hình.

Cả ba viết theo cùng một khuôn: nhận ảnh đã cắt, trả về `x`, `y` và độ tin cậy từ 0 đến
1. Nhờ vậy có thể thay mô hình này bằng mô hình kia mà không phải sửa phần còn lại của
chương trình. Khi chạy, người dùng chọn mô hình ngay lúc khởi động.

---

# 2. Dữ liệu

## 2.1. Nguồn và cách gán nhãn

Nhóm em cắt 2.021 ảnh từ 8 video highlight trận đơn và tự gán nhãn trên Roboflow, được
1.960 nhãn. Roboflow chỉ dùng để gán nhãn, không dùng để huấn luyện hay gán nhãn tự động.

Mỗi ảnh có một nhãn là điểm A đứng trên mặt sân. Khi A đang nhảy, nhãn đặt ở **mặt sân
bên dưới**, không đặt ở giày. Đặt ở giày thì khi đổi sang mét, vị trí của A sẽ bị đẩy ra
xa camera so với thực tế.

## 2.2. Chia tập theo trận

Roboflow chia ngẫu nhiên 70/20/10 nên ảnh của cùng một trận nằm ở cả tập train lẫn test.
Ảnh trong một trận rất giống nhau, vì vậy điểm số sẽ cao giả. Nhóm em gộp lại toàn bộ
rồi chia **theo trận**:

| Tập | Trận | Số ảnh | Ảnh dùng được |
| :--- | :--- | ---: | ---: |
| Train | tran01 đến tran05 | 1.496 | 1.207 |
| Val | tran06 (Christo Popov – Jonatan Christie) | 246 | 246 |
| Test | tran07 (Lee Zii Jia – Viktor Axelsen), tran08 (Kento Momota – Lee Chong Wei) | 279 | 276 |

Ba loại ảnh bị bỏ ra:

- **16 ảnh sai khung:** 10 ảnh quay từ góc khác, 6 ảnh có nhãn nằm ngoài vùng cắt.
- **61 ảnh không có nhãn** (60 ảnh ở tran05): xem lại thì đều thấy rõ A, nên không thể
  dùng làm mẫu "không có ai".
- **Một nửa tran05:** chỉ lấy cách một ảnh, để mô hình không thiên về trận có nhiều ảnh
  nhất.

Trên cả tập train và val, A đứng nhiều nhất quanh giữa nửa sân, cách lưới khoảng 3,5 m
(Hình 4). Vì vậy, chỉ cần luôn đoán vị trí trung bình của tập train thì sai số trung vị
trên val cũng chỉ là **0,941 m**. Đây là mốc tối thiểu mà mọi mô hình phải vượt xa.

---

# 3. Tiền xử lý ảnh

Phần này trình bày ba bước đầu của Hình 1. Ảnh dùng để huấn luyện và khung hình lúc chạy
thật đi qua **cùng một hàm tiền xử lý**. Nếu hai bên khác nhau, mô hình vẫn chạy và không
báo lỗi, nhưng đoán sai.

## 3.1. Tìm bốn góc sân

Sân cầu lông có kích thước chuẩn 6,10 × 13,40 m. Biết bốn góc sân trên ảnh thì tính được
phép chiếu phối cảnh (homography) để đổi qua lại giữa pixel và mét. Chương trình tự tìm
bốn góc qua bốn bước:

1. Lọc các nét trắng và mảnh bằng phép top-hat, rồi dùng biến đổi Hough để tìm đoạn thẳng.
2. Ghép hai đường ngang với hai đường dọc thành tứ giác, rồi thử xem tứ giác đó ứng với
   cặp vạch nào trên sân thật.
3. Chấm điểm mỗi giả thuyết bằng tỉ lệ vạch sân lý thuyết nằm trùng vạch trắng trong ảnh.
   Lấy 15 giả thuyết tốt nhất, tinh chỉnh, và chỉ nhận kết quả đạt từ 0,85.
4. Bỏ phiếu trên 40 khung rải đều trong video, vì một khung bất kì có thể là cận cảnh
   hoặc phát lại.

Cách này tìm được sân ở cả 8 trận. Riêng tran08 lúc đầu bị ghép nhầm vào khán đài mà vẫn
được 40/40 phiếu, vì khán đài cũng đứng yên. Nhóm em sửa bằng cách buộc vạch cuối sân gần
phải nằm ở nửa dưới ảnh. Điểm khớp còn được dùng để bỏ cận cảnh và cảnh phát lại: khung
nào khớp dưới 0,7 thì bị loại. Trong một video thử, khung đúng góc quay khớp từ 0,97,
khung khác cao nhất chỉ 0,40.

## 3.2. Trừ nền

Nhóm em lấy khoảng 100 khung của cùng một trận và tính **trung vị tại từng pixel**. Người
chỉ đi ngang qua mỗi điểm trong ít khung, nên trung vị cho ra ảnh sân trống. Ví dụ, với
dãy 90, 91, 90, 230, 89 thì trung vị là 90, đúng màu mặt sân, còn trung bình là 118. Nhóm
em không dùng MOG2 vì thuật toán này cần các khung liên tiếp, trong khi dữ liệu là ảnh rời.

Vì camera đứng yên, nhóm em dùng luôn ảnh sân trống ở trên làm nền cố định, rồi lấy trị
tuyệt đối của hiệu giữa từng khung và ảnh nền. Ví dụ, nền là 90: pixel có người là 230 thì
hiệu là 140 (sáng), pixel trống là 91 thì hiệu là 1 (gần như đen). Phép trừ làm riêng trên
ba kênh màu rồi lấy kênh chênh nhiều nhất, vì áo và sân có thể khác màu mà cùng độ sáng.
Ảnh hiệu vẫn còn bóng dưới chân, chữ watermark và logo, nên vẫn cần mô hình để tìm đúng
chân A.

## 3.3. Cắt nửa sân gần

Ảnh được cắt sát từ lưới đến vạch cuối gần rồi đưa về 320 × 192 pixel, 2 kênh: kênh 0 là
ảnh xám, kênh 1 là ảnh hiệu. Cắt sát như vậy loại được phần lớn đối thủ, khán giả và biển
quảng cáo. Đổi lại, A có thể bị mất phần thân trên khi đứng sát lưới, nhưng vì mô hình chỉ
cần tìm chân, mà điểm chân của A trong sân luôn nằm trong vùng cắt.

---

# 4. Mô hình

Cả ba mô hình nhận cùng một ảnh đã cắt, 320 × 192 pixel, hai kênh. Kênh 0 là ảnh xám.
Kênh 1 là ảnh hiệu: chỗ nào có người thì sáng, sân trống thì tối. Ba mô hình khác nhau ở
cách tìm bàn chân trong ảnh đó.

## 4.1. Random Forest

*Thực hiện: Nam Phong, Thanh Phong*

**Ý tưởng.** Từ một ảnh đã cắt, mô hình phải đoán toạ độ `x`, `y` của chân A. Một cây
quyết định làm việc này giống như chơi trò đoán đồ vật: hỏi liên tiếp vài câu có hoặc
không, rồi đưa ra đáp án. Nhưng một cây rất dễ học vẹt, nhớ ảnh đã thấy mà đoán sai ảnh
lạ. Vì vậy nhóm em dùng 200 cây, mỗi cây học trên một phần dữ liệu khác nhau, rồi lấy
trung bình để các sai lệch bù trừ cho nhau. Hình 2 tóm tắt bốn bước đi từ ảnh đến toạ độ.

*Hình 2. Sơ đồ cấu trúc mô hình Random Forest.*

**Bước 1, làm sạch ảnh.** Nhóm em chỉ dùng ảnh hiệu, vì ở đó người nổi sáng trên nền tối.
Phép mở 5 × 5 xoá các nét mảnh như chữ watermark, sau đó những giá trị dưới 25/255 được
đưa về 0 để bỏ nhiễu.

**Bước 2, rút còn 112 số.** Ảnh vẫn còn 61.440 pixel, quá nhiều so với 1.207 ảnh huấn
luyện. Vì vậy nhóm em chia ảnh thành 64 dải dọc và 48 dải ngang, mỗi dải lấy độ sáng
trung bình. Dải dọc sáng cho biết `x`, dải ngang sáng thấp nhất là chân, cho biết `y`.
Nhóm em chọn cách này sau khi so sánh năm cách (Hình 3). Ảnh xám tệ nhất, có thể vì cây
học theo màu sân và màu áo của từng trận. Cách gộp chỉ tốt hơn 0,014 m mà cần gần gấp 10
lần số đặc trưng.

**Bước 3, hỏi 200 cây.** Ở mỗi nút, cây so một trong 112 số với một ngưỡng rồi rẽ nhánh.
Đến lá thì có đáp án: vị trí chân trung bình của các mẫu huấn luyện đã rơi vào lá đó. Mỗi
nút chỉ được chọn trong 30% đặc trưng ngẫu nhiên để các cây không giống nhau.

**Bước 4, lấy trung bình.** Toạ độ cuối cùng là trung bình của 200 đáp án. Các cây đoán
càng gần nhau thì độ tin cậy càng gần 1.

**Huấn luyện.** Câu hỏi ở mỗi nút không do người đặt mà do máy tự tìm từ dữ liệu. Nhóm em
dùng `RandomForestRegressor` của scikit-learn, học trên 1.207 ảnh của 5 trận train và nhân
đôi bằng lật ngang. Mỗi lá phải có ít nhất 2 mẫu để cây không nhớ riêng từng ảnh. Để chọn
số cây, cứ thêm 10 cây nhóm em lại đo trên tập val. Từ 100 cây (9,52 pixel) đến 200 cây
(9,40 pixel), sai số gần như không giảm nữa, nên nhóm em dừng ở 200.

**Kết quả.** Trên tran06, trận không có trong tập train, sai số trung vị là **0,179 m**,
tốt hơn khoảng 5 lần so với việc luôn đoán vị trí trung bình (0,941 m). Sau đó nhóm em
huấn luyện thêm một bản đem nộp trên cả 8 trận, vì càng nhiều dữ liệu thì càng dễ chạy
tốt trên video lạ.

| Bản Random Forest, đo trên tran06 | Trung vị (m) | Sai < 0,5 m | Xấu nhất (m) |
| :--- | ---: | ---: | ---: |
| Học cả 8 trận (bản đem nộp) | 0,073 | 96,3% | 0,97 |
| **Chỉ học 5 trận train** | **0,179** | **88,2%** | **2,47** |

Bản đem nộp có điểm đẹp hơn hẳn, nhưng đó là vì **nó đã thấy trước tran06**. Điểm này
không nói lên khả năng đoán ảnh lạ, nên mục 5 chỉ dùng bản học 5 trận.

**Kiểm tra lại trên từng trận.** Chỉ đo trên một trận thì chưa chắc, nên nhóm em lần lượt
giấu từng trận và học 7 trận còn lại. Trên 1.729 ảnh, sai số trung vị là 0,188 m, gần với
0,179 m ở trên. Cách này cũng làm lộ một lỗi: lúc đầu, **tran07 sai tới 1,017 m** vì chữ
watermark sáng lên trong ảnh hiệu và kéo lệch các dải. Đó là lý do nhóm em thêm phép mở ở
Bước 1. Nhờ vậy sai số của tran07 giảm còn 0,362 m, dù vẫn kém các trận khác. Vì cách lọc
này được chọn sau khi đã nhìn điểm của tran07, con số 0,188 m có thể hơi đẹp hơn thực tế.

## 4.2. CNN

*Thực hiện: Tùng, Vũ*

**Ý tưởng.** CNN giống như cầm kính lúp 3 × 3 pixel soi khắp ảnh. Lớp đầu chỉ thấy đường
viền và cạnh, các lớp sau ghép dần thành hình dạng, rồi thành chân vận động viên. Nhóm em
không phải mô tả chân trông thế nào, mạng tự học điều đó từ ảnh đã gán nhãn (Hình 4).

*Hình 4. Sơ đồ cấu trúc mô hình CNN.*

**Vì sao chọn CNN.** Ảnh đầu vào 320 × 192 pixel, 2 kênh, tức 122.880 giá trị. Nếu nối hết
vào một mạng nơ-ron thường với 128 nơ-ron, riêng lớp đầu đã tốn khoảng 15,7 triệu trọng
số, quá nhiều so với 1.207 ảnh huấn luyện. CNN dùng lại cùng một bộ lọc ở mọi chỗ trên
ảnh, nên lớp đầu chỉ cần 1.152 trọng số.

**Cấu trúc.** Do CNN thông thường chưa trực tiếp biểu diễn thông tin vị trí tuyệt đối,
nhóm em bổ sung hai kênh toạ độ X và Y bằng phương pháp CoordConv, để mỗi điểm ảnh biết
mình nằm ở đâu trong hình. Như vậy đầu vào gồm bốn kênh: ảnh xám, ảnh hiệu và hai kênh
toạ độ.

Dữ liệu lần lượt đi qua năm khối tích chập, mỗi khối gồm Conv2D 3 × 3 (quét ảnh tìm đặc
trưng), BatchNorm (giữ dữ liệu trung gian ổn định), ReLU (học được đặc trưng phi tuyến) và
MaxPool (giảm kích thước, giữ đặc trưng nổi bật). Sau năm khối, đặc trưng có kích thước
160 × 6 × 10, tương ứng 9.600 giá trị.

Các giá trị này mới là đặc trưng, chưa phải toạ độ chân, nên được đưa qua hai lớp Fully
Connected: lớp thứ nhất 128 nơ-ron, lớp ra 2 nơ-ron cho `x` và `y`. Toàn mô hình có
**1.599.938 tham số**, trong đó khoảng **77% tập trung ở hai lớp Fully Connected**, chủ
yếu do lớp đầu phải nối 9.600 đặc trưng với 128 nơ-ron. Phần này có nguy cơ học vẹt cao
nên nhóm em dùng Dropout và tăng cường dữ liệu để hạn chế. Mục 5 cho thấy biện pháp đó
**chưa đủ**.

**Huấn luyện.** Tối đa 120 epoch bằng AdamW, batch 32, learning rate đầu 0,001 giảm dần
theo Cosine Annealing. Hàm mất mát Smooth L1 giúp mô hình ổn định khi sai số quá tệ, kết
hợp Weight Decay và Exponential Moving Average (EMA). Quá trình dừng sớm nếu kết quả trên
tập val không cải thiện sau 25 epoch liên tiếp.

**Kết quả.** Lần đầu, mạng học hết ảnh của tran05. Trận này chiếm khoảng 30% tập train nên
mạng dễ quen riêng với nó. Lần hai, nhóm em chỉ lấy cách một ảnh của tran05, như đã nêu ở
mục 2.2.

| Lần huấn luyện, đo trên tran06 | Số ảnh train | Trung vị (m) | Sai < 0,5 m | Xấu nhất (m) |
| :--- | ---: | ---: | ---: | ---: |
| Lần đầu, dùng hết tran05 | 1.422 | 0,135 | 97,2% | 1,04 |
| **Lần hai, bản được chọn** | **1.207** | **0,133** | **96,3%** | **1,20** |

Số ảnh giảm khoảng 15% mà sai số trung vị chỉ đổi 0,002 m. Nhóm em chọn bản thứ hai để
không phụ thuộc vào tran05 và để dùng đúng bộ dữ liệu chung của cả ba mô hình.

## 4.3. U-Net

*Thực hiện: Trần Tuấn Tú*

**Hai thứ dễ nhầm.** "Bản đồ nhiệt" ở mục này **không phải** heatmap mà đề bài yêu cầu.
Heatmap là kết quả cuối cùng, vẽ từ các vị trí gom suốt cả video trên sơ đồ sân. Bản đồ
nhiệt là bước trung gian riêng của U-Net, 96 × 160 pixel, vẽ cho **một** khung hình để tìm
chân; lấy xong toạ độ thì bỏ đi như tờ nháp.

**Vì sao không đoán thẳng `x` và `y`.** Cách đơn giản nhất là bắt mạng trả về hai số, như
CNN. Khi đó mỗi ảnh chỉ cho mạng hai độ lệch để sửa sai, và không độ lệch nào chỉ ra vùng
ảnh đã gây nhầm. Vì vậy nhóm em cho mạng vẽ ra một ảnh 96 × 160, mỗi pixel tự trả lời câu
hỏi "chân A có ở đây không". Mạng nhận được **15.360 con số** thay vì 2, cho biết pixel nào
sáng thừa, pixel nào tối thiếu.

**Đáp án lúc huấn luyện.** Đáp án của mỗi ảnh là một đốm Gaussian (σ = 2,5 pixel), sáng
nhất ở chân A rồi nhạt dần. Nếu đáp án chỉ là một pixel sáng, mạng trả về toàn 0 đã đúng
99,993% số pixel, gần như không bị phạt nên không học được gì. Đốm mờ thưởng cho dự đoán
gần đúng, nhờ đó mạng biết hướng cần sửa. Cùng lý do, pixel giữa đốm bị phạt gấp 11 lần
pixel nền. Với `g` là đáp án và `p` là dự đoán:

```
L = (1/N) · Σ (1 + 10·gᵢ) · (pᵢ − gᵢ)²
```

**Kiến trúc** (Hình 3). Mạng có **473.569 trọng số, nặng 1,83 MB**. Một lớp tích chập ở
tầng đầu chỉ nhìn được ô 3 × 3 pixel, không đủ để biết đó là chân người hay vết sáng tình
cờ. Nhánh đi xuống thu nhỏ ảnh dần để mỗi nơ-ron nhìn được vùng rộng hơn, đổi lại mất độ
chính xác vị trí; nhánh đi lên phóng to trở lại. **Đường nối tắt** (skip connection) nối
tầng nông với tầng sâu cùng kích thước, nên nhánh đi lên có cả "đây là một người" từ tầng
sâu lẫn "đường biên nằm ở đây" từ tầng nông.

*Hình 3. Kiến trúc U-Net. Kích thước ghi theo cao × rộng × số kênh.*

**Lấy toạ độ.** Chương trình tìm pixel sáng nhất, rồi tính vị trí trung bình của các pixel
quanh đỉnh, coi độ sáng là số phiếu; độ sáng của đỉnh chính là độ tin cậy. Đo riêng bước
này trên 500 nhãn, không có mạng tham gia, sai số trung vị là 0,264 pixel — nhưng với nhãn
cách mép ảnh dưới 5 pixel thì lên 1,832 pixel, vì đốm bị cắt mất một phần.

**Huấn luyện.** 100 epoch trên GPU của Google Colab, dùng Adam, tốc độ học 0,001 giảm dần
theo cosine, batch 32, giữ bản tốt nhất trên tập val. Dữ liệu được làm phong phú bằng lật
ngang, dịch và phóng nhẹ (nhãn đổi theo), và đổi độ sáng — phép cuối chỉ áp dụng cho kênh
xám, vì cộng độ sáng vào ảnh hiệu là làm hỏng ý nghĩa của nó.

Trước đó, nhóm em bắt mạng **học thuộc đúng 20 ảnh**: không thuộc nổi 20 ảnh thì chắc chắn
code có lỗi. Kết quả 0,35 pixel, đạt. Phép thử này cho một bài học bất ngờ: trong 10 epoch
đầu, hàm mất mát giảm 13 lần nhưng sai số đứng yên ở 45 pixel, đến epoch 20–40 còn tăng
lên 75 pixel. **Hàm mất mát giảm không có nghĩa là mô hình đang tốt lên** — phải đo bằng
chính đại lượng mình quan tâm.

**Thí nghiệm: đường nối tắt có tác dụng gì.** Hai lần huấn luyện giống hệt nhau, chỉ bật và
tắt đường nối tắt.

| Bản | Trọng số | Epoch tốt nhất | Val: trung vị | Val: < 0,5 m | **Test: < 0,5 m** | **Test: xấu nhất** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Có nối tắt | 473.569 | 48 | 0,0855 m | 98,8% | **89,1%** | **3,02 m** |
| Không nối tắt | 427.489 | 28 | 0,0920 m | 98,4% | **84,8%** | **5,32 m** |

Trên tập val chênh lệch rất nhỏ — 0,0065 m và 0,4 điểm phần trăm — chưa đủ để kết luận.
**Trên tập test khoảng cách giãn ra hẳn:** tỉ lệ sai dưới 0,5 m chênh 4,3 điểm phần trăm,
và sai số xấu nhất là 5,32 m so với 3,02 m, gần gấp đôi. Đường nối tắt có tác dụng thật, và
rõ nhất đúng ở chỗ quan trọng nhất là **dữ liệu lạ**. Bản không nối tắt cũng ngừng tiến bộ
từ epoch 28, trong khi bản có nối tắt học đến epoch 48.

---

# 5. So sánh ba mô hình

Các mô hình dùng chung 1.207 ảnh train, cùng hàm tiền xử lý và cùng thước đo. Sai số được
tính **bằng mét trên sân thật**, không bằng pixel. Do phối cảnh, ở tran01 một pixel theo
chiều ngang gần lưới ứng với 0,0248 m, còn ở cuối sân gần chỉ ứng với 0,0193 m, chênh 28%.

## 5.1. Trên tập val (tran06, 246 ảnh)

| Tiêu chí | Random Forest | CNN | **U-Net** |
| :--- | ---: | ---: | ---: |
| Sai số trung vị | 0,179 m | 0,133 m | **0,085 m** |
| Tỉ lệ sai < 0,5 m | 88,2% | 96,3% | **98,8%** |
| Sai số xấu nhất | 2,47 m | **1,20 m** | 2,02 m |
| Số trọng số | 200 cây / 380.560 nút | 1.599.938 | **473.569** |
| Kích thước file | 7,29 MB | 6,12 MB | **1,83 MB** |
| Thời gian một ảnh (CPU) | **4 ms** | 46 ms | 38 ms |

Ba con số thời gian được đo trong **cùng một lần chạy, trên cùng một máy**, vì đo trên ba
máy khác nhau thì không so sánh được.

## 5.2. Trên tập test (tran07 và tran08, 276 ảnh)

Tập test chỉ được mở **một lần duy nhất**, sau khi cả ba nhóm đã chốt mô hình.

| Tiêu chí | Random Forest | CNN | **U-Net** |
| :--- | ---: | ---: | ---: |
| Sai số trung vị | 0,223 m | 0,229 m | **0,101 m** |
| Tỉ lệ sai < 0,5 m | 76,8% | 76,4% | **89,1%** |
| Sai số xấu nhất | 3,72 m | 4,19 m | **3,02 m** |

Tách theo từng trận:

| | tran07 | tran08 |
| :--- | :--- | :--- |
| Random Forest | 0,382 m (53,0%) | 0,172 m (93,8%) |
| CNN | 0,510 m (48,7%) | 0,175 m (96,3%) |
| U-Net | 0,118 m (76,5%) | 0,090 m (98,1%) |

## 5.3. Ba điều rút ra

**Một, U-Net thắng và khoảng cách giãn ra trên dữ liệu lạ.** Trên val, U-Net hơn Random
Forest 2,1 lần; trên test là 2,2 lần và hơn CNN 2,3 lần. Nhóm em cho rằng chênh lệch đến
từ bước nén ảnh. Khi gộp cả một cột thành một con số, Random Forest mất cấu trúc hai
chiều, nên khó phân biệt chân với đầu, hay chân A với chân đối thủ lọt vào mép trên. U-Net
giữ nguyên ảnh hai chiều nên còn thông tin này. Đây cũng là ý chính của học sâu: thay vì
con người nghĩ ra cách nén ảnh, mô hình **tự học lấy cách nhìn ảnh** từ dữ liệu thô.

**Hai, CNN tụt hạng khi đổi sang tập test.** Đây là kết quả bất ngờ nhất:

| | Val | Test | Tăng |
| :--- | ---: | ---: | ---: |
| U-Net | 0,085 m | 0,101 m | +19% |
| Random Forest | 0,179 m | 0,223 m | +25% |
| **CNN** | **0,133 m** | **0,229 m** | **+72%** |

Trên val, CNN đứng thứ hai và hơn Random Forest rõ rệt. Trên test nó **tụt xuống ngang
Random Forest**, sai số tăng gấp ba lần mức tăng của U-Net. Điều này khớp với nhận xét ở
mục 4.2: CNN có 1,6 triệu trọng số, gấp 3,4 lần U-Net, mà 77% nằm ở hai lớp Fully
Connected. Lớp đó đủ chỗ để học thuộc vị trí cụ thể trong các trận đã thấy. **Nhiều trọng
số hơn không có nghĩa là tốt hơn**, và chỉ đo trên một tập val thì không nhìn ra điều đó.

**Ba, tran07 khó với cả ba mô hình.** Không mô hình nào là ngoại lệ, nên nguyên nhân nằm ở
dữ liệu chứ không ở kiến trúc. Mục 4.1 đã chỉ ra nguyên nhân: **chữ watermark của tran07
sáng lên trong ảnh hiệu**. Phép mở 5 × 5 giảm được tác hại nhưng không xoá hết, và cả ba
mô hình đều dùng chung ảnh hiệu đó.

---

# 6. Lọc quỹ đạo và heatmap

Mô hình nhìn **từng khung hình riêng lẻ**, đoán xong là quên. Phần này ghép các vị trí
theo thời gian để loại điểm vô lý, rồi vẽ heatmap.

## 6.1. Lọc theo độ tin cậy

Khung có độ tin cậy dưới 0,5 bị bỏ. Với Random Forest, đo trên ba trận chưa học, ngưỡng
này giữ lại 87% số ảnh và giảm tỉ lệ ảnh lệch quá 30 pixel từ 10,2% xuống 0,7%.

Độ tin cậy của U-Net tính theo cách khác (độ sáng của đỉnh), nhưng ngưỡng 0,5 vẫn hợp lý:
đo trên một clip 600 khung, trung vị độ tin cậy là 0,90 và ngưỡng 0,5 chỉ loại 11 khung
(1,8%). Riêng **CNN luôn trả độ tin cậy 1,0**, nên với CNN bước lọc này không có tác dụng
và lọc quỹ đạo là tuyến phòng thủ duy nhất.

## 6.2. Lọc quỹ đạo

**Độ tin cậy cao không có nghĩa là đúng.** Trên một trận lạ, U-Net đặt chân A vào góc sân
ở ba khung liên tiếp với độ tin cậy 0,60, trong khi A đang ở giữa sân. Hai nguyên nhân xảy
ra cùng lúc: A nhảy đập gần lưới nên bị cắt mất phần thân trên, và một logo TikTok di
chuyển vào vùng cắt nên trừ nền không xoá được. Đặt các khung cạnh nhau thì lỗi lộ ra
ngay: A phải chạy **21,4 m/s rồi 24,1 m/s**, trong khi bình thường chỉ 1,8–5,5 m/s.

**Ngưỡng 7 m/s.** Đo trên 599 cặp khung liên tiếp, phân bố tốc độ có một chỗ gãy rõ: 95%
số cặp dưới 3,86 m/s, nhưng phân vị 99 đã là 8,31 m/s. Khoảng giữa gần như trống. VĐV cầu
lông đỉnh cao di chuyển khoảng 5–6 m/s, Usain Bolt chạy 12 m/s, nên 7 m/s là ngưỡng đủ
rộng để không loại oan.

**Hai bộ lọc bắt hai loại lỗi khác nhau.** Trên cùng 600 khung đó:

| | Số lượng |
| :--- | ---: |
| Khung bị ngưỡng độ tin cậy loại | 11 |
| Cặp khung vượt 7 m/s | 8 |
| **Vừa vượt tốc độ, vừa bị độ tin cậy loại** | **0** |

Không chồng lấn một trường hợp nào. Độ tin cậy bắt lỗi *"mô hình tự biết mình không
chắc"*, còn lọc quỹ đạo bắt lỗi *"mô hình rất chắc nhưng sai về mặt vật lý"*. Vì vậy không
thể thay bước này bằng cách nâng ngưỡng độ tin cậy.

**Đặt thành bài toán tìm kiếm.** Mỗi vị trí khả nghi là một **trạng thái**; chi phí đi từ
khung này sang khung sau gồm quãng đường di chuyển cộng độ không chắc chắn, và tăng vọt
nếu tốc độ vượt 7 m/s. Đường đi rẻ nhất qua cả đoạn được tìm bằng **Uniform Cost Search**.
Quỹ đạo bị **cắt tại chỗ chuyển cảnh**: khi truyền hình cắt sang cận cảnh rồi quay lại, có
thể đã trôi qua nhiều giây nên nối hai đầu là vô nghĩa. Dấu hiệu nhận biết là khe thời
gian: chương trình đoán đều 0,2 giây một lần, nên hai điểm cách nhau hơn 0,3 giây nghĩa là
ở giữa đã có khung bị bỏ.

**Kết quả.** Trên clip 600 khung, sau khi lọc độ tin cậy còn 589 điểm, cắt thành 10 đoạn,
và bộ lọc loại thêm **8 điểm (1,4%)**. Nhóm em cài hai bản — bản ngưỡng đơn giản và bản
Uniform Cost Search — và cả hai cho cùng kết quả, dùng làm phép kiểm tra chéo lẫn nhau.

## 6.3. Vẽ heatmap

Toạ độ chân được đổi về ảnh gốc, rồi đổi sang mét bằng homography nghịch đảo. Mỗi điểm
được cộng vào bản đồ sân có lề 1,5 m, sau đó **làm mờ bằng Gaussian σ = 0,3 m**. Không làm
mờ thì chỉ ra một đám chấm rời rạc; làm mờ biến các điểm rời thành mật độ liên tục, và
σ = 0,3 m xấp xỉ bề ngang một bàn chân. Bản đồ được **chuẩn hoá** để video dài ngắn khác
nhau vẫn cho thang màu như nhau.

Nếu chuẩn hoá để tổng bằng 1, heatmap trở thành **phân phối xác suất** vị trí của A. Cộng
dồn theo chiều dọc sân thì biết A thiên về bên nào: ở tran06, 46% số nhãn nằm bên trái và
54% nằm bên phải.

*Hình 4. Heatmap nửa sân gần, vẽ từ nhãn do nhóm em gán, không phải từ dự đoán của mô
hình. Đường đen là lưới.*

Nhóm em chạy thử trên hai loại video, và tỉ lệ khung dùng được khác nhau rất xa:

| | Clip highlight 60 giây | Trận đầy đủ 13,2 phút |
| :--- | ---: | ---: |
| Số khung được xét | 299 | 3.955 |
| Bỏ vì cận cảnh hoặc phát lại | 156 (52%) | **297 (7,5%)** |
| Khung dùng để vẽ heatmap | 137 (46%) | **3.565 (90%)** |

Clip highlight liên tục cắt sang cận cảnh và quay chậm nên chỉ dùng được 46%; trận đầy đủ
có những pha dài liên tục nên dùng được **90%**. Vì đề bài cho video khoảng 10 phút, con số
đúng với điều kiện chạy thật là 90%. Tỉ lệ này được in kèm heatmap để người xem biết nên
tin kết quả đến đâu.

Trận 13,2 phút nói trên quay ở Sydney, sân và ánh sáng khác hẳn tám trận trong tập dữ liệu,
mà chương trình vẫn bám đúng chân VĐV suốt cả trận. Đây cũng là phép thử cho hai điều mà
clip ngắn không kiểm tra được: bốn góc sân và ảnh sân trống đều chỉ tính **một lần** ở đầu
video. Nếu camera xê dịch hoặc ánh sáng đổi thì heatmap sẽ nhoè; thực tế cả ba mô hình đều
cho một vùng nóng gọn, và đồng ý với nhau trong khoảng 10 cm.

---

# 7. Hạn chế và hướng phát triển

## 7.1. Hạn chế

- **Tập test không hoàn toàn sạch.** Nhóm Random Forest đã chọn phép mở 5 × 5 sau khi xem
  điểm của tran07, và ngưỡng độ tin cậy cũng được chọn dựa trên tran07 và tran08. Vì vậy
  điểm test của Random Forest có thể hơi đẹp hơn thực tế. Điểm test của U-Net không bị
  ảnh hưởng này.
- **Tập val chỉ có một trận.** Mục 4.3 cho thấy rõ hệ quả: thí nghiệm đường nối tắt gần
  như không phân biệt được trên val, phải đến tập test mới lộ ra.
- **Vận động viên lặp lại giữa các tập.** Popov có mặt ở cả train và val, Axelsen ở cả
  train và test, nên các tập chưa hoàn toàn độc lập.
- **Chỉ có video highlight truyền hình.** Nhóm em chưa thử với trận dài trên 10 phút hay
  video tự quay bằng camera cố định.
- **Chưa đo riêng ảnh A đang nhảy,** vì nhãn không ghi lại thông tin này.
- **U-Net chưa được học ảnh không có A.** Các ảnh thiếu nhãn đã bị bỏ, nên độ tin cậy chưa
  được kiểm chứng cho trường hợp trong khung không có ai.

## 7.2. Hướng phát triển

Việc có ích nhất là **xử lý chữ watermark**, vì mục 5.3 cho thấy đó là nguyên nhân chung
khiến cả ba mô hình cùng kém trên tran07. Tiếp theo là chừa thêm khoảng trống phía trên
lưới khi cắt ảnh, gán nhãn bù 61 ảnh còn thiếu, giảm bớt lớp Fully Connected của CNN, và
thêm dữ liệu từ video tự quay.

## 7.3. Liên hệ kiến thức môn học

- **AI Agent:** đoán từng khung riêng lẻ là simple reflex agent; dùng thêm lịch sử di
  chuyển là model-based agent.
- **Tìm kiếm:** lọc quỹ đạo bằng Uniform Cost Search.
- **Xác suất:** heatmap chuẩn hoá là phân phối vị trí; phân phối biên cho biết A thiên
  trái hay phải.
- **Học máy:** ba mô hình, hàm mất mát có trọng số, tăng cường dữ liệu, chia tập theo trận.

## 7.4. Kết luận

Với khoảng 1.200 ảnh huấn luyện và không dùng trọng số có sẵn, U-Net tìm được chân VĐV với
sai số trung vị **0,101 m trên hai trận chưa từng thấy**, tốt hơn Random Forest và CNN
khoảng 2,2 lần. Random Forest kém chính xác hơn nhưng nhanh gấp 10 lần và dễ giải thích.

Nhiều lỗi nghiêm trọng nhóm em gặp **không nằm ở kiến trúc mô hình mà ở dữ liệu và cách
đánh giá**: suýt chấm nhầm một mô hình đã học tập val, một thí nghiệm tưởng không có kết
quả hoá ra có khi đổi sang tập khó hơn, và một mô hình nhiều trọng số nhất lại tụt hạng
đúng lúc gặp dữ liệu lạ.
