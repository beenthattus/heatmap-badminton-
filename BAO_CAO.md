# Heatmap vùng hoạt động của vận động viên cầu lông

*Bài cuối kì môn Introduction to AI. Bản nháp 28/12/2026.*

> **Ghi chú nội bộ — ngân sách trang (đề bài cho tối đa 10 trang).**
>
> | Mục | Trang | Người viết | Tình trạng |
> | :--- | :---: | :--- | :--- |
> | 1. Đặt vấn đề | 0,5 | Tú | ✅ |
> | 2. Dữ liệu | 1,0 | Nam Phong, Vũ | ⬜ |
> | 3. Tiền xử lý ảnh | 1,5 | Nam Phong, Vũ | ⬜ |
> | 4. Mô hình | 4,0 | | |
> | &nbsp;&nbsp;4.1 Random Forest | 1,2 | Nam Phong, Thanh Phong | ✅ nháp, **chờ duyệt** |
> | &nbsp;&nbsp;4.2 CNN | 1,2 | Tùng, Vũ | ⬜ **chưa có code** |
> | &nbsp;&nbsp;4.3 U-Net | 1,6 | Tú | ✅ |
> | 5. So sánh ba mô hình | 1,0 | Tú | 🔸 thiếu CNN |
> | 6. Lọc quỹ đạo và heatmap | 1,0 | Vũ, Tùng, Thanh Phong | ⬜ |
> | 7. Hạn chế và hướng phát triển | 0,5 | Cả nhóm | ⬜ |

---

# 1. Đặt vấn đề

## 1.1. Bài toán

Từ một video cầu lông đánh đơn khoảng 10 phút, quay từ phía sau sân theo góc truyền
hình, chương trình trả về một **heatmap 2D nhìn từ trên xuống** cho thấy vận động viên
A — người ở nửa sân gần camera — hay đứng ở đâu. Hai vận động viên đổi sân giữa trận
thì vẫn tính người đang ở nửa sân gần.

## 1.2. Quy trình

```
Mỗi khung hình:  ảnh → tìm 4 góc sân → trừ nền → cắt nửa sân gần
                      → MÔ HÌNH → (x, y, độ tin cậy)
                      → đổi về ảnh gốc → đổi sang mét → bỏ vào danh sách

Hết video:       danh sách ~3.000 vị trí → lọc quỹ đạo → vẽ heatmap
```

Heatmap cuối cùng được vẽ ở bước sau cùng, bằng cách chấm từng vị trí lên sơ đồ sân rồi
làm mờ. Chỗ nào đậm là chỗ vận động viên hay đứng.

## 1.3. Vì sao làm ba mô hình

Nhóm em giải **cùng một bài toán** bằng ba mô hình: Random Forest, CNN và U-Net. Dữ
liệu, cách xử lý ảnh, và cách chấm điểm giữ **giống hệt nhau** — chỉ đổi đúng ô
`MÔ HÌNH`. Nhờ vậy, chênh lệch kết quả nói lên sự khác nhau của bản thân mô hình, chứ
không phải của dữ liệu hay cách đo.

Để thay mô hình này bằng mô hình kia mà không phải sửa gì thêm, cả ba đều viết theo
cùng một khuôn:

```python
def predict(anh):
    # anh: ảnh đã cắt (192, 320, 2), giá trị 0-1
    return x, y, do_tin_cay        # ba con số
```

`do_tin_cay` chạy từ 0 đến 1. Gần 0 nghĩa là mô hình không thấy vận động viên A trong
ảnh — ví dụ khung cận cảnh hoặc chiếu chậm. Những khung đó bị loại, không đưa vào
heatmap.

---

# 4. Mô hình

Cả ba mô hình nhận cùng một thứ: ảnh đã cắt còn nửa sân gần, kích thước 192 × 320, hai
kênh. Kênh 0 là ảnh xám. Kênh 1 là **ảnh hiệu** — ảnh hiện tại trừ đi ảnh sân trống,
nên chỗ nào có người thì sáng, sân trống thì đen.

Ba mô hình khác nhau ở **cách tìm bàn chân** trong ảnh đó.

## 4.1. Random Forest

*Nam Phong, Thanh Phong*

### Ý tưởng

**Cây quyết định** giống trò chơi hỏi đáp để đoán đồ vật. Nó hỏi liên tiếp những câu
dạng *"dải dọc số 36 có sáng hơn 0,12 không?"*, trả lời xong vài câu thì đưa ra toạ độ.
Máy tự tìm ra nên hỏi gì, bằng cách thử mọi khả năng trên dữ liệu huấn luyện.

Một cây rất dễ **học vẹt**: nó nhớ từng ảnh đã thấy, nhưng gặp ảnh lạ thì sai. Cách
chữa là trồng nhiều cây, mỗi cây chỉ được xem một phần dữ liệu và một phần câu hỏi, rồi
lấy **trung bình** câu trả lời của tất cả. Mỗi cây học vẹt theo một kiểu riêng, nên khi
lấy trung bình thì những chỗ học vẹt triệt tiêu nhau, phần đúng thì cộng lại. Đó là
**rừng ngẫu nhiên** (random forest).

### Biến ảnh thành 112 con số

Random Forest không biết nhìn ảnh. Nó chỉ nhận vào một danh sách số, nên phải tự tay
biến ảnh thành số trước.

Ảnh đã cắt có 192 × 320 = 61.440 pixel, trong khi chỉ có khoảng 1.200 ảnh huấn luyện.
Đưa thẳng từng pixel vào thì số chiều gấp 50 lần số ảnh, cây chắc chắn học vẹt. Nhóm
nén lại qua bốn bước:

1. Chỉ dùng **kênh 1** (ảnh hiệu). Kênh xám bỏ đi.
2. **Phép mở** 5 × 5 — xoá mọi nét sáng mảnh hơn 5 pixel. Chữ watermark và logo là nét
   mảnh nên biến mất; chân người dày hơn nên còn lại.
3. Cắt ngưỡng 25/255 cho sạch nhiễu.
4. Chia ảnh thành **64 dải dọc** (mỗi dải rộng 5 pixel) và **48 dải ngang** (mỗi dải cao
   4 pixel), lấy độ sáng trung bình từng dải.

Được **112 con số**, nén 550 lần. Dải dọc nào sáng thì A đứng ở cột đó, suy ra `x`. Dải
ngang sáng thấp nhất là chân, suy ra `y`.

### Huấn luyện

Nhóm dùng `RandomForestRegressor` của scikit-learn, `min_samples_leaf=2`,
`max_features=0.3`. Dữ liệu được nhân đôi bằng cách **lật ngang** ảnh (nhãn lật theo).

Random Forest không có *epoch* — nó không sửa cây cũ mà chỉ trồng thêm cây mới. Nhóm
trồng dần, cứ 10 cây lại đo trên tập val, rồi chọn số cây tốt nhất. Sai số giảm nhanh
lúc đầu rồi gần như phẳng từ khoảng 100 cây (9,52 pixel) đến 200 cây (9,40 pixel).

**Độ tin cậy** tính theo mức các cây đồng ý với nhau: `exp(−độ_lệch_chuẩn / 50)`. Các
cây trả lời gần nhau thì gần 1, mỗi cây nói một kiểu thì gần 0.

### Một cái bẫy nhóm em suýt mắc

Mô hình **đem nộp** được huấn luyện lại trên **cả 8 trận**, vì càng nhiều dữ liệu thì
chạy trên video lạ càng tốt. Nhưng đúng vì vậy mà **không được chấm điểm bản đó**: nó
đã học thuộc cả tập val lẫn tập test, điểm sẽ thấp giả.

Nhóm em đã kiểm chứng bằng số, trên cùng tập val tran06:

| Bản Random Forest | Sai số trung vị | < 0,5 m |
| :--- | ---: | ---: |
| Học cả 8 trận (bản đem nộp) | 0,073 m | 96,3 % |
| **Chỉ học 5 trận huấn luyện** | **0,179 m** | **88,2 %** |

Chênh **2,5 lần**. Nếu lấy nhầm con số 0,073 m, báo cáo sẽ kết luận Random Forest chính
xác hơn U-Net — ngược hẳn với sự thật. Bài học: **một mô hình để báo cáo con số, một mô
hình để đem nộp**, và không được lẫn lộn hai thứ.

## 4.2. CNN

*Tùng, Vũ — chưa hoàn thành*

## 4.3. U-Net

*Trần Tuấn Tú*

### Hai thứ cùng tên "heatmap"

Trước khi vào chi tiết, cần phân biệt hai thứ dễ nhầm:

| | **Heatmap sản phẩm** | **Bản đồ nhiệt của U-Net** |
| :--- | :--- | :--- |
| Vẽ từ | Hàng nghìn vị trí, cả video | Một khung hình |
| Kích thước | Sơ đồ sân 9,1 × 16,4 m | 96 × 160 pixel |
| Một điểm sáng nghĩa là | "A **đã đứng** ở đây bao nhiêu lần" | "chân A **đang** ở đây không" |

Heatmap sản phẩm là thứ đề bài yêu cầu, vẽ ở bước cuối và dùng chung cho cả ba mô hình.
Bản đồ nhiệt nói ở mục này **chỉ là cách riêng của U-Net để tìm bàn chân** — giống tờ
nháp, dùng xong thì bỏ, chỉ giữ lại toạ độ.

### Vì sao không đoán thẳng x và y

Cách đơn giản nhất là bắt mạng trả về thẳng hai số. Nhóm em không làm vậy.

Nếu chân thật ở (193, 72) mà mạng đoán (120, 150), mạng chỉ nhận được **một con số:
"lệch 103 pixel"** — không biết lệch hướng nào, cũng không biết chỗ nào mới đúng.

Cách nhóm em làm: mạng vẽ ra một **ảnh** 96 × 160, mỗi pixel trả lời riêng câu hỏi
*"chân A có ở đây không"*. Giờ mạng nhận được **15.360 con số** chỉ rõ pixel nào sáng
thừa, pixel nào tối thiếu, nên biết phải sửa ở đâu.

### Đáp án lúc huấn luyện

Đáp án mỗi ảnh là một **đốm Gaussian** — đốm mờ sáng nhất ở tâm rồi nhạt dần — đặt đúng
chỗ bàn chân, rộng khoảng 29 pixel. Ảnh không thấy A thì đáp án là bản đồ toàn 0.

Vì sao không để đáp án là một pixel sáng duy nhất? Vì bản đồ có 15.360 pixel. Nếu đáp án
chỉ là một pixel, mạng chỉ cần trả về toàn 0 đã đúng **99,994 %** số pixel, gần như
không bị phạt, nên sẽ dừng ở đó và không học được gì. Đốm mờ thưởng điểm cho dự đoán
*gần đúng*, nhờ đó mạng biết hướng cần sửa.

Cùng lý do, hàm phạt nặng tay hơn ở vùng đốm: `trọng_số = 1 + 10 × đáp_án`, tức pixel
giữa đốm bị phạt gấp 11 lần pixel nền.

### Kiến trúc

| Tầng | Kích thước | Số kênh |
| :--- | :--- | ---: |
| Đầu vào | 192 × 320 | 2 |
| Đi xuống | 192×320 → 48×80 | 16 → 32 → 64 |
| Đáy | 24 × 40 | 128 |
| Đi lên | 48×80 → 96×160 | 64 → 32 |
| Đầu ra | 96 × 160 | 1 |

Tổng **473.569 trọng số**, file 1,9 MB.

**Nhánh đi xuống** thu nhỏ ảnh dần, vì một nơ-ron tầng đầu chỉ nhìn được ô 3 × 3 pixel,
không đủ để biết đó là chân người hay vết sáng tình cờ. Mỗi lần thu nhỏ, ô 3 × 3 ấy phủ
được vùng rộng gấp đôi trên ảnh gốc, đến đáy thì nhìn được cả hình dáng một người. Cái
giá là **mất độ chính xác vị trí**. **Nhánh đi lên** phóng ngược lại để lấy lại độ phân
giải.

**Đường nối tắt** (skip connection) nối thẳng tầng nông sang tầng sâu cùng kích thước,
nên nhánh đi lên có cả *"đây là một người"* từ tầng sâu lẫn *"đường biên nằm chính xác
ở đây"* từ tầng nông. Sơ đồ có hình chữ **U**, nên tên là U-Net.

### Lấy toạ độ từ bản đồ nhiệt

Tìm pixel sáng nhất, rồi lấy các pixel xung quanh đỉnh, coi độ sáng là "số phiếu" và
tính điểm trung bình — nhờ vậy toạ độ ra số lẻ, chính xác hơn một pixel. **Độ tin cậy
chính là độ sáng của đỉnh.**

Nhóm em đo riêng hai bước này, **không có mạng tham gia**: sinh đốm từ một nhãn rồi lấy
điểm ngược lại, thử 500 nhãn. Nhãn cách mép ảnh trên 20 pixel sai **0,244 pixel**; nhãn
sát mép dưới 5 pixel sai **1,832 pixel**, vì đốm bị cắt mất một nửa nên tâm bị kéo lệch
vào trong. Đó là mất mát thông tin thật. Nghĩa là **0,264 pixel là mức chính xác tốt
nhất có thể đạt được** với cách này, kể cả khi mạng đoán hoàn hảo.

### Huấn luyện

Adam, tốc độ học 0,001, batch 32, 100 epoch, giữ bản tốt nhất trên tập val. Dữ liệu được
làm phong phú bằng lật ngang, dịch và phóng nhẹ ±4 % (nhãn đổi theo), và đổi sáng ±30 —
nhưng **chỉ đổi sáng kênh 0**, vì kênh 1 là ảnh hiệu, cộng độ sáng vào đó là làm hỏng ý
nghĩa của nó.

Trước khi huấn luyện thật, nhóm em bắt mạng **học thuộc đúng 20 ảnh**. Không thuộc nổi
20 ảnh thì chắc chắn code có lỗi, chạy tiếp 100 epoch cũng vô ích. Kết quả 0,35 pixel —
đạt.

Phép thử này còn cho một bài học bất ngờ: trong 10 epoch đầu, **hàm phạt giảm 13 lần**
nhưng **sai số tính bằng pixel đứng yên ở 45 pixel**, đến epoch 20–40 còn tăng lên 75
pixel. Nói cách khác, **hàm phạt giảm không có nghĩa là mô hình đang tốt lên** — nó chỉ
là thứ dùng để lái quá trình học, còn muốn biết mô hình khá lên không thì phải đo bằng
chính đại lượng mình quan tâm.

### Thí nghiệm: đường nối tắt có tác dụng gì

Hai lần huấn luyện giống hệt nhau, chỉ bật và tắt đường nối tắt.

| Bản | Trọng số | Epoch tốt nhất | Sai số trung vị | < 0,5 m |
| :--- | ---: | ---: | ---: | ---: |
| **Có nối tắt** | 473.569 | 48 | **0,0855 m** | 98,8 % |
| Không nối tắt | 427.489 | 28 | 0,0920 m | 98,4 % |

Nối tắt giảm sai số 7,1 %, đổi lại thêm 10,8 % trọng số. Đáng chú ý hơn là **quá trình
học**: bản không nối tắt chạm đáy ở epoch 28 rồi đứng yên suốt 72 epoch còn lại, còn bản
có nối tắt vẫn khá lên đến epoch 48. Đường nối tắt không chỉ cho kết quả tốt hơn — nó
cho mô hình **khả năng học tiếp**.


---

# 5. So sánh ba mô hình

Cùng tập val tran06 (246 ảnh), cùng dữ liệu, cùng cách xử lý ảnh, cùng thước đo. **Cả
hai mô hình đều chỉ học 5 trận huấn luyện.**

| | Random Forest | CNN | U-Net |
| :--- | ---: | :---: | ---: |
| Sai số trung vị | 0,179 m | *chưa có* | **0,085 m** |
| Tỉ lệ sai < 0,5 m | 88,2 % | | **98,8 %** |
| Sai số xấu nhất | 2,47 m | | 2,02 m |
| Kích thước mô hình | 200 cây, 10,9 MB | | 473.569 trọng số, 1,9 MB |
| Thời gian một ảnh | **4 ms** | | 33 ms |

U-Net chính xác hơn **2,1 lần**, và tỉ lệ đạt dưới 0,5 m cao hơn hẳn. Đổi lại Random
Forest chạy **nhanh hơn 8 lần**, không cần GPU lúc huấn luyện, cũng không cần thư viện
học sâu.

Vì sao chênh lệch lớn như vậy? Bước nén 112 con số của Random Forest **ném đi cấu trúc
hai chiều của ảnh**. Khi gộp cả một cột thành một con số, mô hình không còn phân biệt
được đầu với chân, cũng không phân biệt được chân của A với chân của đối thủ lọt vào mép
trên khung cắt. U-Net giữ nguyên ảnh hai chiều từ đầu đến cuối nên không mất thông tin
đó.

Đây cũng là ý chính của học sâu: thay vì để con người tự nghĩ ra cách nén ảnh thành vài
con số, **mô hình tự học lấy cách nhìn ảnh** từ dữ liệu thô.
