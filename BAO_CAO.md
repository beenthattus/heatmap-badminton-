# Heatmap vùng hoạt động của vận động viên cầu lông

*Bài cuối kì môn Introduction to AI. Bản nháp 28/12/2026.*

> **Ngân sách trang (đề bài: ≤ 10 trang).** Giữ đúng để khỏi phải cắt vội lúc nộp.
>
> | Mục | Trang | Người viết | Tình trạng |
> | :--- | :---: | :--- | :--- |
> | 1. Đặt vấn đề | 0,5 | Tú | ✅ |
> | 2. Dữ liệu | 1,0 | Nam Phong, Vũ | ⬜ |
> | 3. Tiền xử lý ảnh | 1,5 | Nam Phong, Vũ | ⬜ |
> | 4. Mô hình U-Net | 1,5 | Tú | ✅ |
> | 5. Mô hình CNN | 1,5 | Tùng, Vũ | ⬜ |
> | 6. Mô hình Random Forest | 1,5 | Nam Phong, Thanh Phong | ✅ nháp, **chờ duyệt** |
> | 7. So sánh ba mô hình | 1,0 | Tú | 🔸 thiếu CNN |
> | 8. Lọc quỹ đạo và heatmap | 1,0 | Vũ, Tùng, Thanh Phong | ⬜ |
> | 9. Hạn chế và hướng phát triển | 0,5 | Cả nhóm | 🔸 |

---

# 1. Đặt vấn đề

## 1.1. Bài toán

Từ một video cầu lông đánh đơn khoảng 10 phút quay từ phía sau sân theo góc truyền
hình, chương trình trả về một **heatmap 2D nhìn từ trên xuống** cho thấy vận động viên
A — người ở nửa sân gần camera — hay đứng ở đâu. Hai vận động viên đổi sân giữa trận
thì vẫn tính người đang ở nửa sân gần.

## 1.2. Hai thứ cùng tên "heatmap"

Trong báo cáo này, chữ *heatmap* xuất hiện ở hai chỗ với hai nghĩa khác hẳn nhau. Chúng
tôi phân biệt ngay từ đầu để tránh hiểu lầm:

| | **Heatmap sản phẩm** | **Bản đồ nhiệt trung gian** |
| :--- | :--- | :--- |
| Là gì | Kết quả cuối cùng của chương trình | Cách riêng của mô hình U-Net để tìm bàn chân |
| Vẽ từ | Hàng nghìn vị trí gom suốt cả video | Một khung hình |
| Kích thước | Sơ đồ sân 9,1 × 16,4 m | 96 × 160 pixel |
| Một điểm sáng nghĩa là | "VĐV **đã đứng** ở đây bao nhiêu lần" | "chân VĐV **đang** ở đây không" |

Đề bài yêu cầu **heatmap sản phẩm**. Nó được vẽ ở bước cuối cùng, sau khi mô hình đã
làm xong việc, bằng hàm `draw_heatmap()` dùng chung cho cả ba mô hình.

**Bản đồ nhiệt trung gian chỉ là kỹ thuật nội bộ của U-Net**, không phải yêu cầu của đề
bài. Random Forest tìm bàn chân theo cách hoàn toàn khác và không hề sinh ra bản đồ nào.
Mục 4.1 giải thích vì sao U-Net chọn cách đó.

## 1.3. Quy trình

```
Mỗi khung hình:  ảnh → 4 góc sân → trừ nền → cắt nửa sân gần
                      → MÔ HÌNH → (x, y, độ tin cậy)
                      → đổi về ảnh gốc → đổi sang mét → bỏ vào danh sách

Hết video:       danh sách ~3.000 vị trí → lọc quỹ đạo → HEATMAP SẢN PHẨM
```

Mọi mô hình đều phải theo cùng một giao diện, để thay cho nhau được mà không phải sửa
phần còn lại của chương trình:

```python
def predict(anh):
    # anh: ảnh đã cắt (192, 320, 2), giá trị 0-1
    return x, y, do_tin_cay        # ba con số, không phải heatmap
```

## 1.4. Vì sao làm ba mô hình

Nhóm giải **cùng một bài toán** bằng ba mô hình khác nhau: U-Net, CNN và Random Forest.
Dữ liệu, cách tiền xử lý, giao diện và thước đo đều giữ **giống hệt nhau** — chỉ ô
`MÔ HÌNH` thay đổi. Nhờ vậy chênh lệch kết quả giữa ba mô hình phản ánh đúng sự khác
nhau của bản thân mô hình, chứ không phải của dữ liệu hay cách đo.

---

# 4. Mô hình U-Net

*Trần Tuấn Tú*

## 4.1. Vì sao không dự đoán thẳng toạ độ

Đầu vào là ảnh đã qua tiền xử lý chung của nhóm: **192 × 320 × 2**, giá trị 0–1, kênh 0
là ảnh xám, kênh 1 là ảnh hiệu với sân trống. Đầu ra cần có là toạ độ chân VĐV A.

Cách trực tiếp nhất là để mạng trả về thẳng hai số `x, y`. Chúng tôi **không** chọn cách
đó: khi mạng đoán sai, phản hồi duy nhất nó nhận được là một con số "lệch bao nhiêu
pixel", không cho biết sai ở chỗ nào trên ảnh.

Thay vào đó mạng sinh ra một **bản đồ nhiệt** 96 × 160, mỗi pixel trả lời riêng câu hỏi
*"chân VĐV A có ở đây không"*. Nhờ vậy hàm mất mát phạt được từng vị trí cụ thể.

## 4.2. Nhãn huấn luyện và hàm mất mát

Đáp án mỗi ảnh là một **đốm Gaussian** σ = 2,5 pixel đặt tại chân A (toạ độ chia đôi cho
khớp đầu ra). Ảnh Null có đáp án toàn 0.

Vì sao dùng đốm mờ thay vì một pixel sáng? Bản đồ có 15.360 pixel. Nếu đáp án chỉ là một
pixel, mạng chỉ cần đoán toàn 0 đã đúng 99,99% số pixel và sẽ dừng lại ở nghiệm tầm
thường đó. Đốm mờ cấp điểm thưởng cho dự đoán gần đúng, tạo ra hướng để mạng cải thiện.

Cùng lý do, mất mát là **MSE có trọng số**: `w = 1 + 10 × đáp_án`.

## 4.3. Kiến trúc

| Tầng | Kích thước | Kênh |
| :--- | :--- | ---: |
| Đầu vào | 192 × 320 | 2 |
| Mã hoá 1 → 3 | 192×320 → 48×80 | 16 → 32 → 64 |
| Đáy | 24 × 40 | 128 |
| Giải mã 3 → 2 | 48×80 → 96×160 | 64 → 32 |
| Đầu ra | 96 × 160 | 1 |

Mỗi khối là hai tích chập 3 × 3 kèm BatchNorm và ReLU; thu nhỏ bằng max-pooling, phóng
to bằng tích chập chuyển vị. Tổng **473.569 trọng số**, nặng 1,9 MB.

Nhánh đi xuống giúp nơ-ron tầng sâu nhìn được vùng rộng — cần để phân biệt người với
nhiễu — nhưng làm mờ thông tin vị trí. **Đường nối tắt** (skip connection) nối thẳng
tầng nông sang tầng sâu, ghép vị trí chính xác của tầng nông với ngữ nghĩa của tầng sâu.

## 4.4. Lấy toạ độ, và giới hạn trên của độ chính xác

Lấy `argmax` tìm pixel sáng nhất, rồi tính **trung bình có trọng số** trong ô bán kính 4
quanh đỉnh để đạt độ chính xác dưới một pixel. Giá trị tại đỉnh làm **độ tin cậy**.

Chúng tôi đo riêng cặp hàm sinh đốm / lấy điểm này trên 500 nhãn ngẫu nhiên, **không
liên quan mô hình**:

| Vị trí nhãn | Sai số trung vị |
| :--- | ---: |
| Cách mép ảnh > 20 px | 0,244 px |
| Cách mép ảnh < 5 px | 1,832 px |

Sai số ở sát mép là do đốm bị cắt mất một phần, kéo lệch tâm vào trong — mất mát thông
tin thật, không thuật toán nào gỡ lại được. Vậy **0,264 px là giới hạn trên của độ chính
xác** mà mọi mô hình dùng cách mã hoá này đạt được.

## 4.5. Huấn luyện

Adam, lr 0,001, batch 32, 100 epoch, giữ bản tốt nhất trên tập val. Augmentation: lật
ngang, dịch và phóng ±4 % (áp cho cả hai kênh **và** toạ độ nhãn), đổi sáng ±30 chỉ trên
kênh 0 — kênh 1 là ảnh hiệu, đổi sáng nó là làm hỏng ý nghĩa.

**Phép thử trước khi train thật:** bắt mô hình học thuộc đúng 20 ảnh. Nếu không thuộc nổi
thì code có lỗi, train tiếp là vô nghĩa. Kết quả 0,35 px, đạt. Phép thử này còn cho một
bài học: trong 10 epoch đầu, mất mát giảm 13 lần nhưng sai số pixel **đứng yên ở 45 px**,
rồi còn tăng lên 75 px ở epoch 20–40. **Mất mát giảm không có nghĩa là mô hình đang khá
lên** — phải đo bằng chính đại lượng mình quan tâm.

## 4.6. Thí nghiệm: đường nối tắt có tác dụng gì

Hai lần train giống hệt nhau, chỉ khác một tham số.

| Bản | Trọng số | Epoch tốt nhất | Trung vị (val) | < 0,5 m |
| :--- | ---: | ---: | ---: | ---: |
| **Có nối tắt** | 473.569 | 48 | **0,0855 m** | 98,8 % |
| Không nối tắt | 427.489 | 28 | 0,0920 m | 98,4 % |

Nối tắt giảm sai số 7,1 %, đổi lại thêm 10,8 % trọng số. Nhưng phát hiện đáng giá hơn
nằm ở **đường học**: bản không nối tắt chạm đáy ở epoch 28 rồi đứng yên suốt 72 epoch
còn lại, trong khi bản có nối tắt vẫn khá lên đến epoch 48. Nối tắt không chỉ cho kết
quả tốt hơn, nó cho mô hình **khả năng học tiếp**.

---

# 6. Mô hình Random Forest

*Nam Phong, Thanh Phong — nháp do Tú tổng hợp từ mã nguồn, chờ hai bạn duyệt*

## 6.1. Ý tưởng

Một **cây quyết định** hỏi liên tiếp những câu dạng *"dải dọc số 30 có sáng hơn 0,12
không?"* rồi đưa ra toạ độ. Một cây rất dễ học vẹt, nên ta trồng nhiều cây, mỗi cây học
trên một phần dữ liệu khác nhau, rồi lấy **trung bình** câu trả lời. Đó là rừng ngẫu nhiên.

Khác biệt căn bản so với U-Net: Random Forest **không tự học cách nhìn ảnh**. Con người
phải tự tay rút gọn ảnh thành một ít con số trước, rồi rừng mới học trên mấy con số đó.

## 6.2. Rút gọn ảnh thành 112 con số

Ảnh đã cắt có 192 × 320 = 61.440 pixel, trong khi chỉ có khoảng 1.700 ảnh huấn luyện.
Đưa thẳng từng pixel vào thì số chiều vượt xa số mẫu, cây sẽ học vẹt. Nhóm rút gọn:

1. Chỉ dùng **kênh 1** (ảnh hiệu). Kênh xám bị bỏ.
2. **Phép mở** (morphological opening) 5 × 5: xoá mọi nét sáng mảnh hơn 5 pixel. Chữ
   watermark và logo là nét mảnh nên mất; chân người dày hơn nên còn lại. Không có bước
   này, tran07 bị chữ watermark kéo lệch.
3. Cắt ngưỡng 25/255 để dẹp nhiễu còn sót.
4. Chia ảnh thành **64 dải dọc** và **48 dải ngang**, lấy độ sáng trung bình mỗi dải.

Được **112 con số**. Dải dọc nào sáng thì A đứng ở cột đó → suy ra `x`; dải ngang sáng
thấp nhất là chân → suy ra `y`.

## 6.3. Huấn luyện

`RandomForestRegressor`, `min_samples_leaf=2`, `max_features=0.3`, `random_state=0`.
Augmentation: chỉ **lật ngang**, nhân đôi dữ liệu (nhãn lật theo: `x_mới = 320 − x`).

Random Forest **không có epoch** — nó không sửa cây cũ mà chỉ trồng thêm cây mới. Nhóm
trồng dần, cứ 10 cây lại đo trên val, và chọn số cây tốt nhất. Sai số val giảm nhanh lúc
đầu rồi gần như phẳng từ khoảng 100 cây (9,52 px) đến 200 cây (9,40 px).

**Độ tin cậy** tính theo mức các cây đồng ý với nhau: `exp(−độ_lệch_chuẩn / 50)`. Các cây
trả lời gần nhau thì gần 1; mỗi cây nói một kiểu thì gần 0. Cách này khác hẳn U-Net —
U-Net lấy giá trị đỉnh bản đồ nhiệt.

## 6.4. Kết quả, và một cái bẫy đã suýt mắc

Mô hình **đem nộp** được train lại trên **cả 8 trận**, vì nhiều dữ liệu hơn thì chạy trên
video lạ sẽ tốt hơn. Nhưng chính vì vậy **không được chấm điểm bản đó**: nó đã học thuộc
cả tran06 lẫn tập test, điểm sẽ thấp giả.

Chúng tôi đã kiểm chứng bằng số. Cùng một tập val tran06:

| Bản Random Forest | Trung vị | < 0,5 m | Xấu nhất |
| :--- | ---: | ---: | ---: |
| Học cả 8 trận (bản đem nộp) | 0,073 m | 96,3 % | 0,97 m |
| **Chỉ học 5 trận train** | **0,179 m** | **88,2 %** | 2,47 m |

Chênh **2,5 lần**. Nếu lấy nhầm con số 0,073 m, báo cáo sẽ kết luận Random Forest chính
xác hơn U-Net — ngược hoàn toàn với sự thật. Mọi con số trong mục 7 đều lấy từ bản chỉ
học 5 trận.

---

# 7. So sánh ba mô hình

Cùng tập val tran06 (246 ảnh), cùng dữ liệu, cùng hàm tiền xử lý, cùng thước đo.
**Cả hai mô hình đều chỉ học 5 trận train.**

| | U-Net | Random Forest | CNN |
| :--- | ---: | ---: | :---: |
| Sai số trung vị | **0,085 m** | 0,179 m | *chưa có* |
| Tỉ lệ sai < 0,5 m | **98,8 %** | 88,2 % | |
| Sai số xấu nhất | 2,02 m | 2,47 m | |
| Kích thước mô hình | 473.569 trọng số, 1,9 MB | 200 cây / 380.560 nút, 10,9 MB | |
| Thời gian một ảnh (CPU) | 33 ms | **4 ms** | |

U-Net chính xác hơn **2,1 lần** ở sai số trung vị, và tỉ lệ đạt dưới 0,5 m cao hơn hẳn
(98,8 % so với 88,2 %). Đổi lại Random Forest chạy **nhanh hơn 8 lần** và đơn giản hơn
nhiều — không cần GPU lúc train, không cần thư viện học sâu.

Vì sao chênh lệch lớn như vậy? Bước rút gọn 112 con số của Random Forest **ném đi cấu
trúc hai chiều của ảnh**: khi gộp cả một cột thành một con số, mô hình không còn phân
biệt được đầu với chân, cũng không phân biệt được chân VĐV A với chân VĐV đối diện lọt
vào mép trên khung cắt. U-Net giữ nguyên ảnh hai chiều suốt quá trình nên không mất
thông tin đó.

Đây chính là điểm mấu chốt của học sâu: thay vì để con người tự nghĩ ra đặc trưng,
**mô hình tự học lấy đặc trưng** từ dữ liệu thô.
