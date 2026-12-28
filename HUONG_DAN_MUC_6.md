# Hướng dẫn làm mục 6: Lọc quỹ đạo và Heatmap

**Gửi:** Tùng, Thanh Phong · **Bàn giao:** Tú, 28/12/2026 · **Hạn nộp:** 22h ngày 29/12

---

## 0. Tóm tắt

Mục 6 có hai nửa:

| Nửa | Tình trạng |
| :--- | :--- |
| **Vẽ heatmap** | **Đã xong.** Nằm trong `heatmap_bev.py`, chạy ổn, không phải sửa gì |
| **Lọc quỹ đạo** | **Chưa có một dòng code nào.** Đây là việc của hai bạn |

Vậy nên hướng dẫn này chủ yếu nói về lọc quỹ đạo. Phần heatmap chỉ cần đọc để hiểu mà viết báo cáo.

---

## 1. Lọc quỹ đạo là gì, vì sao cần

### Vấn đề

Cả ba model (Random Forest, CNN, U-Net) đều nhìn **từng khung hình riêng lẻ**. Đoán xong khung này là quên sạch, sang khung sau đoán lại từ đầu, không nhớ khung trước vận động viên đứng ở đâu.

Hậu quả: thỉnh thoảng model bám nhầm vào một vệt sáng nào đó (bóng đổ, logo đài truyền hình, khán giả mặc áo trắng) và nhả ra một điểm cách vị trí thật vài mét. Một điểm sai như vậy đi thẳng vào heatmap.

Nhìn riêng một tấm ảnh thì **không có cách nào biết là sai**. Nhưng nếu xâu chuỗi các khung lại thì thấy ngay: con người không thể dịch chuyển 20 m/s.

### Đã có bộ lọc độ tin cậy rồi, sao chưa đủ?

`chay_video.py` hiện đã bỏ những khung model tự báo là không chắc (`TIN_CAY = 0.5`). Nhưng Tú đã đo trên clip 2 phút (600 khung):

| | Số lượng |
| :--- | ---: |
| Khung bị loại bởi ngưỡng độ tin cậy 0,5 | 11 |
| Cặp khung có tốc độ di chuyển vượt 7 m/s | 8 |
| **Vừa vượt tốc độ, vừa bị độ tin cậy loại** | **0** |

**Không chồng lấn một trường hợp nào.** Hai bộ lọc bắt hai loại lỗi khác hẳn nhau:

- Độ tin cậy bắt lỗi *"model tự biết mình không chắc"*
- Lọc quỹ đạo bắt lỗi *"model rất chắc nhưng sai về mặt vật lý"*

Loại thứ hai nguy hiểm hơn vì nó lọt qua hết. Ví dụ thật: Tú chạy thử trên một clip lạ, ba khung liền model bám vào **logo TikTok** đang trôi ở góc màn hình, độ tin cậy 0,60 — vượt ngưỡng 0,5, **được tính vào heatmap**. Tốc độ suy ra là 21,4 m/s rồi 24,1 m/s.

Với **CNN** thì càng quan trọng: `predict_cnn.py` luôn trả độ tin cậy bằng 1.0, nên ngưỡng `TIN_CAY` hoàn toàn vô tác dụng với CNN. Lọc quỹ đạo là tuyến phòng thủ **duy nhất**.

---

## 2. Số liệu đã đo sẵn — đừng đo lại

Tú đã đo tốc độ di chuyển giữa hai khung liên tiếp trên `video/thu_2phut.mp4`, 600 khung, 599 cặp, dùng model U-Net:

| Phân vị | Tốc độ |
| ---: | ---: |
| 50 % | 1,59 m/s |
| 75 % | 2,50 m/s |
| 90 % | 3,29 m/s |
| 95 % | 3,86 m/s |
| **99 %** | **8,31 m/s** |
| Cao nhất | 16,88 m/s |

Có một **chỗ gãy rõ rệt**: 95 % số cặp nằm dưới 3,86 m/s, rồi nhảy vọt lên 8,31 ở phân vị 99. Khoảng giữa gần như trống — đó chính là ranh giới tự nhiên giữa *di chuyển thật* và *đoán sai*.

Số cặp bị đánh dấu theo từng ngưỡng:

| Ngưỡng | Số cặp bị đánh dấu | Tỉ lệ |
| ---: | ---: | ---: |
| 5 m/s | 10 | 1,7 % |
| **7 m/s** | **8** | **1,3 %** |
| 10 m/s | 4 | 0,7 % |

**Chọn 7 m/s.** Căn cứ: vận động viên cầu lông đỉnh cao di chuyển khoảng 5–6 m/s lúc bật lao; Usain Bolt chạy 12 m/s. Ngưỡng 7 m/s nằm giữa, đủ rộng để không loại oan người đang chạy thật, đủ chặt để bắt lỗi. Mất 1,3 % dữ liệu để bỏ những điểm sai cả mét — rất đáng.

Hai bảng này **đưa thẳng vào báo cáo được**.

---

## 3. Việc cần làm, theo thứ tự

Làm từng bước, mỗi bước kiểm tra xong mới sang bước sau.

### Bước 1 — Lưu thêm thời gian và độ tin cậy *(5 phút)*

Hiện `chay_video.py` chỉ lưu toạ độ, vứt mất thời gian và độ tin cậy. Mà **bộ lọc cần cả ba**: không có thời gian thì không tính được tốc độ.

May là hai thứ đó đã được tính sẵn rồi, ở dòng gán `nay`:

```python
nay = (x, y, tin_cay, i / fps)      # da co du 4 so
```

**Sửa dòng `kq["diem_px"].append(...)`**, bỏ đi chữ `[:2]`:

```python
kq["diem_px"].append(nay)           # truoc la nay[:2]
```

**Sửa kèm dòng vẽ heatmap dần trên cửa sổ** (dòng có `thu_cao(draw_heatmap(...))`), nếu không sẽ lỗi ngay, vì `image_to_court` chỉ nhận toạ độ:

```python
heatmap = thu_cao(draw_heatmap(image_to_court(H, [d[:2] for d in kq["diem_px"]])))
```

**Sửa kèm dòng vẽ heatmap cuối cùng** trong hàm `main` tương tự.

*Kiểm tra:* chạy `python chay_video.py video/thu_2phut.mp4`, chương trình vẫn ra heatmap y như trước, không lỗi.

---

### Bước 2 — Cắt quỹ đạo thành từng đoạn tại chỗ chuyển cảnh *(20 phút)*

`claude.md` mục 5.4 ghi: *"Không nối qua chỗ chuyển cảnh."*

Vì sao: khi truyền hình cắt sang cận cảnh rồi quay lại, có thể đã trôi qua 10 giây. Lúc đó vận động viên ở đâu cũng hợp lệ. Nối hai đầu lại rồi tính tốc độ là **vô nghĩa** — sẽ ra 30 m/s và bộ lọc loại nhầm một điểm hoàn toàn đúng.

**Cách nhận biết mà không phải viết thêm gì:** chương trình đoán đều đặn 5 lần mỗi giây, tức cứ **0,2 giây** một điểm. Nếu hai điểm liên tiếp trong danh sách cách nhau **hơn 0,3 giây**, chắc chắn ở giữa đã có khung bị bỏ — hoặc vì cận cảnh, hoặc vì độ tin cậy thấp. Cả hai trường hợp đều nên cắt.

```python
def cat_doan(diem, khe_toi_da=0.3):
    """Cat danh sach diem thanh cac doan lien tuc.
    diem: list (x, y, tin_cay, giay) da sap theo thoi gian."""
    doan, hien_tai = [], [diem[0]]
    for truoc, sau in zip(diem, diem[1:]):
        if sau[3] - truoc[3] > khe_toi_da:   # co khung bi bo o giua -> cat
            doan.append(hien_tai)
            hien_tai = []
        hien_tai.append(sau)
    doan.append(hien_tai)
    return doan
```

*Kiểm tra:* in ra số đoạn và độ dài từng đoạn. Tổng số điểm của mọi đoạn phải bằng đúng số điểm ban đầu.

Tú đã chạy thử hàm này: trên `thu_2phut.mp4` ra **10 đoạn**, dài nhất 212 điểm, ngắn nhất 4 điểm. Lưu ý clip này **không có cận cảnh nào** (cả 600 khung đều qua được `frame_score`), nên 10 đoạn đó sinh ra từ 11 khung bị độ tin cậy loại. Chạy trên một trận đầy đủ sẽ ra nhiều đoạn hơn hẳn.

---

### Bước 3 — Bộ lọc tốc độ, bản đơn giản *(30 phút)*

Làm bản này trước cho chắc, rồi mới nâng cấp ở bước 4.

Trong mỗi đoạn, đi từ đầu đến cuối, tính tốc độ từ điểm đã giữ gần nhất sang điểm đang xét. Vượt 7 m/s thì bỏ điểm đang xét.

```python
import numpy as np

NGUONG_TOC_DO = 7.0          # m/s, xem bang phan vi o muc 2

def loc_toc_do(doan_met):
    """doan_met: list (x_met, y_met, giay) trong MOT doan lien tuc.
    Tra ve danh sach diem giu lai."""
    giu = [doan_met[0]]
    for d in doan_met[1:]:
        truoc = giu[-1]
        quang_duong = np.hypot(d[0] - truoc[0], d[1] - truoc[1])
        thoi_gian = d[2] - truoc[2]
        if quang_duong / thoi_gian <= NGUONG_TOC_DO:
            giu.append(d)
        # vuot nguong -> bo diem nay, diem sau se so voi `truoc` cu
    return giu
```

> **Lưu ý quan trọng:** phải lọc **bằng mét, không phải bằng pixel**. Sân nhìn nghiêng nên 1 pixel ở cuối sân xa ứng với nhiều mét hơn 1 pixel ở cuối sân gần. Đổi sang mét bằng `image_to_court(H, diem)` trước rồi mới lọc.

*Kiểm tra:* in ra số điểm bị loại. Tú đã chạy thử: trên `thu_2phut.mp4` loại **8 điểm, tức 1,4 %**. Nếu loại mất 20–30 % là có lỗi — nhiều khả năng quên đổi sang mét, hoặc quên cắt đoạn ở bước 2.

> **Thứ tự chạy rất quan trọng.** Phải lọc theo `TIN_CAY` **trước**, rồi mới cắt đoạn và lọc tốc độ. Tú đã thử cả hai thứ tự: chạy đúng thứ tự thì ra 10 đoạn và loại 8 điểm; chạy sai thứ tự (cắt đoạn trước) thì chỉ ra **1 đoạn** và loại 10 điểm. Lý do: điểm bị `TIN_CAY` loại để lại một khe thời gian, mà khe đó chính là dấu hiệu để cắt đoạn — lọc sau thì mất dấu.

---

### Bước 4 — Nâng lên thành bài toán Search *(nếu còn thời gian)*

Bước 3 đã bắt được lỗi, nhưng nó là thuật toán **tham lam** (greedy), không phải Search. Mà `claude.md` mục 5.4 yêu cầu rõ:

> Mỗi vị trí khả nghi là một **state**, chi phí = khoảng cách di chuyển + độ không chắc chắn, tìm đường rẻ nhất bằng **Uniform Cost Search** hoặc **A\***.

Đây mới là chỗ ăn điểm với thầy, vì nó nối thẳng vào bài Search đã học.

**Ý tưởng:** thay vì xét từng điểm rồi vứt điểm xấu, hỏi một câu lớn hơn — *"trong tất cả các đường đi khả dĩ qua cả đoạn này, đường nào rẻ nhất?"*

Đặt bài toán:

| Thành phần | Nội dung |
| :--- | :--- |
| **State** | `(chỉ số khung, giữ hay bỏ điểm của khung đó)` |
| **Hành động** | sang khung kế tiếp, chọn giữ hoặc bỏ |
| **Chi phí giữ → giữ** | `khoảng_cách_mét + (1 − độ_tin_cậy)`, cộng thêm phạt rất lớn (ví dụ 100) nếu tốc độ vượt 7 m/s |
| **Chi phí bỏ một khung** | một số cố định, ví dụ 0,5 — để chương trình không bỏ bừa |
| **Đích** | hết đoạn |

Rồi chạy Uniform Cost Search (hàng đợi ưu tiên, lấy state rẻ nhất ra trước) để tìm đường rẻ nhất. Đường đó chính là quỹ đạo hợp lý nhất.

**Một điểm hay cho báo cáo:** Search chỉ phát huy khi mỗi khung có **nhiều hơn một ứng viên** — nếu chỉ có một thì không có gì để chọn.

| Model | Cho nhiều ứng viên được không |
| :--- | :--- |
| U-Net | **Được** — bản đồ nhiệt có thể lấy 3 đỉnh sáng nhất thay vì 1 |
| Random Forest | **Được** — 200 cây cho 200 vị trí, gom cụm lại |
| CNN | **Không** — mạng chỉ nhả ra đúng một cặp `x, y` |

Nếu không kịp làm phần nhiều ứng viên thì cứ để một ứng viên mỗi khung, bài toán rút lại thành *"giữ khung nào, bỏ khung nào"* — **vẫn là bài toán tìm đường đi ngắn nhất**, vẫn giải bằng UCS, vẫn viết vào báo cáo được.

*Kiểm tra:* chạy cả bước 3 và bước 4 trên cùng một video, so số điểm giữ lại. Hai bản phải cho kết quả gần giống nhau (chênh vài điểm). Chênh nhiều là một trong hai bản có lỗi.

---

## 4. Cắm vào `chay_video.py` chỗ nào

Trong hàm `main`, hiện đang là:

```python
heatmap = draw_heatmap(image_to_court(H, diem_px))
```

Sửa thành đại ý như sau:

```python
diem_loc = []
for doan in cat_doan(diem_px):                      # buoc 2
    met = image_to_court(H, [d[:2] for d in doan])  # doi sang met TRUOC khi loc
    doan_met = [(m[0], m[1], d[3]) for m, d in zip(met, doan)]
    diem_loc += loc_toc_do(doan_met)                # buoc 3
heatmap = draw_heatmap([(d[0], d[1]) for d in diem_loc])
```

**Để nguyên heatmap vẽ dần trên cửa sổ — đừng lọc ở đó.** Lý do: lúc đang chạy chưa biết điểm sau là gì nên không tính được tốc độ về phía trước. Heatmap trên cửa sổ chỉ để xem cho vui; heatmap **cuối cùng** mới là sản phẩm, và chỉ chỗ đó cần lọc.

Nên in thêm một dòng vào phần thống kê cuối, cạnh dòng *"Bo, model khong chac"*:

```python
print(f"Bo, quy dao vo ly         : {len(diem_px) - len(diem_loc)}")
```

> Hướng dẫn này cố ý **không ghi số dòng**, vì `chay_video.py` còn đang được sửa (Tú vừa thêm phần chọn model nên số dòng đã lệch một lần rồi). Tìm theo nội dung dòng cho chắc.

Nên để bộ lọc trong **một file riêng**, ví dụ `loc_quy_dao.py`, rồi `chay_video.py` chỉ `import`. Dễ kiểm tra riêng, và cả ba model dùng chung một bộ lọc y hệt — đúng yêu cầu *"cách chấm điểm phải giống hệt"*.

---

## 5. Phần heatmap — đã xong, chỉ cần hiểu để viết báo cáo

Nằm trong `heatmap_bev.py`, hai hàm:

**`image_to_court(H, điểm_pixel)`** — đổi điểm trên ảnh sang toạ độ mét trên sân, bằng ma trận homography nghịch đảo. Chỉ đúng với điểm **nằm trên mặt sân** — đó chính là lý do model phải tìm chân chứ không tìm đầu.

**`draw_heatmap(điểm_mét, sigma=0.30)`** — bốn bước:

```python
for x, y in points_m:
    acc[v, u] += 1                              # 1. dem so lan vao moi o
acc = cv2.GaussianBlur(acc, (0,0), sigma * PX)  # 2. lam mo
acc /= acc.max()                                # 3. chuan hoa ve 0-1
color = cv2.applyColorMap(...)                  # 4. to mau
```

Ba câu hỏi thầy có thể hỏi, và câu trả lời:

**Vì sao phải làm mờ?** Mỗi vị trí chỉ là một pixel. Không làm mờ thì ra một đám chấm rời rạc, không đọc được gì. Làm mờ biến các điểm rời thành **mật độ liên tục**. Chọn σ = 0,3 m vì nó xấp xỉ bề ngang một bàn chân — tức là nói *"vận động viên đã đứng quanh đây"*, chứ không khẳng định chính xác từng centimet.

**Vì sao phải chuẩn hoá?** Để video 5 phút và video 20 phút cho ra thang màu như nhau. Không chuẩn hoá thì video dài hơn sẽ đỏ hơn, dù phân bố vị trí y hệt.

**Vì sao có lề 1,5 m quanh sân?** Vận động viên hay chạy ra ngoài vạch để đỡ cầu.

Thông số: `PX = 60` pixel mỗi mét, `MARGIN = 1.5` m, ảnh ra 546 × 984 pixel.

---

## 6. Viết mục 6 của báo cáo

Đề xuất bố cục, khoảng **1,5 trang** (cả báo cáo giới hạn 10 trang):

| Tiểu mục | Nội dung |
| :--- | :--- |
| 6.1 | Vì sao cần lọc — dùng **bảng hai bộ lọc không chồng lấn** ở mục 1, kèm ví dụ logo TikTok |
| 6.2 | Đặt thành bài toán Search: state, hành động, chi phí, UCS |
| 6.3 | Ngưỡng 7 m/s — dùng **bảng phân vị tốc độ** ở mục 2 |
| 6.4 | Không nối qua chỗ chuyển cảnh |
| 6.5 | Vẽ heatmap: đếm → làm mờ → chuẩn hoá |
| 6.6 | Heatmap là một phân phối xác suất |

Về **6.6**: sau khi chia cho tổng, heatmap **chính là một phân phối xác suất** trên mặt sân. Từ đó tính ra được những con số có ý nghĩa thể thao, ví dụ *"vận động viên ở nửa sân trái 54 % thời gian"* hoặc *"38 % thời gian ở cuối sân"*. Trong xác suất, đó gọi là **marginal** — cộng dồn theo một chiều để bỏ bớt chiều kia. Thêm hai, ba câu như vậy là báo cáo chạm được mảng Xác suất đã học, gần như miễn phí.

---

## 7. Coi là xong khi nào

- [ ] `python chay_video.py video/thu_2phut.mp4` chạy không lỗi, in thêm dòng *"Bo, quy dao vo ly"*
- [ ] Số điểm bị loại vào khoảng **1–2 %**, không phải 20 %
- [ ] Trên `thu_2phut.mp4` khớp với kết quả mẫu ở mục 9
- [ ] Chạy thử trên một clip có lỗi rõ (Tú có `trantest.mp4`), xác nhận điểm sai đã bị loại
- [ ] Bộ lọc nằm trong file riêng, cả ba model gọi chung một hàm
- [ ] Viết xong mục 6 báo cáo, có hai bảng số liệu
- [ ] Ghi vào `NHAT_KY.md` theo mẫu: **Vấn đề → Các lựa chọn → Chọn gì, vì sao → Kết quả → Sai ở đâu, sửa thế nào → Bài học**

---

## 8. Chỗ dễ sai

| Sai | Hậu quả |
| :--- | :--- |
| Lọc bằng **pixel** thay vì mét | Sân nhìn nghiêng, 1 pixel ở cuối sân xa ứng với nhiều mét hơn ở sân gần. Loại nhầm một bên sân |
| Quên **cắt đoạn** ở chỗ chuyển cảnh | Nối qua một đoạn replay 10 giây, ra tốc độ 30 m/s, loại oan điểm đúng |
| Lọc cả heatmap vẽ dần trên cửa sổ | Lúc đang chạy chưa biết điểm sau, không tính được tốc độ |
| Mỗi model một bộ lọc khác nhau | Vi phạm *"cách chấm điểm phải giống hệt"*, bảng so sánh ba model mất giá trị |
| Dùng `>=` thay `>` khi so sánh khe thời gian | 0,2 giây là khoảng cách bình thường, sẽ cắt đoạn ở mọi điểm |

---

## 9. Kết quả mẫu để đối chiếu

Tú đã chạy bước 2 và bước 3 trên `video/thu_2phut.mp4` với model U-Net. Hai bạn làm xong nên ra đúng những con số này:

```
Qua frame_score          : 600
Con lai sau TIN_CAY=0,5  : 589  (bo 11)
So doan cat ra           : 10
Do dai doan: dai nhat 212, ngan nhat 4, so doan chi 1 diem: 0

Bo, quy dao vo ly        : 8 diem (1,4%)
Tong con lai ve heatmap  : 581/600 (97%)
```

Lệch vài điểm thì không sao (cách làm tròn, cách chọn điểm mốc có thể khác chút). Lệch hàng chục điểm là có lỗi ở đâu đó.

Con số **8 điểm** này trùng khớp với 8 cặp vượt 7 m/s trong bảng ở mục 2 — và như mục 1 đã nêu, **cả 8 điểm đó đều có độ tin cậy ≥ 0,5**, tức là ngưỡng `TIN_CAY` không bắt được điểm nào trong số đó. Đây là bằng chứng mạnh nhất để viết vào báo cáo.

---

Có gì không rõ thì hỏi Tú, đừng đoán.
