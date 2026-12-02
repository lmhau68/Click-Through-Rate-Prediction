# 🚀 Hệ Thống Dự Đoán Tỷ Lệ Nhấp Chuột (CTR Prediction)

Dự án học máy (Machine Learning) nhằm mục đích phân tích và dự đoán khả năng một người dùng sẽ nhấp vào quảng cáo (Click-Through Rate). Hệ thống không chỉ dừng lại ở bước huấn luyện mô hình (Model Training) mà còn được đóng gói hoàn chỉnh thành một Web API độc lập, đi kèm với giao diện người dùng trực quan.

## 🛠️ Công Nghệ Sử Dụng (Tech Stack)

*   **Trí tuệ nhân tạo (AI Core):** `Python`, `Scikit-Learn`, `Pandas`, `Seaborn`.
*   **Back-end & API:** `FastAPI`, `Uvicorn`, `Pydantic`.
*   **Front-end (Giao diện):** `HTML5`, `CSS3`, `JavaScript` (Vanilla, Fetch API).
*   **Đóng gói mô hình:** `joblib`.

---

## 📁 Cấu Trúc Thư Mục (Project Structure)

Dự án được tổ chức theo chuẩn kiến trúc phần mềm, phân tách rõ ràng giữa môi trường nghiên cứu (Jupyter Notebook) và môi trường triển khai thực tế (Production).

```text
Click_Through_Rate_Prediction/
│
├── api/                     # Chứa mã nguồn khởi chạy máy chủ API
│   └── app.py               # File chính của FastAPI, định nghĩa Endpoints
│
├── data/                    # Thư mục chứa tập dữ liệu
│   ├── raw/                 # Dữ liệu nguyên bản (ad_10000records.csv)
│   └── processed/           # Dữ liệu đã tiền xử lý (ctr_cleaned.csv)
│
├── frontend/                # Thư mục chứa Giao diện người dùng
│   └── index.html           # Trang web tĩnh dùng để kiểm thử mô hình
│
├── models/                  # Nơi lưu trữ các tệp trọng số mô hình đã huấn luyện
│   ├── random_forest_ctr.pkl
│   └── scaler.pkl           
│
├── src/                     # Mã nguồn lõi (AI Core)
│   └── models/
│       ├── predict_model.py # Xử lý dữ liệu chuẩn hóa và gọi mô hình suy luận
│       └── train_model.py   # Script huấn luyện tự động
│
├── notebooks/
│   ├── Exploratory/
│   │   └── 1.0-data-exploration.ipynb  # Tiền xử lý dữ liệu, tạo scaler.pkl và ctr_cleaned.csv
│   └── Modeling/
│       └── 2.0-model-training.ipynb    # Thử nghiệm 1-5 và các phân tích bổ sung (số liệu của báo cáo)
│
├── reports/                 # results.json và biểu đồ (figures/) do notebook 2.0 tạo ra
│
├── README.md                # Tài liệu hướng dẫn dự án
└── requirements.txt         # Danh sách các thư viện cần thiết
```

---

## 📊 Kết Quả Huấn Luyện (Model Performance)

Sau quá trình khám phá dữ liệu (EDA) và thực nghiệm đánh giá đa chiều với 3 thuật toán phân lớp phổ biến (Logistic Regression, Naive Bayes, Random Forest), hệ thống lựa chọn **Random Forest đã tinh chỉnh siêu tham số** làm động cơ cốt lõi. Cấu hình (`n_estimators=300`, `max_depth=12`, `min_samples_leaf=3`, `max_features=0.6`) được tìm bằng RandomizedSearchCV (kiểm định chéo 5 lần trên tập huấn luyện) và nằm trong `src/models/train_model.py`.

**Đánh giá trên tập kiểm thử độc lập (2.000 mẫu):**

| Mô hình | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.712 | 0.697 | 0.774 |
| Gaussian Naive Bayes | 0.712 | 0.683 | 0.776 |
| Random Forest mặc định (mô hình cơ sở) | 0.783 | 0.776 | 0.856 |
| **Random Forest tinh chỉnh (triển khai)** | **0.801** | **0.790** | **0.877** |

*   🏆 **Mô hình triển khai:** Random Forest tinh chỉnh, accuracy `80.1%`, F1-Score `0.79`. Kiểm định chéo 5 lần cho accuracy `0.791 ± 0.006`; khác biệt so với Random Forest mặc định có ý nghĩa thống kê (McNemar, p = 0.008).
*   **Ưu điểm:** xử lý được quan hệ phi tuyến giữa tuổi và hành vi nhấp; việc giới hạn độ sâu và kích thước lá làm giảm rõ hiện tượng quá khớp (chênh lệch train–test từ 18.2 xuống 7.0 điểm phần trăm) và cải thiện chất lượng xác suất.
*   **Lưu ý:** mô hình dùng 300 cây nên mỗi lần suy luận chậm hơn bản mặc định (khoảng 30 ms so với 12 ms trên máy kiểm thử). Tập dữ liệu có nhiều bản ghi trùng lặp nên điểm số hơi lạc quan; chi tiết trong báo cáo (mục 4.4).
*   **Tái lập số liệu:** chạy `notebooks/Modeling/2.0-model-training.ipynb` (Thử nghiệm 1-5 và các phân tích bổ sung).

## ⚙️ Hướng Dẫn Cài Đặt & Khởi Chạy (Installation & Running)

Vì các tệp trọng số mô hình (Model Artifacts) không được lưu trữ trực tiếp trên mã nguồn GitHub, bạn cần thực hiện tuần tự các bước dưới đây để tải dữ liệu, tự huấn luyện lại lõi AI và khởi chạy hệ thống trên máy cá nhân (Localhost). Yêu cầu: Python 3.9+.

### Bước 1: Sao chép dự án và Tạo môi trường ảo

Mở Terminal / Command Prompt và chạy các lệnh sau để tải mã nguồn và tạo môi trường ảo (giúp cô lập thư viện):

```bash
# Clone dự án về máy
git clone https://github.com/lmhau68/Click-Through-Rate-Prediction
cd Click_Through_Rate_Prediction

# Khởi tạo môi trường ảo có tên là venv
python -m venv venv

# Kích hoạt môi trường ảo
# Đối với Windows:
.\venv\Scripts\activate
# Đối với macOS/Linux:
source venv/bin/activate
```

### Bước 2: Cài đặt thư viện phụ thuộc

Khi môi trường ảo đã được kích hoạt (có chữ `(venv)` ở đầu dòng lệnh), tiến hành cài đặt các gói thư viện cần thiết:

```bash
pip install -r requirements.txt
```

### Bước 3: Chuẩn bị dữ liệu gốc

1. Truy cập Kaggle và tải tệp Dataset gốc của bài toán Click-Through Rate.
2. Đảm bảo tệp có tên `ad_10000records.csv` (đúng tên mà notebook `1.0` đọc).
3. Đặt tệp dữ liệu này vào thư mục `data/raw/` trên máy tính của bạn.

### Bước 4: Tiền xử lý dữ liệu (Data Preprocessing)

Thực hiện bước này để làm sạch dữ liệu và xuất ra tệp dữ liệu chuẩn bị cho huấn luyện. 
Nếu dùng VS Code, bạn làm theo hướng dẫn sau:
1. Đảm bảo đã cài đặt 2 extension: **Python** và **Jupyter** của Microsoft.
2. Mở file `1.0-data-exploration.ipynb` trong thư mục `notebooks/Exploratory/`.
3. Nhìn lên góc trên cùng bên phải, nhấp vào **Select Kernel** -> **Python Environments** -> Chọn đúng môi trường ảo `venv` (`.\venv\Scripts\python.exe`).
4. (Nếu VS Code yêu cầu cài đặt gói `ipykernel` ở góc dưới bên phải, hãy bấm **Install**).
5. Bấm nút **Run All** ở thanh công cụ trên cùng để chạy toàn bộ file. Kết quả sẽ tạo ra một tệp dữ liệu sạch (VD: `ctr_cleaned.csv`).

### Bước 5: Huấn luyện lõi AI (Model Training)

Mở lại Terminal (đảm bảo vẫn đang ở môi trường `(venv)`), chạy lệnh sau để tiến hành huấn luyện AI:

```bash
python src/models/train_model.py
```

* **Kiểm tra:** Terminal sẽ in ra Accuracy (`80.10%`), F1-Score (`0.7896`) và ROC-AUC (`0.8766`); nếu số liệu khác, hãy kiểm tra lại phiên bản scikit-learn trong `requirements.txt`. Hãy mở thư mục `models/` ra kiểm tra, nếu thấy xuất hiện 2 tệp `random_forest_ctr.pkl` và `scaler.pkl` là bạn đã sở hữu trọn bộ lõi AI thành công!
* **Lưu ý:** tệp `scaler.pkl` do notebook `1.0` tạo ở Bước 4; `train_model.py` chỉ tạo `random_forest_ctr.pkl`.

### Bước 6: Khởi chạy Máy chủ API (Backend)

Lúc này, hệ thống đã sẵn sàng. Chạy lệnh sau trên Terminal để khởi động máy chủ FastAPI:

```bash
uvicorn api.app:app --reload
```

* **Kiểm tra:** Nếu Terminal hiện `Uvicorn running on http://127.0.0.1:8000`, server đã chạy thành công. Hãy giữ nguyên Terminal này.

### Bước 7: Khởi chạy Giao diện người dùng (Frontend)

Mở thêm một cửa sổ **Terminal 2** mới (vẫn kích hoạt `venv`), chạy lệnh thiết lập máy chủ web tĩnh:

```bash
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

* **Sử dụng:** Giữ phím `Ctrl` và click vào đường link `http://127.0.0.1:5500/` trên Terminal để mở trang Giao diện dự đoán trên trình duyệt web của bạn và bắt đầu trải nghiệm.

---

## 🔌 Hướng Dẫn Sử Dụng API (API Usage)

Hệ thống cung cấp một Endpoint RESTful API, cho phép các nền tảng khác (Web, Mobile App, CRM) gọi mô hình Học máy để lấy dự đoán mà không cần thông qua giao diện frontend.

* **Endpoint:** `/api/predict`
* **Method:** `POST`
* **Content-Type:** `application/json`

### 1. Cấu trúc Dữ liệu Đầu vào (Request Body)

Dữ liệu gửi lên phải tuân thủ nghiêm ngặt định dạng JSON với 5 trường thông số:

```json
{
  "time_spent": 65,     
  "age": 35,               
  "income": 60000,       
  "internet_usage": 120,
  "gender": 0              
}
```
*(Ghi chú: `gender` quy ước 0: Nữ, 1: Nam. Giao diện web giới hạn `time_spent` và `internet_usage` tối đa 1440 phút và `age` từ 1 đến 120. API kiểm tra kiểu dữ liệu và các ràng buộc `time_spent >= 0`, `age > 0` (số nguyên), `income >= 0`, `internet_usage >= 0`, `gender` thuộc {0, 1}; API **chưa** áp cận trên cho các trường này.)*

### 2. Ví dụ Gọi API bằng cURL

Bạn có thể test trực tiếp API từ Terminal:

```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/api/predict' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "time_spent": 100,
  "age": 20,
  "income": 70000,
  "internet_usage": 200,
  "gender": 0
}'
```

### 3. Cấu trúc Kết quả Trả về (Response)

**Trường hợp 1: Thành công (HTTP 200 OK)**
Mô hình chạy thành công sẽ trả về dự đoán phân lớp và tỷ lệ xác suất:

```json
{
  "status": "success",
  "click_prediction": 0,    // 0: Không click, 1: Có click quảng cáo
  "probability": 10.69   // XÁC SUẤT CLICK (tính theo %), không phải độ tin cậy của nhãn
}
```

**Trường hợp 2: Lỗi Dữ liệu (HTTP 422 Unprocessable Entity)**
Nếu truyền dữ liệu sai kiểu hoặc vi phạm ràng buộc (ví dụ `age` bằng 0), hệ thống Pydantic sẽ chặn lại và báo lỗi:

```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": ["body", "age"],
      "msg": "Input should be greater than 0",
      "input": 0
    }
  ]
}
```

**Trường hợp 3: Thiếu tệp mô hình (HTTP 503)**
Nếu chưa có `models/random_forest_ctr.pkl` hoặc `models/scaler.pkl`, API trả về mã 503 kèm thông báo nêu rõ tệp bị thiếu.