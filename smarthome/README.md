# Smart Home IoT — Dashboard 3 Cột & Dự Báo AI (PyQt5 + PyTorch LSTM)

Ứng dụng desktop viết bằng **Python** và **PyQt5**, bố trí theo **giao diện Dashboard 3 cột trực quan** trên cùng một màn hình (kèm tab chuyển sang trang Dự báo AI ở thanh tiêu đề trên cùng):

1. **Cột 1 — Điều khiển 3 thiết bị (3 nút bấm)**:
   - **Đèn chiếu sáng** (`Phím [1]`)
   - **Quạt thông gió** (`Phím [2]`)
   - **Máy điều hòa** (`Phím [3]`)
   - Mỗi thẻ có công tắc gạt mượt (`ToggleSwitch`), biểu tượng vector, nút **BẬT (ON)** / **TẮT (OFF)** độc lập, thao tác nhanh **Bật tất cả / Tắt tất cả**, và **nhật ký hoạt động** gọn.
2. **Cột 2 — Thời tiết & Độ ẩm (Real-time)**:
   - 4 thẻ KPI: **Nhiệt độ** (°C, cảnh báo ngưỡng `33°C`), **Độ ẩm không khí** (%), **Áp suất khí quyển** (hPa), **Trạng thái thời tiết** kèm nhiệt độ cảm nhận.
   - Điều khiển chu kỳ cập nhật (`0.5s / 1.0s / 2.0s`), nút **Tạm dừng / Tiếp tục**, **Đặt lại**, và khung **Gợi ý điều khiển** theo thời tiết.
3. **Cột 3 — Biểu đồ trực quan**:
   - Mặc định hiển thị biểu đồ **Thời gian thực: Nhiệt độ & Độ ẩm** đồng bộ trực tiếp với Cột 2.
   - Hỗ trợ chuyển sang biểu đồ **Dữ liệu mẫu / CSV**, **Tương quan (Scatter + đường xu hướng)**, và **Phân bố dữ liệu (Histogram)**, cùng các nút **Tải CSV**, **Mẫu mới**, **Xuất CSV** và dải thống kê `TB / Min / Max`.
4. **Tab Dự báo AI (ML & LSTM)**:
   - So sánh **PyTorch LSTM**, **Random Forest** và **Ridge Regression** (scikit-learn), huấn luyện trên luồng nền (`QThread`) với thanh tiến độ, bảng đánh giá (`MAE`, `RMSE`, `R²`), biểu đồ dự báo tương lai và đường cong `Training Loss`.

## Cấu trúc thư mục

```text
smarthome/
├── main.py                      # Điểm khởi chạy ứng dụng (High-DPI)
├── app.py                       # Cửa sổ chính MainWindow + Top Header Bar + QStackedWidget
├── widgets.py                   # ToggleSwitch, DeviceIcon, DeviceCard, MetricCard, MplCanvas
├── data_manager.py              # Sinh dữ liệu thời tiết, EnvironmentDataStore, RealtimeSimulator
├── ml_engine.py                 # Ridge, Random Forest (scikit-learn) & LSTM (PyTorch)
├── pages/
│   ├── __init__.py
│   ├── dashboard_page.py        # Trang chính: Dashboard 3 cột (Thiết bị | Thời tiết | Biểu đồ)
│   └── ml_page.py               # Tab phụ: Dự báo ML & LSTM
├── tests/
│   ├── test_app.py              # Kiểm thử tích hợp giao diện 3 cột & ML/LSTM
│   └── test_ml_engine.py        # Kiểm thử sinh dữ liệu & mô hình ML/LSTM
├── requirements.txt
└── README.md
```

## Cài đặt & Chạy ứng dụng

### Dùng `uv` (khuyến nghị)

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe numpy pandas scikit-learn matplotlib PyQt5
.\.venv\Scripts\python.exe main.py
```

## Định dạng file CSV đầu vào

File CSV mã hóa UTF-8 cần ít nhất **20 dòng** và tối thiểu **1 cột dữ liệu số** (ví dụ `timestamp,temperature,humidity,pressure`). Khi tải CSV mới ở Cột 3, dữ liệu sẽ tự động đồng bộ sang tab **Dự báo AI (ML & LSTM)**.

## Chạy kiểm thử tự động

```powershell
$env:QT_QPA_PLATFORM="offscreen"
$env:QT_QPA_FONTDIR="C:\Windows\Fonts"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
