# 📈 ATR + MACD Portfolio Optimization Web App (Streamlit)

Ứng dụng web tương tác xây dựng bằng **Streamlit** giúp nghiên cứu, tối ưu hóa và backtest danh mục đầu tư cổ phiếu theo chiến lược **ATR + MACD → Top N → Phân bổ tỷ trọng có giới hạn** (từ notebook `ATR+MACD_MAX_SHARPE_RATIO_.ipynb`).

## ✨ Tính năng chính

- **Đa dạng nguồn dữ liệu**:
  - Tự động nạp file `HOSE_2020_2023.csv` nếu có sẵn trong thư mục repo.
  - Cho phép tải lên file CSV dữ liệu cổ phiếu riêng (kèm tùy chọn file lịch sử thành viên Universe `date,ticker`).
  - Hỗ trợ chế độ **Dữ liệu giả định (DEMO)** để chạy thử ngay cả khi chưa có CSV.
- **Tái lập chính xác kết quả notebook gốc & mở rộng linh hoạt**:
  - Chỉ báo **ATR%** (làm mượt Wilder) và **MACD Histogram chuẩn hóa** (`hist / close`).
  - Hỗ trợ 4 phương pháp phân bổ tỷ trọng:
    1. `Score Weight` *(mặc định — khớp chính xác notebook gốc)*
    2. `Max Sharpe Ratio` *(tối ưu hóa SLSQP với ma trận hiệp phương sai Ledoit-Wolf)*
    3. `Minimum Variance` *(Ledoit-Wolf)*
    4. `Equal Weight` *(đối chứng)*
  - Tùy chọn tính ATR theo `Open/Close` *(mặc định khớp notebook)* hoặc `High/Low` thực tế khi CSV có đủ cột OHLC.
  - Tùy chọn loại bỏ `VNINDEX` khỏi danh mục giao dịch (vẫn giữ làm đường đối chứng Buy & Hold trên biểu đồ).
  - Tùy chọn tần suất tái cân bằng: Hàng tháng *(mặc định)*, Hàng quý hoặc Hàng năm.
- **Mô phỏng backtest thực tế & kiểm thử chặt chẽ**:
  - Tín hiệu cuối ngày `T`, khớp lệnh giá `Open` phiên kế tiếp `T+1` (chống look-ahead bias).
  - Giải phương trình tiền mặt sau phí bằng `brentq` để đảm bảo không âm tiền mặt.
  - Không khớp lệnh vào các phiên `volume = 0` (hoãn tái cân bằng nếu mã đang giữ mất thanh khoản).
  - Tích hợp bảng **kiểm thử tính toàn vẹn** tự động (tương đương cell assert trong notebook).
- **Trực quan hóa tương tác (Plotly)**:
  - Đường cong vốn ngoài mẫu (Base 100) & Drawdown (%) so sánh với Equal Weight và VNINDEX.
  - Cơ cấu tỷ trọng kỳ cuối (Bar + Donut chart) và lịch sử dịch chuyển tỷ trọng qua các kỳ.
  - So sánh tỷ trọng của cả 4 phương pháp tại cùng ngày tín hiệu cuối.
  - Biểu đồ phân tán Rủi ro–Lợi nhuận & Heatmap cho **Grid Search** trên tập Training.
  - Công cụ soi biểu đồ Giá + ATR% + MACD cho từng cổ phiếu kèm dấu mốc lệnh BUY/SELL.
- **Xuất báo cáo một chạm**:
  - Tải file Excel đầy đủ **12 sheets** (`ATR_MACD_Portfolio_Results.xlsx`) giống hệt notebook gốc.
  - Tải riêng `test_weights.csv` và `test_trades.csv`.

## 📁 Cấu trúc thư mục khi đưa lên GitHub

```text
trading-app/
├── app.py                  # Mã nguồn chính của ứng dụng Streamlit
├── requirements.txt        # Danh sách thư viện cần cài đặt
├── README.md               # Tài liệu hướng dẫn sử dụng & deploy
└── HOSE_2020_2023.csv      # (Khuyến nghị) Dữ liệu cổ phiếu để app tự động nạp
```

> **Lưu ý về file dữ liệu:** File `HOSE_2020_2023.csv` (~8 MB) hoàn toàn nằm dưới giới hạn 100 MB của GitHub, vì vậy bạn có thể tải trực tiếp lên cùng thư mục với `app.py`. Nếu không muốn công khai dữ liệu, chỉ cần tải 3 file `app.py`, `requirements.txt`, `README.md` — người dùng có thể upload CSV trực tiếp trên giao diện web hoặc chạy chế độ **DEMO**.

## Định dạng dữ liệu CSV yêu cầu

File CSV cần có các cột (không phân biệt chữ hoa/thường):

| Cột | Bắt buộc | Mô tả |
| --- | --- | --- |
| `date` | Có | Ngày giao dịch (hỗ trợ `%m/%d/%Y`, `%Y-%m-%d`, `%d/%m/%Y` hoặc tự động nhận diện) |
| `ticker` | Có | Mã cổ phiếu (ví dụ: `VCB`, `FPT`, `VOS`) |
| `adj_open`, `adj_close` | Có (nếu bật giá điều chỉnh) | Giá mở/đóng cửa điều chỉnh |
| `open`, `close` | Có (nếu tắt giá điều chỉnh) | Giá mở/đóng cửa gốc |
| `adj_high`, `adj_low` / `high`, `low` | Tùy chọn | Dùng để tính ATR theo OHLC thực tế |
| `volume` | Tùy chọn | Dùng kiểm tra phiên không có giao dịch (`volume = 0`) |

## 💻 Chạy thử trên máy cá nhân (Local)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy ứng dụng
streamlit run app.py
```

Trình duyệt sẽ tự động mở tại `http://localhost:8501`.

## ☁️ Hướng dẫn Deploy lên Streamlit Community Cloud

1. Tạo một repository mới trên [GitHub](https://github.com/new) (chọn Public hoặc Private).
2. Tải lên 3 file: `app.py`, `requirements.txt`, `README.md` (và `HOSE_2020_2023.csv` nếu muốn app mở sẵn dữ liệu HOSE).
3. Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub.
4. Nhấn **New app** → chọn:
   - **Repository**: repo bạn vừa tạo
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Nhấn **Deploy!** và chờ vài phút để hệ thống cài đặt thư viện từ `requirements.txt` và khởi chạy web app.

## 📊 Kết quả đối chiếu mặc định trên `HOSE_2020_2023.csv`

Khi giữ nguyên thiết lập mặc định (`Score Weight`, tái cân bằng hàng tháng, ATR từ Open/Close, Grid Search 49 cấu hình, phí `0.15%` mỗi chiều):

- **Training:** `2021-01-04` → `2022-12-30` | **Test (OOS):** `2023-01-03` → `2023-12-29`
- **Cấu hình tối ưu (khóa từ Training):** `atr_period=10`, `macd=(12, 26, 9)`, `weight_atr=0.3`, `max_weight=0.20`, `lookback=63`
- **Test Score Weight (OOS):** Return `18.37%` | CAGR `18.61%` | Vol `32.08%` | Sharpe `0.6927` | MDD `-21.63%`
- **Test Equal Weight (OOS):** Return `17.70%` | CAGR `17.93%` | Vol `35.09%` | Sharpe `0.6460` | MDD `-26.44%`

## ⚠️ Miễn trừ trách nhiệm

Dự án chỉ phục vụ mục đích nghiên cứu, học tập và minh họa định lượng. Mô phỏng chưa phản ánh đầy đủ lô giao dịch thực tế, biên độ trần/sàn, thuế, độ trượt giá và chu kỳ thanh toán. **Không sử dụng kết quả giả lập làm khuyến nghị đầu tư tài chính.**
