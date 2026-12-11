## Nghiên cứu tình huống
### 1. Bài toán kinh doanh (Problem)
Dự đoán những khách hàng viễn thông có khả năng rời bỏ dịch vụ (Customer Churn), giúp doanh nghiệp nhận diện sớm nhóm khách hàng có nguy cơ rời bỏ và triển khai các chiến lược giữ chân khách hàng phù hợp.

### 2. Dữ liệu (Data)
Sử dụng bộ dữ liệu về tình trạng rời bỏ của khách hàng viễn thông, bao gồm các thông tin như:
- Loại hợp đồng (Contract).
- Dịch vụ Internet (Internet Service).
- Phương thức thanh toán (Payment Method).
- Thời gian sử dụng dịch vụ (Tenure).
- Chi phí hàng tháng (Monthly Charges).
- Tổng chi phí sử dụng dịch vụ (Total Charges).
- Tình trạng khách hàng cao tuổi (Senior Citizen).

Dữ liệu được lưu trữ cục bộ nhằm hỗ trợ quá trình huấn luyện mô hình có thể tái lập.

### 3. Xây dựng mô hình (Model)
- **Thuật toán:** Random Forest Classifier.
- **Tiền xử lý dữ liệu:** Sử dụng Scikit-learn Pipeline để xử lý các đặc trưng dạng số và dạng phân loại.
- **Đầu ra:** Dự đoán tình trạng rời bỏ dịch vụ (Churn / No Churn) và xác suất khách hàng có khả năng rời bỏ.

### 4. Đánh giá mô hình (Model Evaluation)
Kết quả đánh giá mô hình:

| Chỉ số đánh giá | Kết quả |
|---|---:|
| Accuracy (Độ chính xác) | 0.7679 |
| F1-score | 0.5184 |
| ROC-AUC | 0.8020 |

Các chỉ số được tính toán trong quá trình huấn luyện và lưu tại `artifacts/metrics.json`.

### 5. Triển khai mô hình (Deployment)
Mô hình sau khi huấn luyện được triển khai thông qua REST API sử dụng **FastAPI**, đóng gói bằng Docker và đưa lên môi trường Render.

Các đường dẫn truy cập:

- **Mã nguồn dự án (GitHub):** https://github.com/dung210402/p1_churn
- **Tài liệu API (Swagger UI):** https://p1-churn-1-0-1.onrender.com/docs
- **Kiểm tra trạng thái API:** https://p1-churn-1-0-1.onrender.com/health
- **API dự đoán khách hàng rời bỏ:** https://p1-churn-1-0-1.onrender.com/predict
- **API trả về chỉ số đánh giá mô hình:** https://p1-churn-1-0-1.onrender.com/metrics

  <img width="1920" height="1080" alt="Screenshot (366)" src="https://github.com/user-attachments/assets/61daf0a2-2957-4c40-8cc4-4806cbb3f0b0" />
<img width="1920" height="1080" alt="Screenshot (367)" src="https://github.com/user-attachments/assets/44413f78-4f38-4a5a-bbaa-f57a52fdb947" />
<img width="1920" height="1080" alt="Screenshot (368)" src="https://github.com/user-attachments/assets/246141aa-1fb9-4122-8ccb-f4d98459a833" />
<img width="1920" height="1080" alt="Screenshot (369)" src="https://github.com/user-attachments/assets/4f18cfea-17e8-4b0a-bad4-1bde2eda3faa" />


