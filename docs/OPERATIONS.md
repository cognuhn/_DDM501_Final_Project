# Hướng dẫn vận hành demo

## Chuẩn bị

Cài đúng Python và dependencies theo README, tải Reuters ZIP, chạy prepare, train và đánh giá validation. Các lệnh đầy đủ ở [CLI.md](CLI.md). Giữ một bản artifact bất biến đã biết hoạt động. Khi thử lại, chọn version/thư mục mới.

## Kiểm tra API

Mở `/` để dùng giao diện demo: phân loại văn bản, xem nhãn/nhóm/hàng đợi và gửi nhãn đã được người duyệt xác nhận. Phản hồi chỉ đi vào quy trình offline; không cập nhật model tự động. `/health` cho biết tiến trình hoạt động. `/ready` chỉ thành công khi model sẵn sàng. `/docs` là OpenAPI. `/metrics` phục vụ Prometheus. Thử một tài liệu tài chính, tài liệu nhiều chủ đề và tài liệu nghi vấn ngoài miền. Không xem một ví dụ thuận lợi là phép đo hiệu quả mô hình.

## Monitoring và cảnh báo

Dashboard theo dõi tốc độ quyết định routing, tốc độ feedback, latency suy luận trong tiến trình và tỷ lệ chuyển người duyệt/OOD. `up` chỉ cho biết Prometheus lấy được `/metrics`, không xác nhận model sẵn sàng; kiểm tra `/ready` riêng. Hiện chưa có bộ đếm HTTP error rate, phân phối nhãn hoặc model-version metric. Ngưỡng alert ban đầu là cấu hình demo cần hiệu chỉnh sau load test. Cảnh báo dựa trên quá ít request phải tránh tạo kết luận thống kê sai. Xác nhận Alertmanager nhận rule và trạng thái alert bằng demo có kiểm soát trước khi thuyết trình.

F1 cần nhãn xác nhận; khi chưa có chỉ được theo dõi phân phối/score proxy. Không ghi văn bản, email hoặc document ID vào label của Prometheus. SQLite có chứa nội dung feedback; đặt trên máy local của nhóm và quản lý tệp theo nhu cầu thực tế.

## Cập nhật mô hình

1. Nhận và kiểm tra nhãn do người duyệt xác nhận. Một bài có thể có nhiều nhãn.
2. Export feedback hợp lệ. Dữ liệu final test/validation phải bị từ chối bằng ID/hash; rejected-OOD không trở thành vector toàn số 0 để train.
3. Train challenger trên fit cũ và feedback, giữ replay để tránh chỉ học dữ liệu mới.
4. So sánh challenger với incumbent trên validation chưa dùng làm feedback. Giữ nguyên quy tắc gate đã định trước; không dùng kết quả final test để chọn.
5. Activate version mới chỉ khi qua gate. Với Python local, đặt `REUTERS_ARTIFACT=artifacts/active.json` rồi khởi động lại API. Với Compose, đặt `REUTERS_ARTIFACT=/app/artifacts/active.json` và chạy `docker compose up -d --force-recreate api` để đổi từ baseline mặc định sang pointer đã mount. Kiểm tra `/ready` và version trong smoke request.
6. Nếu có lỗi, dùng rollback pointer và khởi động lại API (`docker compose restart api` nếu đã cấu hình target pointer); giữ log/version để điều tra. Pointer lưu đường dẫn tương đối tính từ thư mục chứa pointer, nên có thể chuyển toàn bộ cây artifact giữa host/container. Giữ các version được tham chiếu trong cùng cây thư mục. Gate chấp nhận incumbent là pointer, nhưng audit gate vẫn gắn với canonical path và digest tại thời điểm đánh giá: nếu di chuyển artifact trước activation thì chạy gate lại.

Gate hiện kiểm tra ID và normalized content hash của validation, chưa có digest ràng buộc nhãn validation. Giữ prepared data ở chế độ chỉ đọc; sửa nhãn ngoài ý muốn vẫn là giới hạn được công bố của quy trình local.

Không đặt endpoint chạy lệnh shell hoặc nhận đường dẫn tùy ý cho retraining. Tệp gate chỉ dùng nội bộ bởi người vận hành; không nhận gate từ người dùng không tin cậy. Nếu cần truy cập nhiều người dùng, phải bổ sung phân quyền và kiểm thử tương ứng trước khi mở ra ngoài.

## Docker và CI/CD

Compose cần Docker Engine, model artifact có sẵn và quyền truy cập cổng local. Chạy `docker compose config` để kiểm tra cấu hình trước khi lên dịch vụ. CI lint/test/build giúp phát hiện lỗi; deploy workflow cần môi trường đích và secrets thật. Một workflow chưa chạy không phải bằng chứng deployment đã thành công.

Trạng thái GPU, Docker, workflow từ xa và bộ giải thích optional được ghi trong `reports/RESULTS.md`. Chỉ gạch hoàn thành checklist khi đã có bằng chứng chạy thật.
