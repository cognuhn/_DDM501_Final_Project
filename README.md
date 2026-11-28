# Document Classification System

Hệ thống phục vụ đồ án DDM501: phân loại văn bản tiếng Anh đa nhãn, danh mục nghiệp vụ phân cấp, phát hiện đầu vào nghi vấn ngoài miền và cập nhật mô hình từ nhãn do người duyệt xác nhận. Có baseline CPU và đường huấn luyện BERT trên Kaggle GPU.

Đọc [phân tích đề tài](PHAN_TICH_TOPIC_9.md) để hiểu bài toán, phương pháp, yêu cầu của đề tài và kế hoạch thực nghiệm. Đọc [kết quả thực tế](reports/RESULTS.md) để phân biệt phần đã chạy với phần cần thực nghiệm tiếp.

## Dữ liệu và phương pháp

Nguồn duy nhất cho benchmark chính là [nltkdata/reuters](https://www.kaggle.com/datasets/nltkdata/reuters): 10.788 tài liệu, 90 nhãn, 7.769 training và 3.019 test. Một tài liệu có thể có nhiều nhãn. ZIP có hai bản corpus giống nhau; loader chọn một bản và giữ nguyên ID/split. Dataset gốc không được đưa vào gói phát hành.

Baseline dùng TF-IDF và one-vs-rest Logistic Regression. BERT dùng encoder tiền huấn luyện, đầu ra sigmoid cho nhãn chủ đề, đầu ra nhóm cha và loss nhất quán. Taxonomy nghiệp vụ là cấu hình của đồ án, không phải cây nhãn chuẩn Reuters. OOD được đánh giá bằng một protocol giữ lại topic độc lập; không gán kết quả này thành khả năng phát hiện mọi miền bên ngoài.

## Cài đặt

Yêu cầu Python 3.12. Chạy từ thư mục chứa README này:

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -e . -r requirements-dev.txt
```

Trên Linux/Kaggle, kích hoạt bằng `source .venv/bin/activate` hoặc dùng Python của notebook. Baseline không cần torch. Các thư viện BERT và MLflow được tách thành tệp yêu cầu riêng; xem [lệnh đầy đủ](docs/CLI.md).

Tải dữ liệu từ link Kaggle bằng giao diện Download; giữ tệp ZIP nguyên gốc. Ví dụ lưu ở `data/raw/reuters.zip`. Không cần giải nén toàn bộ corpus trước khi chạy loader.

```powershell
python -m reuters_system prepare --archive data/raw/reuters.zip --out data/prepared --seed 42
python -m reuters_system train --data data/prepared --out artifacts/baseline-v1 --version baseline-v1
python -m reuters_system evaluate --artifact artifacts/baseline-v1 --data data/prepared --split test --out reports/baseline_test.json
```

Chỉ chạy evaluation final test sau khi đã cố định cấu hình và ngưỡng trên validation. Không liên tục điều chỉnh theo kết quả test. Các thư mục artifact đầu ra cần là thư mục mới để giữ tính bất biến.

## Chạy API và demo

```powershell
$env:REUTERS_ARTIFACT='artifacts/baseline-v1'
$env:REUTERS_DB='data/events.sqlite3'
python -m uvicorn reuters_system.api:app --host 127.0.0.1 --port 8000
```

Mở giao diện demo tại [http://127.0.0.1:8000/](http://127.0.0.1:8000/) khi API đang chạy. Dán nội dung, xem nhãn nhiều chủ đề, nhóm cha và hàng đợi; tài liệu cần xem xét có thể được người duyệt gửi phản hồi từ cùng trang. Phản hồi chỉ được lưu để đánh giá/retrain offline, không tự thay model. API OpenAPI nằm tại [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs); các endpoint chính là `POST /v1/classify`, `POST /v1/feedback`, `/health`, `/ready` và `/metrics`. Hệ thống chỉ mô phỏng hàng đợi nội bộ, không gửi email thật.

Các lệnh OOD, feedback, retrain, activation, rollback, benchmark và BERT nằm trong [CLI.md](docs/CLI.md). Notebook profiling dữ liệu chạy với NLTK Reuters nằm ở `notebooks/01_data_profiling.ipynb`; baseline Colab đa nhãn ở `notebooks/02_baseline_training.ipynb`; fine-tune Transformer qua Colab GPU ở `notebooks/03_bert_colab.ipynb`. Gói mã nguồn nhẹ để chạy Colab là [document-classification-system-colab-source.zip](document-classification-system-colab-source.zip); gói bàn giao có source, reports và model artifacts là [document-classification-system-project.zip](document-classification-system-project.zip). Cả hai gói không chứa Reuters thô, môi trường ảo hoặc cache. Notebook Kaggle cũ vẫn ở `notebooks/Reuters_BERT_Kaggle.ipynb`. BERT-base chưa được coi là đã train cho đến khi notebook Colab chạy và lưu báo cáo.

## Kiểm thử và vận hành

```powershell
python -m pytest --cov=reuters_system --cov-report=term-missing
python -m ruff check src tests
docker compose up --build
```

Compose chỉ chạy được khi máy có Docker Engine và đã có model artifact phù hợp. CI kiểm tra mã và build; workflow deploy phải có host/environment/secrets thật để triển khai. Không đánh đồng tệp workflow với một lần CI/CD đã chạy từ xa.

## Tài liệu trong gói

- [Kiến trúc và các đánh đổi](ARCHITECTURE.md)
- [18 nghiên cứu tham khảo và phân tích áp dụng](docs/LITERATURE.md)
- [Data card](docs/DATA_CARD.md) và [Model card](docs/MODEL_CARD.md)
- [Hướng dẫn vận hành](docs/OPERATIONS.md)
- [Checklist nộp và demo](docs/SUBMISSION_CHECKLIST.md)
- [Phân công nhóm cần điền theo thực tế](CONTRIBUTING.md)

## Phạm vi sử dụng

Đây là dự án nghiên cứu/giảng dạy. Kết quả trên Reuters chưa chứng minh độ chính xác với email nội bộ, tiếng Việt hoặc dữ liệu hiện tại. README của corpus ghi mục đích phân phối nghiên cứu; ghi nhận nguồn dữ liệu khi nộp bài. Các dịch vụ demo mặc định chạy local; cần cấu hình truy cập và vận hành riêng trước khi chia sẻ ra môi trường nhiều người dùng.
