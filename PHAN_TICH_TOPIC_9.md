# Phân tích và giải pháp Topic 9 trên dữ liệu Reuters

## 1 Mục tiêu đồ án

Tên đề tài: **Document Classification System**.



Đồ án giải quyết tình huống một bộ phận nghiên cứu tin tức nhận nhiều tài liệu tiếng Anh, cần nhận diện tất cả chủ đề liên quan và chuyển đến các nhóm chuyên môn. Một tin có thể đồng thời nói về giá dầu và mua bán doanh nghiệp; hệ thống phải có khả năng gửi đến nhiều nhóm, đồng thời giữ lại tài liệu không phù hợp hoặc chưa chắc chắn để con người duyệt.

Phạm vi thực nghiệm gồm baseline chạy CPU và BERT để so sánh, giữ tính đa nhãn của Reuters và xử lý đủ ba thách thức của Topic 9. Dữ liệu Reuters là tin tài chính, vì vậy kết quả thực nghiệm chỉ chứng minh trên loại tài liệu này. Việc áp dụng sang email doanh nghiệp cần dữ liệu và đánh giá mới.

## 2 Yêu cầu chấm điểm cần đáp ứng

Theo DDM501 Final Project, thời gian dự kiến là bốn tuần, nhóm ba đến bốn người; đồ án chiếm 40% điểm môn học. Các trọng số dưới đây thuộc phần Development. Tài liệu không nêu một tỷ lệ gộp Development/Presentation để tự suy ra điểm cuối.

| Hạng mục | Trọng số Development | Bằng chứng cần có |
|---|---:|---|
| Xác định bài toán và yêu cầu | 10% | Bối cảnh, người dùng, use case, yêu cầu chức năng/phi chức năng và mục tiêu đo được |
| Thiết kế kiến trúc | 15% | Sơ đồ thành phần, luồng dữ liệu, quyết định công nghệ và phân tích đánh đổi |
| Triển khai | 40% | ML pipeline 15%, API/Docker/Compose 15%, monitoring 10% |
| Kiểm thử và CI/CD | 15% | Unit, integration, data quality, model validation; CI lint/test/build và quy trình deploy rõ ràng |
| Responsible AI | 10% | Phân tích sai lệch, giải thích dự đoán, quyền riêng tư và tác động đạo đức |
| Tài liệu | 10% | README, hướng dẫn vận hành, OpenAPI, code rõ ràng |

Presentation có trọng số riêng: Problem/Solution 15%, Technical Deep Dive 40%, Responsible AI 15%, Q&A 15%, Live Demo 15%. Thời lượng quy định là 15–20 phút trình bày và 10 phút hỏi đáp. Điểm cá nhân có thể điều chỉnh theo đóng góp; không tạo lịch sử commit hoặc vai trò giả để đáp ứng mục này.

## 3 Phân tích trực tiếp bộ Kaggle đã chọn

Nguồn: [Reuters trên Kaggle](https://www.kaggle.com/datasets/nltkdata/reuters). Đã tải tệp ZIP công khai và kiểm tra nội dung thực tế; số liệu dưới đây là kết quả kiểm tra dữ liệu, chưa phải kết quả mô hình.

| Thuộc tính | Kết quả kiểm tra |
|---|---:|
| Tổng số tài liệu trong một bản corpus | 10.788 |
| Training theo phân hoạch có sẵn | 7.769 |
| Test theo phân hoạch có sẵn | 3.019 |
| Nhãn chủ đề | 90 |
| Tài liệu train có hơn một nhãn | 1.192, tương đương 15,34% |
| Tài liệu test có hơn một nhãn | 436, tương đương 14,44% |
| Nhãn có dưới 10 tài liệu training | 30 |
| Nhãn có dưới 20 tài liệu training | 46 |
| Tài liệu rỗng | 0 |

Một số nhãn phổ biến trong training là earn: 2.877, acq: 1.650, money-fx: 538, grain: 433, crude: 389. Một số nhãn như castor-oil, lin-oil, groundnut-oil chỉ có một mẫu training. Do đó không thể hứa rằng mọi nhãn đều đủ mẫu cho cả train, validation và cross-validation.

Các phát hiện cần xử lý trước khi train:

- ZIP chứa hai bản corpus giống hệt ở `reuters/reuters/` và `reuters/reuters/reuters/`. Chỉ chọn một gốc; quét đệ quy thiếu kiểm soát sẽ đếm gấp đôi dữ liệu.
- `cats.txt` có hai dòng lặp lại nhãn trong chính một tài liệu. Nhãn phải được chuyển thành tập hợp trước khi tạo vector multi-hot.
- Có ba nhóm văn bản trùng hoàn toàn đi qua cả train và test. Nếu chuẩn hóa chữ thường/khoảng trắng thì có sáu nhóm như vậy. Báo cáo benchmark chính thức và phân tích nhạy cảm loại các mẫu test đã xuất hiện trong train phải được tách tên rõ.
- Một số tài liệu trùng văn bản mang bộ nhãn khác nhau. Không gộp rồi lấy hợp nhãn vì như vậy đã thay đổi ground truth. Giữ ID và nhãn riêng, nhưng gom cùng nhóm khi tách fit/validation.
- NLTK đọc Reuters bằng ISO-8859-2. Sau khi đọc đúng mã hóa, hệ thống lưu dạng UTF-8 chuẩn hóa; không bỏ byte lỗi một cách im lặng.

Chi tiết và checksum nằm trong `reports/dataset_audit.json`. README gốc trong corpus nêu việc phân phối cho mục đích nghiên cứu; gói mã không phân phối lại toàn bộ văn bản nguồn. Cách tổ chức nhãn chồng lấp cũng được mô tả trong [tài liệu NLTK](https://www.nltk.org/book/ch02.html#reuters-corpus).

## 4 Phát biểu bài toán

Input là chuỗi văn bản tiếng Anh x. Output là vector 90 chiều y, với y[j] bằng 1 nếu tài liệu có nhãn j. Một tài liệu có thể có nhiều giá trị 1. Bài toán học là tìm f(x) tạo ra 90 điểm sigmoid độc lập; sau đó áp dụng ngưỡng để thu được tập nhãn.

Không dùng softmax một lớp hay argmax làm đầu ra chính. Với ví dụ nhãn `grain`, `corn`, `wheat`, hệ thống cần giữ tất cả nhãn phù hợp. Nếu không nhãn nào qua ngưỡng, tài liệu được chuyển người duyệt; không ép chọn nhãn đứng đầu để che lỗi.

Output nghiệp vụ bổ sung gồm nhóm cha, danh sách hàng đợi nhận tài liệu, trạng thái quyết định, điểm nghi vấn ngoài miền và phiên bản mô hình/taxonomy. Một hàng đợi chỉ nhận một sự kiện cho cùng tài liệu dù nhiều nhãn cùng trỏ về đó.

## 5 Hai phương án và lựa chọn

| Phương án | Điểm mạnh | Đánh đổi |
|---|---|---|
| Chỉ mô hình CPU | Dễ chạy, chi phí thấp, giải thích đặc trưng tuyến tính thuận tiện | Phần Transformer không được thể hiện và khó so sánh khả năng học ngữ cảnh |
| Baseline CPU cộng BERT | Có đối chứng rõ, đáp ứng Transformer, có thể học chung nhãn chủ đề và nhóm cha | Cần GPU cho thí nghiệm BERT đầy đủ, phải đo độ trễ và không mặc định mô hình lớn sẽ tốt hơn |

Đồ án sử dụng phương án thứ hai. Mô hình triển khai cuối cùng được chọn bằng validation và yêu cầu tài nguyên, trước khi mở kết quả test. Không chọn BERT chỉ vì tên mô hình; baseline vẫn là phương án triển khai hợp lệ nếu đáp ứng tốt hơn các ràng buộc.

## 6 Phương pháp đề xuất

### 6.1 Baseline đối chứng

Dùng TF-IDF word unigram/bigram và one-vs-rest Logistic Regression. Mỗi nhãn có một bộ phân loại nhị phân; vì vậy có thể chọn đồng thời nhiều nhãn. So sánh ngưỡng cố định 0,5 với ngưỡng chọn trên validation và ngưỡng theo nhãn có cơ chế fallback cho nhãn quá hiếm.

TF-IDF chỉ được fit trên tập fit; validation/test chỉ transform bằng cùng vectorizer. Các tham số và thứ tự 90 nhãn phải đi cùng model artifact. Đây là đối chứng quan trọng để biết lợi ích tăng thêm của Transformer có xứng đáng với chi phí hay không.

### 6.2 Transformer đa nhãn và phân cấp

Khởi tạo từ `google-bert/bert-base-uncased` tiền huấn luyện. Không dùng checkpoint đã fine-tune Reuters làm kết quả do nhóm tự train. Encoder chia sẻ tạo biểu diễn h cho hai đầu ra: 90 nhãn gốc và các nhóm cha nghiệp vụ.

Loss cơ sở cho nhãn gốc là binary cross-entropy trên logits. Bản cải tiến có thể tăng trọng số nhãn dương hiếm, với trọng số chỉ tính từ tập fit và có giới hạn để tránh mẫu đơn lẻ chi phối. Loss tổng:

`L = L_leaf + alpha * L_parent + beta * L_consistency`

Trong đó parent target được suy ra từ tập nhãn thật của tài liệu; consistency phạt trường hợp điểm con lớn hơn điểm cha tương ứng. Các hệ số là siêu tham số cần chọn trên validation. [Huang et al.](https://aclanthology.org/2021.emnlp-main.643/) nghiên cứu trực tiếp loss cân bằng trên Reuters; đây là cơ sở để xây ablation chứ chưa phải bằng chứng rằng cấu hình của đồ án sẽ cải thiện.

Độ dài tối đa 256 hoặc 512 token, batch size, số epoch và learning rate đều phải ghi lại. P95 số từ của training là 446 theo tokenizer regex dùng trong audit; số từ này không đồng nhất với số subword của BERT. Cần đo tỷ lệ bị cắt token thay vì suy ra từ hai đại lượng khác nhau.

### 6.3 Danh mục phân cấp

Taxonomy của đồ án tổ chức 90 nhãn vào các nhóm Corporate, Energy, Agriculture, Metals, Economy/Finance, Trade/Transport và Other Business. Mapping được lưu cấu hình có phiên bản và phải phủ toàn bộ nhãn. Ví dụ `earn`/`acq` thuộc Corporate, `crude`/`nat-gas` thuộc Energy, `grain`/`wheat`/`corn` thuộc Agriculture.

Đây là taxonomy nghiệp vụ do nhóm thiết kế, không phải cây chuẩn Reuters. Giữ nguyên bộ nhãn gốc khi chấm benchmark. Khi đã dự đoán một nhãn con, API luôn trả cả nhóm cha tương ứng. BERT học thêm đầu ra nhóm cha; baseline dùng closure từ nhãn con. Nhất quán do closure và chất lượng học được phải được báo cáo riêng. [Revisiting HTC](https://aclanthology.org/2024.conll-1.18/) là cơ sở để chú ý cách suy luận và phép đo.

### 6.4 Phát hiện dữ liệu ngoài miền

Hệ thống có một bộ kiểm tra độ gần với các biểu diễn chủ đề đã học, ví dụ cosine similarity lớn nhất với centroid lớp tạo từ TF-IDF training. Ngưỡng chấp nhận được chọn trên validation với ngân sách từ chối nhầm ID rõ ràng. Đây là bộ phát hiện nghi vấn, không phải bảo đảm tuyệt đối.

Phải phân biệt ba trường hợp: tài liệu thuộc miền nhưng khó phân loại; tài liệu chứa chủ đề chưa hỗ trợ; tài liệu từ miền khác. Việc tất cả điểm sigmoid nhỏ chưa đủ chứng minh ngoài miền. [DOC](https://aclanthology.org/D17-1314/) cung cấp động lực cho khả năng từ chối, nhưng đồ án phải mở rộng cách đánh giá cho tài liệu nhiều nhãn.

Vì Reuters không có nhãn OOD, thí nghiệm riêng giữ lại một số topic làm nhãn chưa biết. Tách tập topic OOD dùng hiệu chỉnh khỏi tập topic OOD dùng đánh giá; toàn bộ tài liệu chứa topic bị giữ lại phải bị loại khỏi known training. Tài liệu trộn nhãn known/unknown được báo cáo riêng, không chỉ xóa nhãn unknown rồi đưa văn bản vào train. Kết quả này là mô phỏng chủ đề chưa biết trong Reuters, không được gọi là bằng chứng tổng quát cho email, tiếng Việt hoặc mọi miền ngoài.

### 6.5 Học liên tục có kiểm soát

Luồng triển khai gồm: lưu dự đoán và phiên bản; người dùng xác nhận/sửa nhãn; lưu feedback hợp lệ; xuất dữ liệu được duyệt; huấn luyện challenger bằng dữ liệu cũ và feedback; đánh giá trên validation giữ riêng; chỉ kích hoạt phiên bản mới khi qua cổng kiểm tra. Giữ phiên bản cũ để rollback.

Chặn tài liệu final test bằng cả ID và hash nội dung chuẩn hóa. Không dùng nhãn dự đoán làm nhãn thật. Không lấy final test để làm feedback. Khi chưa có timestamp đáng tin cậy, replay dữ liệu chia lô chỉ là mô phỏng cập nhật, không chứng minh drift theo thời gian thực.

Đây là cơ chế cập nhật dữ liệu/mô hình có giám sát để giải quyết yêu cầu continuous learning ở cấp hệ thống. Mô hình 90 đầu ra chưa tự nhận dạng nhãn mới; muốn thêm nhãn phải đổi schema, cập nhật taxonomy và train lại. Tài liệu [InfoCL](https://aclanthology.org/2023.findings-emnlp.969/) giúp phân biệt cơ chế vận hành này với thuật toán continual learning chuyên biệt.

## 7 Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Reuters ZIP trên Kaggle] --> B[Chọn một corpus và kiểm tra dữ liệu]
    B --> C[Phân hoạch fit và validation theo nhóm văn bản]
    C --> D[Baseline CPU và BERT đa nhãn phân cấp]
    D --> E[Đánh giá validation và lưu MLflow]
    E --> F[Model bundle có phiên bản]
    F --> G[FastAPI nhận văn bản]
    G --> H[Dự đoán nhãn và kiểm tra ngoài miền]
    H --> I[Định tuyến theo taxonomy hoặc chuyển người duyệt]
    I --> J[Feedback có nhãn xác nhận]
    J --> K[Replay và train challenger]
    K --> E
    G --> L[Prometheus và Grafana]
```

Training là tác vụ offline. Serving là API online; giám sát theo dõi số request, lỗi, latency, tỷ lệ review/OOD, phân phối số nhãn và phiên bản. MLflow lưu params, metrics và artifacts. SQLite lưu feedback và sự kiện định tuyến cho demo. Với quy mô lớp học, kiến trúc này đủ tách trách nhiệm mà chưa cần Kafka hoặc Kubernetes.

Docker Compose vận hành các dịch vụ API, MLflow, Prometheus, Grafana và Alertmanager. Cần có health checks và lưu dữ liệu qua volumes. Các cổng demo mặc định chỉ bind localhost. Sơ đồ là thiết kế mục tiêu; trạng thái đã chạy thật được ghi riêng trong báo cáo kiểm chứng.

## 8 Chiến lược thực nghiệm

Giữ nguyên 3.019 tài liệu test chính thức. Tách fit/validation chỉ trong 7.769 tài liệu training, theo nhóm hash văn bản và cân bằng đa nhãn. Bảo đảm mỗi nhãn có ít nhất một mẫu fit; không hứa mọi nhãn đều có mẫu validation. Ngưỡng cho nhãn thiếu hỗ trợ validation phải dùng fallback đã quy định trước.

Các cấu hình cần so sánh trên cùng manifest:

| Mã | Cấu hình | Câu hỏi kiểm chứng |
|---|---|---|
| B0 | TF-IDF + OVR LR, ngưỡng 0,5 | Mức đối chứng đơn giản là bao nhiêu? |
| B1 | Cùng baseline, ngưỡng validation | Điều chỉnh ngưỡng giúp bao nhiêu khi giữ nguyên mô hình? |
| T0 | BERT + BCE nhãn gốc | Biểu diễn Transformer có tăng hiệu quả so baseline không? |
| T1 | T0 + trọng số/loss cân bằng | Nhãn hiếm có cải thiện, nhãn phổ biến có giảm không? |
| T2 | T1 + đầu ra cha và consistency | Cấu trúc phân cấp bổ sung có lợi ích sau khi cố định các yếu tố khác không? |
| T3 | Cấu hình được chọn + bộ từ chối | Độ chính xác định tuyến đổi thế nào theo tỷ lệ tự động xử lý? |

Để diễn giải tác động riêng của hierarchy, nên có thêm đối chứng T0+hierarchy nếu tài nguyên cho phép. Nếu chỉ chạy T0/T2 thì phải nói đó là cải tiến kết hợp, không khẳng định nguyên nhân riêng từng thành phần.

Đo micro-F1, macro-F1 trên đủ 90 nhãn, samples-F1, exact-set accuracy, Hamming loss và per-label support. Macro-F1 phải ghi quy ước zero_division. Hamming loss thấp có thể do đa số giá trị trong vector 90 chiều là 0, vì vậy không dùng riêng chỉ số này làm thành công.

Báo cáo thêm parent-F1, tỷ lệ vi phạm phân cấp trước/sau closure, F1 theo nhóm tần suất định nghĩa từ fit, tỷ lệ văn bản bị cắt token, thời gian train, dung lượng artifact và p50/p95 inference trên phần cứng thực tế. OOD đo AUROC, AUPR với OOD là lớp dương, tỷ lệ từ chối nhầm ID và hành vi với tài liệu mixed. Chất lượng phân loại và chất lượng quyết định từ chối phải được tách ra.

Mục tiêu cải tiến có thể đặt là macro-F1 cao hơn baseline hai điểm phần trăm, micro-F1 không giảm quá một điểm phần trăm, với ngân sách tài nguyên cho demo. Đây là mục tiêu để quyết định, không phải kết quả đã đạt. Không suy diễn tiết kiệm chi phí nghiệp vụ khi chưa đo người dùng thực tế.

Kết quả đo và trạng thái thí nghiệm thực tế được ghi trong `reports/RESULTS.md`; không điền bảng bằng số kỳ vọng. Những kết quả BERT chưa chạy trên GPU phải giữ trạng thái chưa thực nghiệm.

## 9 Responsible AI và kiểm thử

Reuters không cung cấp thuộc tính nhân khẩu đáng tin cậy để đo fairness theo giới tính/chủng tộc của người dùng. Nhóm có thể đo chênh lệch hiệu năng theo nhãn phổ biến/hiếm, độ dài tài liệu và nhóm chủ đề; phải gọi đó là phân tích sai lệch hiệu năng, chưa phải bằng chứng công bằng nhân khẩu.

Baseline giải thích bằng đóng góp TF-IDF nhân hệ số theo nhãn; bổ sung LIME hoặc SHAP như đường giải thích riêng. Với BERT cần dùng phương pháp phù hợp và kiểm tra độ ổn định; không gọi attention hay từ được tô màu là bằng chứng nhân quả. Độ trễ giải thích được đo riêng.

Không ghi nguyên văn tài liệu vào log/Prometheus. Không dùng document ID hoặc nội dung làm nhãn metric vì vừa tăng cardinality vừa lộ dữ liệu. Phân biệt quyền gửi feedback với quyền vận hành/retrain nếu đưa ra môi trường nhiều người dùng. Hệ thống demo định tuyến cục bộ, không tự gửi email thật.

Kiểm thử cần bắt được việc đọc trùng corpus, lặp label, lỗi encoding, singleton mất khỏi fit, duplicate lọt qua fit/validation, vectorizer fit vào test, sai thứ tự nhãn, con không có cha, OOD/low-confidence bị ép route, feedback từ test và lỗi phiên bản model. API cần test đầu vào rỗng, quá dài, thiếu model, payload không hợp lệ và phản hồi hợp lệ đa nhãn. Mục tiêu coverage theo rubric là trên 80%; con số thực tế phải lấy từ lần chạy kiểm thử.

## 10 Kế hoạch bốn tuần và cách trình bày

| Tuần | Kết quả cần có |
|---|---|
| 1 | Chốt bài toán, khảo sát nghiên cứu, audit dữ liệu, manifest split và baseline đầu tiên |
| 2 | BERT, loss/threshold ablation, taxonomy và thí nghiệm OOD độc lập |
| 3 | API, Docker Compose, MLflow, monitoring, feedback và retrain gate |
| 4 | Chạy các phép đo còn thiếu, kiểm thử, Responsible AI, báo cáo và diễn tập demo/QA |

Nếu nhóm bốn người: một người phụ trách data/baseline; một người BERT/hierarchy; một người API/deployment; một người monitoring/testing và điều phối tài liệu. Nếu nhóm có ba thành viên, các nhiệm vụ kiểm thử và giám sát được phân bổ theo từng phần của hệ thống. Mỗi thành viên kiểm tra mã có công cụ hỗ trợ và ghi rõ phần đóng góp thực tế.

Demo nên thể hiện tài liệu đa nhãn, cây danh mục, quyết định ngoài miền/chuyển người duyệt, giải thích nhãn, feedback, một lần chạy cập nhật mô hình có gate, rollback và dashboard. Không tạo sẵn kết quả giả để mô phỏng một lần train thành công.

## 11 Đối chiếu nội dung với đề cương báo cáo

Abstract chỉ viết các thành tựu đã đo; phần chưa làm là hướng phát triển, không ghi thành kết quả. Introduction trình bày nhu cầu định tuyến nhiều nhãn và khó khăn nhãn hiếm. Related Works tổng hợp nhóm mô hình văn bản, mô hình đa nhãn, phân cấp, open-world và học liên tục; danh mục 18 bài trong `docs/LITERATURE.md` là điểm bắt đầu để đọc sâu.

Proposed Solution trình bày sơ đồ tổng quan, input/output từng thành phần, loss, taxonomy, ngưỡng, OOD và feedback loop. Experiment Results dùng bảng so sánh cùng split và các ablation, cộng môi trường/seed/cấu hình. Deployment trình bày data pipeline, API, Docker, CI/CD, dashboard, alert và rollback. Kết luận trả lời mục tiêu nào đạt, đánh đổi nào còn tồn tại.

Dòng “I–IV: Pilot; V: MVP” trong outline chưa được đánh số tương ứng rõ. Không dùng dòng này để tự bỏ phần Deployment hoặc Experiment Results vì tài liệu Final Project đã yêu cầu rõ cả hai.

## 12 Đóng góp có thể bảo vệ và giới hạn

Đóng góp phù hợp môn học là một hệ thống có thể tái lập, nhận diện đúng bài toán 90 nhãn, phát hiện và kiểm soát lỗi dữ liệu thực tế, so sánh baseline/Transformer công bằng, tổ chức danh mục phân cấp có phiên bản, bổ sung đường từ chối được đo và cập nhật mô hình từ phản hồi có cổng kiểm tra. Đây là đóng góp kỹ thuật và thực nghiệm của nhóm; không tự tuyên bố phát minh một thuật toán BERT mới hoặc vượt state of the art.

Các giới hạn phải giữ khi báo cáo: corpus cũ và tiếng Anh; nhãn rất hiếm; taxonomy do nhóm xây dựng; OOD ban đầu là mô phỏng; feedback loop không chứng minh mọi dạng continual learning; dữ liệu đã xuất hiện công khai nên không thể bảo đảm pretrained language model chưa từng thấy; kết quả enterprise email cần kiểm chứng riêng. Các thí nghiệm GPU, Compose và CI từ xa chỉ được đánh dấu hoàn thành sau khi chạy thực tế.
