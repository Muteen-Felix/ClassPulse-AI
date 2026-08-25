# ClassPulse AI — Case Study kỹ thuật

> **Mã nguồn thuộc chương trình đào tạo nên không thể công khai. Tài liệu này mô tả thiết kế và các quyết định kỹ thuật do tôi đảm nhiệm.**
>
> Không có đoạn mã, secret, dữ liệu sinh viên hay tài sản nội bộ nào của dự án được đưa vào repo này. Mọi con số dưới đây là kết quả đo thật trên môi trường phát triển, được trích lại từ báo cáo đánh giá nội bộ.

---

## 1. Bài toán và người dùng

Trong một lớp học đông, giảng viên **không thể biết ngay** khái niệm nào cả lớp đang mắc. Tín hiệu về sự khó hiểu tồn tại rải rác — câu hỏi trong chat, mức tự đánh giá, kết quả quiz — và thường chỉ lộ ra khi chấm bài kiểm tra. Lúc đó đã lỡ nhịp dạy: giảng viên đã đi qua chủ đề đó từ hai tuần trước.

**ClassPulse AI** là dashboard realtime giúp giảng viên phát hiện **ngay trong buổi học** khái niệm nào cả lớp đang gặp khó.

| Người dùng | Nhu cầu | Hệ thống đáp ứng bằng |
|---|---|---|
| **Giảng viên** | Biết *ngay trong buổi* nên dừng lại giảng lại chỗ nào | Heatmap khái niệm theo thời gian thực + alert kèm bằng chứng tổng hợp + gợi ý can thiệp |
| **Trợ giảng** | Theo dõi cùng bức tranh với giảng viên | Cùng dashboard, phân quyền theo vai trò giảng dạy |
| **Sinh viên** | Hỏi mà không sợ bị đánh giá cá nhân | Ẩn danh ở cấp lớp — hệ thống **không bao giờ** chấm điểm cá nhân sinh viên |

### Ba ràng buộc định hình toàn bộ thiết kế

1. **Ẩn danh cấp lớp là bắt buộc, không phải tính năng thêm.** Không projection nào mang định danh sinh viên ra khỏi backend. Mọi aggregate dưới ngưỡng k-anonymity (mặc định 5 sinh viên) bị suppress hoàn toàn.
2. **AI không được bịa khái niệm ngoài syllabus.** Nếu câu hỏi không map được vào syllabus của chính lớp đó, hệ thống báo *"chủ đề chưa ánh xạ"* thay vì ép gán vào khái niệm gần nhất.
3. **Con người quyết định, không phải AI.** Alert không bao giờ tự đóng. Giảng viên confirm / reject / unsure — và chính vòng phản hồi đó là nguồn nhãn để đo Precision/Recall của hệ thống.

---

## 2. Kiến trúc hệ thống

### 2.1 Tổng quan

```mermaid
flowchart LR
    subgraph Client
        SV["Sinh viên<br/>câu hỏi · tự đánh giá · quiz"]
        GV["Giảng viên<br/>dashboard realtime"]
    end

    subgraph Backend["Backend — FastAPI (async)"]
        API["REST API<br/>ingest + read model"]
        WS["WebSocket<br/>envelope v1"]
        OBW["Outbox worker<br/>(background)"]
        PROJ["Projection service<br/>derive-on-read"]
    end

    subgraph Agent["LangGraph Agent"]
        A1["normalize"] --> A2["map_to_concept<br/>(RAG + topic guard)"]
        A2 --> A3["cluster"] --> A4["score"] --> A5["suggest (LLM)"] --> A6["privacy_guardrail"]
    end

    subgraph Data["PostgreSQL 16 + pgvector"]
        EV[("events")]
        OB[("event_outbox")]
        VEC[("concept_embeddings")]
        SNAP[("concept_window_snapshots")]
    end

    SV -->|POST event| API
    API -->|1 transaction| EV
    API -->|1 transaction| OB
    OB --> OBW --> Agent
    A2 <--> VEC
    Agent --> SNAP
    SNAP --> PROJ --> WS --> GV
    GV -->|confirm / reject / unsure| API
```

### 2.2 Ba tính chất bất biến

| Tính chất | Cách hiện thực | Vì sao |
|---|---|---|
| **Một đường ghi duy nhất** | Mọi event đi qua đúng một hàm ghi → bảng `events` **và** `event_outbox` trong **cùng một transaction** → worker nền tiêu thụ. Không đường nào gọi Agent bên trong request. | Agent gọi LLM mất 47–93s. Nếu nằm trong request path, sinh viên gửi câu hỏi sẽ treo gần hai phút. Transactional outbox cho ghi **durable** mà vẫn trả về tức thì. |
| **Một đường đọc duy nhất** | Mọi read model (REST, WebSocket, view sinh viên, report) dựng bởi một `ProjectionService`, derive tại thời điểm đọc. Không có store thứ hai. | Không thể có tình trạng "dashboard nói A, report nói B". Chỉ có một nơi để sửa khi logic hiển thị đổi. |
| **Ẩn danh cấp lớp** | `actor_user_id` không bao giờ rời backend; k-anonymity mặc định 5 áp ở node cuối của Agent graph. | Là ràng buộc sản phẩm, nên đặt ở tầng kiến trúc chứ không rải rác ở từng endpoint. |

### 2.3 Luồng RAG — ánh xạ câu hỏi vào khái niệm

```mermaid
flowchart TD
    Q["Câu hỏi sinh viên"] --> E["embed — BAAI/bge-m3, 1024d<br/>chạy cục bộ, qua thread pool"]
    E --> S["pgvector: ORDER BY embedding &lt;=&gt; q<br/>LIMIT top_k × over-fetch"]
    S --> C["Gộp nhiều chunk → concept tốt nhất mỗi concept"]
    C --> KB["Keyword boost +0.15<br/>nếu query chứa keyword curated"]
    KB --> RR{"Reranker bật?"}
    RR -->|"có"| CE["cross-encoder bge-reranker-v2-m3<br/>top-10 → top-3"]
    RR -->|"không"| CAT
    CE --> CAT["Lọc theo catalogue của lớp<br/>concept ngoài syllabus lớp → loại"]
    CAT --> TG{"score ≥ 0.65?"}
    TG -->|"có"| OK["Gán khái niệm"]
    TG -->|"vùng mơ hồ 0.52–0.81"| LLM["LLM phân xử on/off-topic"]
    TG -->|"không"| REJ["unknown_topic<br/>báo GV, KHÔNG bịa khái niệm"]
    LLM --> OK
    LLM --> REJ
```

### 2.4 Tech stack

| Layer | Công nghệ | Lý do chọn |
|---|---|---|
| Agent | LangGraph (`normalize → map_to_concept → cluster → score → suggest → privacy_guardrail`) | Pipeline có state rõ ràng, mỗi node test được độc lập; guardrail là một node thật chứ không phải if rải rác |
| Retrieval | `BAAI/bge-m3` (sentence-transformers, cục bộ) + pgvector | Hiểu ngữ nghĩa xuyên Việt–Anh; chi phí API = 0; tất định (cùng input → cùng vector) |
| Reranker | `bge-reranker-v2-m3` cross-encoder (tuỳ chọn) | Xem §3.3 |
| LLM | OpenAI / Gemini / local OpenAI-compatible, chọn bằng env | Không khoá vào một nhà cung cấp |
| Backend | FastAPI + SQLAlchemy 2.0 async + Alembic | Async-first hợp với workload I/O-bound + outbox worker |
| DB | PostgreSQL 16 + pgvector | **Một** datastore cho cả quan hệ lẫn vector — không phải vận hành thêm vector DB riêng cho 36 concept |
| Realtime | WebSocket (envelope versioned) | Dashboard phải cập nhật trong buổi học, polling không đủ |
| Frontend | Next.js App Router + TypeScript + Tailwind + shadcn/ui | |

---

## 3. Các quyết định kỹ thuật và lý do

### 3.1 Vì sao hybrid retrieval (dense + lexical + dual-source index)

Retrieval thuần dense không đủ, vì ba lý do đo được:

**(a) Index hai loại nội dung, không chỉ một.** Bảng vector chứa **cả** text mô tả khái niệm trong syllabus **và** câu hỏi sinh viên mô phỏng, phân biệt bằng `source_type`. Lý do: text syllabus viết theo giọng giáo trình ("Gradient Descent: thuật toán tối ưu lặp…"), còn sinh viên hỏi theo giọng nói thật ("sao learning rate to quá thì nó nhảy lung tung ạ?"). Khoảng cách phong cách này làm cosine similarity tụt. Index thêm câu hỏi tạo "cầu nối" ngữ nghĩa giữa hai giọng. Bước gộp sau đó thu nhiều chunk về đúng một concept tốt nhất.

**(b) Keyword boost cho tín hiệu lexical.** Mỗi concept có một danh sách keyword curated; nếu query chứa đúng keyword, cộng +0.15 trước khi xếp hạng cuối. Đây là phần "lexical" của hybrid — bắt các trường hợp mà embedding đa ngữ làm nhoè ranh giới thuật ngữ (tên riêng, viết tắt: `SVD`, `PCA`, `KNN`).

**(c) Over-fetch rồi mới cắt.** Vì một concept có nhiều chunk, nếu lấy đúng `top_k` chunk thì có thể cả `top_k` chunk đều thuộc một concept. Nên over-fetch ×5 ở tầng vector, gộp về concept, rồi mới cắt `top_k`.

> **Bài học lớn nhất, và nó không nằm ở kỹ thuật ranking.** Keyword boost chỉ nâng top-1 accuracy từ **87.5% → 88.7%** (+1.2 điểm). Trong khi đó việc **gộp taxonomy** — phát hiện syllabus 40 concept đang chia đôi nhân tạo 4 chủ đề thành cặp "cơ bản / nâng cao" (`gradient_descent` vs `gradient_descent_advanced`, `pca` vs `pca_advanced`, …) và gộp lại còn 36 concept — nâng **88.7% → 91.7%** (+3 điểm) *và xoá sạch complete-miss (1 → 0)*.
>
> Semantic search không thể phân biệt hai nửa của cùng một chủ đề, đơn giản vì **bản thân câu hỏi của sinh viên không nói rõ "em hỏi phần cơ bản hay nâng cao"**. Khi lỗi retrieval bắt nguồn từ taxonomy thiết kế sai, sửa taxonomy hiệu quả hơn nhiều so với vá bằng kỹ thuật ranking.

### 3.2 Vì sao ngưỡng `MIN_RELEVANCE = 0.65`

Ngưỡng này là **bộ lọc từ chối duy nhất** của hệ thống: dưới nó, câu hỏi bị coi là ngoài phạm vi môn học và trả về `unknown_topic` cho giảng viên thay vì ép gán vào concept gần nhất.

**Cách hiệu chỉnh — bằng dữ liệu, không phải bằng cảm giác.** Chạy một probe 40 câu trên index thật:

| | Số câu | Điểm |
|---|---|---|
| Câu **lạc đề** — điểm **cao nhất** | 20 | **0.5192** |
| Câu **đúng chủ đề** — điểm **thấp nhất** | 20 | **0.8109** |

Giữa 0.52 và 0.81 là một khoảng trống rộng ~0.29. **0.65 nằm giữa khoảng trống đó.** Đây là toàn bộ lý do — không phải số tròn đẹp, mà là điểm giữa của separation gap đo được.

**Kiểm chứng lại trên bộ dữ liệu mới, lớn hơn** (50 câu off-topic thuộc 4 nhóm: hành chính lớp học, đời sống, spam vô nghĩa, môn học khác; + 72 câu on-topic held-out):

```
Off-topic (50 câu): Specificity = 1.0 (50/50) — không câu lạc đề nào bị gán bừa
On-topic  (72 câu): Recall      = 1.0 (72/72) — không câu đúng nào bị lọc oan
```

**Vì sao chỉ có một bộ lọc, không có ngưỡng margin.** Ý tưởng ban đầu là thêm ngưỡng margin (`top1 - top2` phải đủ lớn). Cùng probe 40 câu đó cho thấy có **3 câu đúng chủ đề** với margin chỉ **0.0–0.075** — hai concept lân cận nghĩa chấm gần bằng nhau. Một ngưỡng margin sẽ loại cả những match **đúng** này. Bỏ margin là quyết định có chủ đích, ghi lại lý do thay vì để nó biến mất trong lịch sử commit.

**Điều tôi ghi rõ là chưa chứng minh được.** 1.0/1.0 là kết quả trên **easy case**. Cả hai bộ test đều không có câu "nửa liên quan" nào rơi vào vùng **0.52–0.81** — nên 0.65 là *điểm giữa một khoảng trống chưa được thăm dò*, không phải ngưỡng đã xác nhận ở vùng biên. Đây là giới hạn thật, được ghi vào backlog kỹ thuật chứ không giấu sau con số 1.0.

**Cách xử lý vùng biên đó** (bổ sung sau): điểm rơi vào vùng mơ hồ **0.52–0.81** được đưa cho LLM phân xử on/off-topic thay vì áp ngưỡng cứng. Khi không cấu hình LLM, hệ thống fallback về đúng ngưỡng cứng như trước — tính năng mới không được phép làm hỏng đường cũ.

### 3.3 Vì sao thêm reranker — và vì sao mặc định TẮT

Sau khi gộp taxonomy, 6 lỗi còn lại đều là **near-miss**: khái niệm đúng vẫn nằm trong top-3, chỉ sai thứ hạng 1. Đây đúng là loại lỗi mà cross-encoder giải quyết: bi-encoder (bge-m3) mã hoá query và document **độc lập** nên nhanh nhưng thô; cross-encoder đọc **cặp (query, document) cùng lúc** nên xếp hạng tinh hơn, đổi lại đắt hơn nhiều.

Thiết kế 2 tầng: bge-m3 lấy top-10 ứng viên → cross-encoder `bge-reranker-v2-m3` xếp lại → cắt top-3.

| | Precision top-1 | Recall top-1 | Đúng | Near-miss | Complete miss |
|---|---|---|---|---|---|
| Không rerank (baseline) | 0.917 | 0.917 | 66/72 | 6 | 0 |
| **Có rerank** | **0.972** | **0.972** | **70/72** | 2 | 0 |

Cải thiện thật **+5.5 điểm**, xoá 4/6 near-miss. Hai lỗi còn lại vẫn là near-miss và đều dễ hiểu: `convexity` ↔ `convex_optimization` (hai mô tả gần nhau nhất trong syllabus), `svd` ↔ `pca` (cùng nhóm giảm chiều).

**Vì sao vẫn mặc định `false`:**

- Reranker là **model thứ hai** phải nạp — thêm RAM, thêm cold-load, trên hạ tầng demo miễn phí là chi phí thật.
- Bật/tắt bằng biến môi trường, **không đổi code**. Người vận hành quyết định đánh đổi, không phải lập trình viên quyết hộ.
- **Tầng rerank được cô lập hoàn toàn**: nếu model lỗi tải hoặc lỗi khi `predict()`, exception bị bắt và fallback về đúng thứ hạng bge-m3 + keyword-boost đã tính xong từ trước, ghi log cảnh báo, request **không hỏng**. Một tính năng tăng 5.5 điểm accuracy không được phép là điểm chết mới của hệ thống. Có test hồi quy cho **cả** đường thành công lẫn đường fallback.

### 3.4 Vì sao gợi ý can thiệp sinh từ *cụm*, không phải từng event

Một câu hỏi lẻ không nói lên điều gì — luôn có một sinh viên hỏi một câu khó. Tín hiệu thật là **nhiều sinh viên cùng mắc một khái niệm trong một cửa sổ thời gian**. Nên node `cluster` gom tín hiệu trước, rồi `suggest` mới sinh gợi ý từ cụm. Điều này vừa đúng về mặt sư phạm, vừa giảm số lời gọi LLM xuống bậc độ lớn, vừa là điều kiện cần cho ẩn danh (một cụm ≥ k mới được hiển thị).

---

## 4. Câu chuyện: phát hiện data leakage và loại bỏ chỉ số 0.997

### Con số đẹp

Vòng đánh giá đầu tiên cho retrieval top-1 accuracy = **0.997** (299/300 câu đúng). Gần như hoàn hảo. Đây chính xác là loại con số người ta muốn đưa lên slide.

### Tại sao nó vô nghĩa

Bộ test là 300 câu lấy mẫu từ `session_01.jsonl`. Vấn đề: **chính file đó là dữ liệu đã được index vào knowledge base.** Như đã nói ở §3.1(a), pipeline indexing đưa **cả** câu hỏi sinh viên mô phỏng vào bảng vector để làm cầu nối ngữ nghĩa. Nên khi eval hỏi lại đúng những câu đó, retrieval đang tìm ra **chính bản ghi của câu hỏi đó trong index**.

0.997 không đo khả năng khái quát hoá. Nó đo khả năng của một hệ thống tìm kiếm trong việc tìm ra thứ mà nó vừa được đưa cho. Đó là **data leakage** kinh điển.

Điều làm nó nguy hiểm: **không có exception nào**, không có test nào đỏ, không có cảnh báo nào. Pipeline chạy đúng như thiết kế. Chỉ có phép đo là sai — và nó sai theo hướng khiến mọi người hài lòng.

### Đã làm gì

1. **Sinh một bộ held-out thật** bằng script riêng: 2 câu mới cho mỗi concept, **hoàn toàn không nằm trong index**, sinh với seed cố định để các vòng đo so sánh được công bằng với nhau.
2. **Đo lại toàn bộ hành trình cải thiện trên bộ held-out**, không chỉ đo phát cuối:

   | Bước | Bộ test | Concept | n | Top-1 accuracy | Complete miss |
   |---|---|---|---|---|---|
   | ~~Baseline (có leakage)~~ | ~~session_01~~ | 40 | 300 | ~~0.997~~ | 0 |
   | Baseline held-out | held-out | 40 | 80 | **0.875** | 1 |
   | + Keyword boost | held-out | 40 | 80 | **0.887** | 1 |
   | + Gộp taxonomy | held-out | 36 | 72 | **0.917** | **0** |
   | + `MIN_RELEVANCE=0.65` | held-out | 36 | 72 | **0.917** | 0 |
   | + Reranker | held-out | 36 | 72 | **0.972** | 0 |

3. **Đổi default của script eval** sang bộ held-out, để lần chạy tiếp theo của bất kỳ ai cũng không vô tình rơi lại vào leakage.
4. **Giữ lại 0.997 trong báo cáo — nhưng gạch bỏ, kèm nhãn "có leakage" và giải thích.** Không xoá lịch sử. Người đọc báo cáo cần biết con số đó đã từng tồn tại, vì sao nó sai, và vì sao không được trích dẫn.

### Lần thứ hai suýt tái diễn

Trong một đợt merge nhánh sau đó, một thay đổi **revert default của script eval** từ bộ held-out về `session_01.jsonl`. Nếu merge thẳng, leakage quay lại im lặng — và lần này sẽ khó phát hiện hơn nhiều, vì báo cáo cũ đã ghi "đã sửa". Thay đổi đó bị chặn ở review với lý do ghi rõ trong kế hoạch merge.

> **Bài học.** Kết quả đẹp bất thường là một **triệu chứng cần điều tra**, không phải một thành tích cần ăn mừng. Và khi đã sửa một lỗi phương pháp luận, phải sửa cả **default** — nếu con đường dễ đi nhất vẫn dẫn về chỗ sai thì lỗi sẽ quay lại.

Cùng tinh thần đó, một rủi ro thiên lệch **khác** được ghi rõ chứ không lờ đi: chỉ số Precision/Recall của sản phẩm tính từ nhãn giảng viên (HITL) chỉ chứa các alert mà **hệ thống đã tự mở**. Một khái niệm hệ thống bỏ sót hoàn toàn chỉ vào được ground-truth nếu giảng viên **chủ động** đánh dấu. Nếu giảng viên không làm bước đó, recall được đo **lạc quan hơn thực tế**. Đây là giới hạn về *coverage của nhãn*, không phải lỗi công thức — và nó nằm trong báo cáo, không nằm trong ngăn kéo.

---

## 5. Câu chuyện: debug cold-load model chặn event loop

### Triệu chứng

`GET /health` — endpoint không chạm database, không chạm model, chỉ trả về một object JSON — mất **10.729 giây**.

Không phải trung bình. Đây là lần đo tệ nhất, và nó xảy ra một cách có quy luật: chỉ khi có một truy vấn retrieval "lạnh" đang chạy đồng thời.

### Điều tra

Con số 10.7s là manh mối quyết định, vì nó **khớp gần như chính xác** với một con số khác đã biết: thời gian cold-load model `bge-m3` (vài trăm MB) từ disk.

Nguyên nhân: hàm embed câu hỏi gọi `model.encode()` — một tác vụ **CPU-bound, đồng bộ** — **trực tiếp bên trong một coroutine `async`**. FastAPI/asyncio chạy toàn bộ trên **một event loop, một thread**. Khi một coroutine thực thi công việc đồng bộ nặng và không `await` gì cả, nó **không nhường quyền điều khiển**. Event loop bị đóng băng.

Hệ quả không giới hạn ở request gây ra nó — mà là **toàn bộ tiến trình**:

```mermaid
sequenceDiagram
    participant SV as Sinh viên
    participant EL as Event loop (1 thread)
    participant M as bge-m3 (CPU-bound)
    participant HC as GET /health
    participant WS as WebSocket heartbeat

    SV->>EL: câu hỏi đầu tiên
    EL->>M: model.encode() — gọi đồng bộ, KHÔNG await
    Note over EL,M: cold-load ~10.7s<br/>event loop bị chặn hoàn toàn
    HC-->>EL: request đến... phải xếp hàng
    WS-->>EL: heartbeat đến... phải xếp hàng
    M-->>EL: xong
    EL-->>HC: 200 OK sau 10.729s
    EL-->>WS: heartbeat trễ
```

Mọi request đồng thời và **mọi WebSocket heartbeat** của tiến trình đều chờ. Với một dashboard realtime thì đây không phải vấn đề hiệu năng — đây là vấn đề **đúng/sai chức năng**: heartbeat trễ đủ lâu thì client ngắt kết nối, và giảng viên mất dashboard đúng lúc đang giảng.

Điều khiến bug này khó thấy: **không có gì báo lỗi**. Không exception, không log, không test đỏ. Ở môi trường dev một người dùng, chẳng ai để ý — vì chẳng có request đồng thời nào để bị chặn. Nó chỉ hiện ra khi có tải đồng thời, tức là đúng lúc demo hoặc production.

### Đã sửa gì

**(1) Đẩy embedding ra khỏi event loop** — bọc lời gọi `encode()` bằng `asyncio.to_thread()` để nó chạy trên worker thread, trả event loop về cho các request khác.

Đo lại dưới tải đồng thời: `/health` xấu nhất **10.729s → 1.043s** (~10× tốt hơn).

**(2) Warm up model trong `lifespan`, và nói thật về trạng thái đó qua `/health`.** Nạp model một lần khi app khởi động thay vì để request đầu tiên phải trả giá. Quan trọng hơn: trong lúc chưa nạp xong, `/health` trả **`503 {"status":"starting"}`**, không phải `200`.

Đây là quyết định có chủ đích. Trả `200` trong cửa sổ đó sẽ khiến orchestrator (Docker Compose, cloud load balancer) tưởng backend đã sẵn sàng và route traffic thật vào một tiến trình mà truy vấn đầu tiên vẫn phải trả 10.7s. Một health check nói dối còn tệ hơn không có health check.

**(3) Ghi lại rõ phần CHƯA giải quyết được.** `to_thread()` dùng **thread pool**, không phải process pool — nên GIL vẫn khiến worker thread đang chạy `encode()` tranh chấp nhẹ với thread của event loop. Đó là lý do con số là **1.043s chứ không phải ~0s**.

Điều này được ghi thẳng vào docstring của hàm, kèm hướng đi đúng nếu ngưỡng ~1s không còn chấp nhận được: chuyển embedding **ra khỏi tiến trình** (ProcessPoolExecutor hoặc một embedding service riêng) — **không phải** tăng kích thước thread pool, vì thread pool lớn hơn không giải quyết được GIL. Ở quy mô hiện tại, đây là nợ kỹ thuật được chấp nhận có ý thức, không phải chỗ bị bỏ quên.

> **Bài học.** Trong một hệ thống async, **một lời gọi đồng bộ CPU-bound không được `await` là một lỗi toàn cục, không phải lỗi cục bộ**. Nó không làm chậm một endpoint — nó làm chậm mọi thứ khác đang chạy trên cùng tiến trình. Và cách tìm ra nó là bám vào một con số bất thường (10.7s) cho đến khi tìm được con số khác khớp với nó.

---

## 6. Cùng một nguyên tắc, lặp lại ở một bug khác

Một lỗi thứ ba minh hoạ cùng chủ đề — **thất bại im lặng nguy hiểm hơn thất bại ồn ào**.

Tính năng gợi ý can thiệp bằng LLM **chưa từng chạy** khi cấu hình dùng Gemini. Nguyên nhân: code đọc `response.content` và gọi `.strip()` — đúng với OpenAI (trả `str`), nhưng Gemini trả **list các content block**, nên ném `AttributeError`. Vì đã có `try/except` fallback về template, luồng xử lý **không sập**: hệ thống chạy bình thường, chỉ là 100% gợi ý đang là câu template cứng thay vì LLM. Không ai biết, cho đến khi đọc log của một lượt eval thật.

Cách sửa: một hàm chuẩn hoá **dùng chung** — nhận cả `str` lẫn list content-block (OpenAI, Gemini, local) và trả về một `str` — áp dụng ở **cả ba** nơi trong codebase đọc `response.content`, thay vì ba bản vá chép riêng có thể lệch nhau về sau. Kèm test hồi quy ghim đúng hình dạng list-block đã gây ra bug.

> Fallback an toàn là đúng — nhưng một fallback **không quan sát được** sẽ biến một bug thành một tính năng chết âm thầm. Sau lần này, trạng thái suy giảm được phơi ra tận tầng API (`ai_state: "degraded"`) để nhìn thấy được từ bên ngoài.

---

## 7. Đánh giá — bảng tổng hợp

| Hạng mục | Kết quả | Bộ đo |
|---|---|---|
| Retrieval top-1 (không reranker) | **0.917** (66/72) | held-out 72 câu, **không leakage** |
| Retrieval top-1 (có reranker) | **0.972** (70/72) | cùng bộ trên |
| Complete miss | **0** | cùng bộ trên |
| Từ chối câu lạc đề (specificity) | **1.0** (50/50) | 50 câu off-topic, 4 nhóm |
| Không lọc oan câu đúng (recall) | **1.0** (72/72) | held-out 72 câu |
| RAGAS `answer_relevancy` | 0.700 (34/40 ≥ 0.7) | n=40 |
| RAGAS `context_recall` | 0.508 | n=40 |
| RAGAS `faithfulness` | 0.273 | n=40 |

**Về `faithfulness` = 0.273 — và vì sao con số này không bị "làm đẹp".** Nó thấp, và đó **không phải bug**. Context của hệ thống là mô tả concept trong syllabus — thường chỉ 1–2 câu, kiểu một dòng mục lục. Khi LLM sinh gợi ý can thiệp cho giảng viên, nó buộc phải dùng kiến thức nền ngoài context ngắn đó, và RAGAS chấm điều này là "không trung thành với context". Với sản phẩm *trả lời câu hỏi từ tài liệu* thì đây là lỗi nghiêm trọng; với sản phẩm *gợi ý cách dạy lại cho giảng viên*, metric này đo sai thứ cần đo. Cách xử lý đúng là **ghi rõ điều đó**, không phải chọn metric khác cho đẹp.

Riêng `context_recall` tăng **0.435 → 0.508** (và số câu bị 0 điểm giảm **8/40 → 0/40**) sau khi sửa một lỗi phương pháp luận khác: script eval trước đó đưa vào `retrieved_contexts` các chunk thô trộn lẫn cả câu hỏi khác, thay vì **đúng chuỗi context mà node sinh gợi ý thực sự đưa vào prompt**. Cùng một mô-típ với §4: lỗi nằm ở phép đo, không phải ở hệ thống.

---

## 8. Vai trò của tôi trong dự án

Phần tôi trực tiếp thiết kế, hiện thực và chịu trách nhiệm:

- **Tầng retrieval và RAG** — thiết kế hybrid dense + lexical + dual-source index; hiệu chỉnh ngưỡng `MIN_RELEVANCE` bằng dữ liệu; thiết kế và tích hợp reranker 2 tầng có fallback cô lập.
- **Phương pháp đánh giá** — phát hiện data leakage, sinh bộ held-out, đo lại toàn bộ hành trình cải thiện, viết báo cáo giữ nguyên cả những con số không đẹp.
- **Hiệu năng đường async** — chẩn đoán và sửa lỗi chặn event loop; thiết kế health check phản ánh đúng trạng thái warm-up.
- **Kỷ luật tài liệu** — mọi quyết định kỹ thuật (kể cả quyết định *không* làm gì, như bỏ ngưỡng margin) đều được ghi lại kèm dữ liệu dẫn tới nó.

---

## 9. Ba điều tôi rút ra

1. **Sửa dữ liệu trước khi sửa mô hình.** Gộp taxonomy (+3 điểm) hiệu quả hơn keyword boost (+1.2 điểm) với ít công sức kỹ thuật hơn hẳn. Rất nhiều "vấn đề AI" thực chất là vấn đề thiết kế dữ liệu.
2. **Kết quả quá đẹp là triệu chứng.** 0.997 không phải chiến thắng — nó là một cái bug trong phép đo, và bug đó không hề gây ra một dòng lỗi nào.
3. **Trong hệ async, thất bại im lặng là loại tệ nhất.** Event loop bị chặn không ném exception. Fallback về template không ném exception. Cả hai chỉ hiện ra khi có người chịu khó nhìn vào một con số kỳ lạ và không bỏ qua nó.

---

<sub>Tài liệu này được viết cho mục đích trình bày học thuật và nghề nghiệp. Mọi số liệu là kết quả đo trên môi trường phát triển tại thời điểm ghi nhận (08/2026) và không đại diện cho hiệu năng production. Mã nguồn, dữ liệu và tài liệu nội bộ của dự án không được công khai.</sub>
