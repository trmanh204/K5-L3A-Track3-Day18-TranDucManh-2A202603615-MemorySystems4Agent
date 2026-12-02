# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Trần Đức Mạnh
- **MSSV:** 2A202603615
- **Link repo và commit code đã chạy:** `https://github.com/trmanh204/K5-L3A-Track3-Day18-TranDucManh-2A202603615-MemorySystems4Agent` (xây dựng trên commit gốc `fab9df1`; cập nhật mã commit mới nhất sau khi commit/push bản hoàn thiện)
- **Môi trường thực tế:** Windows, Python `3.12.8`, `pip 24.3.1`, thư viện offline cài trong `.venv` từ `lab/config/requirements.txt` (`python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`).

### Lệnh cài đặt và tái hiện từ root repo (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.venv\Scripts\python.exe lab/tools/test_lab.py -q
.venv\Scripts\python.exe lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc 3 lớp bộ nhớ (`lab/src/memory_store.py`, `lab/src/agent_baseline.py`, `lab/src/agent_advanced.py`)
- **Lớp 1 — Short-term / Within-session memory:**
  - `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ giữ danh sách đầy đủ `SessionState.messages` trên RAM theo từng `thread_id`, không tạo `User.md` (`memory_file_size() == 0`) và không nén (`compaction_count() == 0`). Do đó Baseline trả lời được trong cùng thread nhưng quên hoàn toàn khi chuyển sang thread mới.
  - `AdvancedAgent` (`lab/src/agent_advanced.py`) ủy quyền phần lịch sử phiên cho `CompactMemoryManager`, chỉ giữ nguyên văn `keep_messages` tin nhắn gần nhất sau khi nén.
- **Lớp 2 — Persistent Profile Memory (`UserProfileStore` trong `lab/src/memory_store.py`):**
  - Mỗi `user_id` được ánh xạ tới một file riêng `state/profiles/<user>/User.md`.
  - **Bảo vệ đường dẫn (`UserProfileStore.path_for`):** Từ chối ngay bằng `ValueError` các `user_id` rỗng hoặc chứa ký tự nguy hiểm (`/`, `\`, `:`, `\x00`, `..`). Với ID chữ thường/số/gạch dưới hợp lệ giữ nguyên tên thư mục; với ID có chữ hoa hoặc ký tự đặc biệt/Unicode khác thì chuẩn hóa slug kèm 8 ký tự đầu SHA-256 để tránh trùng tên trên Windows case-insensitive, đồng thời kiểm tra lại `candidate.resolve().is_relative_to(root_dir.resolve())`.
  - **CRUD:** `read_text` trả `""` nếu chưa có file; `write_text` tự tạo thư mục cha và ghi UTF-8; `edit_text` thay **đúng 1 lần xuất hiện đầu tiên** (`str.replace(..., 1)`) và trả `False` nếu chuỗi tìm không tồn tại; `file_size` trả đúng số byte thực tế trên đĩa.
  - **Định dạng hồ sơ (`User.md`):** Lưu có cấu trúc Markdown theo 8 trường trong `PROFILE_FIELDS` dạng `- **Nhãn** (\`key\`): giá trị`, giúp cả con người lẫn `facts()` / `upsert_facts()` đọc lại chính xác sau khi khởi tạo lại instance mới.
- **Lớp 3 — Compact Memory (`CompactMemoryManager` & `summarize_messages` trong `lab/src/memory_store.py`):**
  - Theo dõi trạng thái độc lập theo thread gồm `messages`, `summary`, `compactions`.
  - Khi `len(messages) > keep_messages` và tổng token của `summary + messages` vượt `threshold_tokens`, manager tách phần tin nhắn cũ (`older`), giữ nguyên `keep_messages` tin nhắn mới nhất (`recent`), gọi `summarize_messages(older, max_items=6, previous_summary=prev_summary)` để kế thừa cả các fact ổn định và các mục tóm tắt ngắn từ summary cũ, sau đó mới tăng `compactions += 1`.

### 2. Token Estimator dùng chung
- Hàm `estimate_tokens(text)` (`lab/src/memory_store.py`) chuẩn hóa văn bản bằng `vi_text.normalize_text`, trả `0` cho chuỗi rỗng/chỉ có khoảng trắng, và trả `max(1, math.ceil(len(cleaned) / 4))` cho chuỗi có nội dung.
- Cả `BaselineAgent` và `AdvancedAgent` đều dùng chung hàm này cho hai bộ đếm:
  - `token_usage(thread_id)`: cộng dồn `estimate_tokens(user_message) + estimate_tokens(assistant_reply)` mỗi lượt.
  - `prompt_token_usage(thread_id)`: Baseline cộng toàn bộ lịch sử thread + message hiện tại; Advanced gọi `_estimate_prompt_context_tokens(user_id, thread_id)` cộng `User.md + summary + recent_messages` (message hiện tại đã nằm trong `recent_messages`, tính đúng 1 lần).

### 3. Trích xuất fact, xử lý đính chính (correction), lọc nhiễu và tách user/thread
- `extract_profile_updates(message)` dùng `vi_text.split_sentences`, `vi_text.normalize_text`, `vi_text.find_known_locations`:
  - **Bỏ qua câu hỏi và yêu cầu recall (`_is_question`):** Loại bỏ câu kết thúc bằng `?`, câu chứa từ nghi vấn (`phải không`, `là gì`, `ở đâu`, `nghề gì`, `nuôi con gì`, `đâu mới là`, ...) và cả câu mệnh lệnh recall không có dấu `?` (`nhắc lại giúp mình`, `tóm tắt ngắn về mình`, `nhắc lại style`, ...).
  - **Đính chính & lọc nhiễu:**
    - Địa điểm (`_extract_location`): ưu tiên mẫu chuyển đổi `từ X sang Y`; tách vế câu theo dấu phẩy/từ nối (`nhưng`, `chứ`, `dù`, `còn`), loại bỏ các vế phủ định hoặc nhiễu tạm thời (`không còn`, `không sống`, `chỉ là nơi đi họp`, `bay ra họp`, `ví dụ cũ`, `đừng lấy`).
    - Nghề nghiệp (`_extract_profession`): loại bỏ vế chứa `câu đùa`, `đùa với`, `hay là chuyển sang`, `không còn làm`, `đừng nói`, `thông tin cũ`; khi có đính chính mới, `upsert_facts` ghi đè hoàn toàn giá trị cũ trong `User.md` nên câu trả lời không bao giờ lặp lại fact đã hết hiệu lực.
- **Tách user và thread (`AdvancedAgent._scoped_thread_id`):** Mỗi thread trong `CompactMemoryManager` được đặt khóa `f"{user_id}::{thread_id}"`, ngăn rò rỉ lịch sử ngay cả khi hai user khác nhau dùng cùng một tên `thread_id`.

---

## Hai bảng benchmark CP4

Kết quả chạy thật từ `python lab/src/benchmark.py` (lưu nguyên văn tại `lab/results/benchmark.txt`):

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------|-------------------------|----------------------|------------------|-----------------------|-------------|
| Baseline | 2960              | 13212                   | 0.00                 | 1.00/5           | 0                     | 0           |
| Advanced | 3347              | 27118                   | 1.00                 | 5.00/5           | 663                   | 0           |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|-------------------|-------------------------|----------------------|------------------|-----------------------|-------------|
| Baseline | 2636              | 21829                   | 0.00                 | 1.00/5           | 0                     | 0           |
| Advanced | 2745              | 9328                    | 1.00                 | 5.00/5           | 453                   | 11          |

### Định nghĩa phép đo và tính lặp lại (`lab/src/benchmark.py`)
- **Cross-session recall (`recall_points`):** Chuẩn hóa cả câu trả lời và từng chuỗi kỳ vọng về Unicode NFC + `casefold()`. Trả `1.0` nếu xuất hiện đủ tất cả chuỗi kỳ vọng, `0.5` nếu khớp một phần, `0.0` nếu không khớp mục nào hoặc danh sách kỳ vọng rỗng.
- **Công thức Response quality (`heuristic_quality`, thang `0.0–5.0`):**
  - Câu trả lời rỗng $\rightarrow 0.0$.
  - Ngược lại: $\text{Quality} = \min(5.0,\; 3.5 \times \text{coverage} + \text{clarity} + \text{conciseness})$, trong đó:
    - $\text{coverage} = \frac{\text{số expected khớp}}{\text{tổng expected}} \in [0, 1]$ (đóng góp tối đa `3.5` điểm).
    - $\text{clarity}$: `0.5` nếu câu trả lời là câu từ chối/không có thông tin hoặc quá ngắn (`< 10` ký tự); `1.0` nếu trả lời trực tiếp có thông tin.
    - $\text{conciseness}$: `0.5` nếu độ dài trong đoạn `[5, 280]` ký tự; `0.25` nếu quá dài/quá ngắn.
  - *Giới hạn:* Đây chỉ là heuristic dựa trên so khớp chuỗi và độ dài trong mô phỏng offline, không đánh giá độ tự nhiên ngữ nghĩa hay chất lượng suy luận của LLM thật.
- **Giao thức & phạm vi đo (`run_agent_benchmark`, `_run_suite`):**
  - Mỗi suite (Standard và Stress) tạo thư mục state tạm mới bằng `tempfile.TemporaryDirectory` + `dataclasses.replace(config, state_dir=...)` và tự dọn sau khi chạy.
  - Nạp toàn bộ `turns` của từng conversation vào một training thread riêng, sau đó hỏi ngay từng câu trong `recall_questions` trên **mỗi thread mới hoàn toàn riêng biệt**. Không truyền `expected_contains` vào agent.
  - Tổng `Agent tokens only`, `Prompt tokens processed` và `Compactions` cộng đầy đủ cả training threads và recall threads. `Memory growth (bytes)` là hiệu kích thước `User.md` sau trừ trước của tất cả user trong suite.
- **Đối chiếu 2 lần chạy:** Đã chạy `python lab/src/benchmark.py` hai lần liên tiếp trên state sạch; hai output khớp nhau hoàn toàn từng ký tự (`identical_to_run_1=True`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả & đánh đổi (Trade-offs)
- **Khả năng nhớ qua instance mới:** Ở cả Standard và Stress, Baseline đạt `0.00` Cross-session recall vì mọi câu recall được hỏi ở thread mới, trong khi Advanced đọc lại trực tiếp file `User.md` từ đĩa nên đạt `1.00` kể cả khi khởi tạo lại instance `AdvancedAgent` mới.
- **Tại sao Advanced tốn prompt tokens hơn ở hội thoại ngắn (Standard)?**
  - Trong Standard, mỗi conversation chỉ có 10–11 lượt ngắn (chưa vượt `compact_threshold_tokens = 600` nên `Compactions = 0`).
  - Baseline chỉ đưa lịch sử thread hiện tại vào prompt (`13,212` tokens). Trong khi đó, Advanced tiêm thêm toàn bộ `User.md` (tăng dần tới `663` bytes $\approx 166$ tokens) vào **mọi lượt** trong 101 training turns và 14 recall turns, khiến `Prompt tokens processed` tăng lên `27,118` (~2.05× Baseline).
  - Đây là trade-off rõ ràng: ở hội thoại ngắn, persistent profile tạo overhead prompt cố định để đổi lấy khả năng nhớ xuyên phiên.
- **Compact memory thay đổi prompt load thế nào ở hội thoại dài (Stress)?**
  - Ở Stress (16 lượt rất dài), Baseline phải mang theo toàn bộ lịch sử tích lũy qua từng lượt nên `Prompt tokens processed` tăng bậc hai lên tới `21,829` tokens.
  - Advanced kích hoạt nén **11 lần**, giữ lại tối đa 4 tin nhắn gần nhất kèm `summary` gọn, kéo `Prompt tokens processed` xuống còn `9,328` tokens — **giảm 57.3%** so với Baseline, trong khi `Agent tokens only` gần tương đương (`2,745` vs `2,636`) và vẫn giữ Cross-session recall `1.00`.
- **Memory growth, rủi ro fact sai, summary mất thông tin và giới hạn offline:**
  - *Memory growth:* File `User.md` tăng lên `663` bytes (Standard) và `453` bytes (Stress). Các trường gộp như `response_style` và `interests` nếu tích lũy dài ngày mà không có cơ chế hợp nhất/rút gọn sẽ làm tăng chi phí prompt cố định ở mọi lượt.
  - *Rủi ro fact sai & mất thông tin khi compact:* Trích xuất bằng rule/regex có thể bỏ sót cách diễn đạt mới hoặc ghi nhầm nếu câu nói phức tạp/mỉa mai; còn `summarize_messages` cắt ngắn các ghi chú cũ (`max_items = 6`, tối đa 96 ký tự/mục) nên các chi tiết thảo luận phụ (như số liệu chi tiết của các bản tin trong Stress) sẽ bị rút gọn để đánh đổi lấy prompt nhẹ.
  - *Giới hạn của mô phỏng offline:* `estimate_tokens` chỉ là xấp xỉ theo ký tự (`len / 4`), không phản ánh chính xác tokenizer (BPE/SentencePiece) hay chi phí hóa đơn API thực tế; `recall_points` so khớp chuỗi con nên cần kết hợp test phủ định (khẳng định giá trị cũ không còn xuất hiện) như ở `test_correction_questions_and_noise`.

### 2. Test cá nhân và bằng chứng chạy thật
- Toàn bộ test nằm trong `lab/tests/student/test_agents.py`, dùng `tmp_path` độc lập và `force_offline=True`:
  1. `test_user_markdown_read_write_edit`: kiểm tra đọc file chưa tồn tại, ghi, sửa đúng 1 lần xuất hiện, trả `False` khi không khớp, kích thước UTF-8, tách biệt 2 user và chặn path traversal (`../../escape`).
  2. `test_compact_trigger`: kiểm tra kích hoạt compact nhiều lần, giữ nguyên 2 recent messages cuối, bảo toàn fact tên người dùng trong summary qua nhiều lần nén và tách biệt thread thứ hai.
  3. `test_cross_session_recall`: kiểm tra Baseline nhớ trong cùng thread nhưng quên ở thread mới (`memory_file_size == 0`), còn Advanced nhớ lại chính xác sau khi khởi tạo lại instance mới trên thread mới.
  4. `test_compact_reduces_prompt_load_on_long_thread`: đối chứng trực tiếp 30 lượt dài, xác nhận `advanced.compaction_count > 0` và `0 < advanced.prompt_token_usage < baseline.prompt_token_usage`.
  5. `test_correction_noise_and_imperative_recall_outside_dataset` *(ca ngoài dataset)*: dùng user/địa danh/nghề nghiệp mới (`hoang_minh`, `Cần Thơ -> Vũng Tàu`, `data analyst -> AI researcher`, nhiễu họp `Tokyo`, đùa `CEO`) kèm câu lệnh recall không dấu `?`.
  6. `test_user_isolation_when_reusing_same_thread_name` *(ca ngoài dataset)*: hai user (`alice`, `bob`) dùng trùng `thread_id="daily"`, xác nhận không rò rỉ dữ liệu.
- **Bằng chứng log chạy thật:**
  - `lab/tools/check_frozen.py`: `FROZEN OK: 39/39 protected files match.`
  - `lab/results/pytest-core.txt`: `27 passed` (exit code 0).
  - `lab/results/pytest-student.txt`: `6 passed` (exit code 0).
  - `lab/results/benchmark.txt`: đủ 2 bảng Standard & Stress, 2 agent, 6 cột, lặp lại giống hệt qua 2 lần chạy.
  - Tổng hợp `python lab/tools/test_lab.py -q`: `53 passed` (20 hạ tầng/frozen + 27 autograder + 6 student).

### 3. Một lỗi thực tế đã phát hiện, cách sửa và kiểm lại
- **Lỗi phát hiện:** Khi chạy benchmark lần đầu sau khi 27/27 autograder test pass, Cross-session recall của Advanced trên Standard chỉ đạt `0.93` và trên Stress chỉ đạt `0.67`. Kiểm tra trực tiếp file `User.md` sau chạy phát hiện hai câu hỏi recall dạng mệnh lệnh kết thúc bằng dấu chấm (không có `?`) như `"Nhắc lại giúp mình: tên, nơi ở hiện tại, nghề nghiệp hiện tại..."` và `"...mình nuôi con gì."` đã lọt qua hàm `_is_question()` (do trước đó cho phép câu có dấu `:` đi qua). Hậu quả là `_extract_profession` khớp cụm `"nghề nghiệp hiện tại"` thành `"nghiệp hiện"` (ghi đè `"MLOps engineer"`) và `_extract_pet` khớp `"nuôi con gì"` thành `"gì"` (ghi đè `"corgi tên Bơ"`).
- **Cách sửa (`lab/src/memory_store.py`):**
  1. Bổ sung pattern nhận diện yêu cầu recall không có `?` (`nhắc lại giúp mình`, `nhắc lại style`, `tóm tắt ngắn về mình`, ...) vào `_QUESTION_PATTERNS` và bỏ ngoại lệ dấu `:` trong `_is_question`.
  2. Thêm negative lookahead `(?!nghiệp\b|hiện\b|cũ\b|mới\b|của\b|gì\b)` cho mẫu `nghề <...>` trong `_extract_profession`, chặn từ nghi vấn ở `_extract_pet`, và loại bỏ nhánh fallback quá rộng ở `_extract_response_style`.
- **Bằng chứng kiểm lại:** Sau khi sửa, thêm test hồi quy `test_correction_noise_and_imperative_recall_outside_dataset` vào `lab/tests/student/test_agents.py`; chạy lại toàn bộ 53/53 test đều pass, `User.md` của cả `dungct` và `dungct_stress` sạch hoàn toàn, recall đạt `1.00` ở cả Standard lẫn Stress.

---

## Bonus và tự đánh giá

- **Trạng thái phần Bonus:** Chưa thực hiện trong phiên bản core 100 điểm này (sẽ tách riêng nếu bổ sung B1–B3 sau).

### Tự chấm điểm phần bắt buộc (C1–C10 / 100)

| Mã | Tiêu chí | Điểm tối đa | Tự đánh giá | Ghi chú bằng chứng |
|---|---|---:|---:|---|
| C1 | Estimator dùng chung, ổn định | 5 | 5 | `estimate_tokens` trong `memory_store.py`, pass `cp1` |
| C2 | CRUD hồ sơ và bảo vệ đường dẫn | 10 | 10 | `UserProfileStore`, pass `cp1` + `test_user_markdown_read_write_edit` |
| C3 | Compact có tác dụng | 15 | 15 | `CompactMemoryManager` & `summarize_messages`, pass `cp1`, giảm 57.3% prompt ở Stress |
| C4 | Baseline và counter | 10 | 10 | `BaselineAgent`, pass `cp2`, không tạo `User.md` |
| C5 | Persistent recall qua instance mới | 15 | 15 | `AdvancedAgent`, pass `cp3`, recall `1.00` ở Standard & Stress |
| C6 | Correction, nhiễu, tách user | 10 | 10 | Pass `cp3` + 2 test ngoài dataset, kiểm tra trực tiếp `User.md` |
| C7 | Định nghĩa 6 chỉ số & công thức quality | 10 | 10 | `benchmark.py`, pass `cp4`, ghi rõ công thức & giới hạn |
| C8 | Giao thức benchmark thống nhất | 10 | 10 | Pass spy test `cp4`, chạy lại 2 lần cho kết quả giống hệt |
| C9 | 4 test cá nhân có assertion thật | 5 | 5 | 6 test (4 cốt lõi + 2 mở rộng) trong `test_agents.py`, pass 6/6 |
| C10 | Báo cáo và log bằng chứng | 10 | 10 | Đúng tên file, đầy đủ mục, log thật trong `lab/results/`, `FROZEN OK` |
| | **Tổng bắt buộc** | **100** | **100** | **Bonus: 0/10 (chưa thực hiện ở mốc core)** |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI sử dụng và phần hỗ trợ:** Sử dụng trợ lý AI Antigravity (Gemini) để phân tích yêu cầu/hợp đồng dự án, gợi ý thiết kế và cài đặt mã nguồn 4 module được phép sửa (`memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py`), viết test cá nhân (`lab/tests/student/test_agents.py`), chẩn đoán lỗi câu lệnh recall không dấu `?` làm ghi đè hồ sơ, và rà soát cấu trúc báo cáo.
- **Cách tự kiểm chứng:** Trực tiếp chạy `python lab/tools/check_frozen.py` (39/39 OK), chạy toàn bộ 53/53 test bằng `python lab/tools/test_lab.py -q`, chạy `python lab/src/benchmark.py` 2 lần đối chiếu tính lặp lại, và kiểm tra trực tiếp nội dung `User.md` sinh ra cho từng user ở cả hai dataset để xác nhận không còn fact cũ hay nhiễu.
- **Tài liệu tham khảo:** Các tài liệu chính thức trong repo đề bài (`README.md`, `docs/RULES.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`, `docs/student_guide.md`, `docs/SUBMISSION.md`) và helper `lab/src/vi_text.py`.
- **Khó khăn gặp phải và quyết định thiết kế tự giải thích được:**
  - Khó khăn lớn nhất là xử lý tiếng Việt tự nhiên có nhiều vế đính chính, nhiễu và câu yêu cầu recall không có dấu `?` mà không viết rule cứng theo từng câu trong dataset. Giải pháp là tách theo câu và vế câu kết hợp bộ lọc phủ định/nhiễu và kiểm thử thêm bằng các ca hoàn toàn ngoài dataset.
  - Khó khăn thứ hai là giữ summary vừa gọn (để thực sự giảm prompt tokens ở Stress) vừa không đánh mất fact quan trọng qua nhiều lần nén liên tiếp; giải quyết bằng cách tách riêng phần "Thông tin ổn định" được kế thừa giữa các lần compact với phần "Tóm tắt lịch sử" bị giới hạn `max_items` và độ dài.
