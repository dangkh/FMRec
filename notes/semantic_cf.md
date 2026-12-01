# Semantic CF (SemCF): ghi chú

Cập nhật 2026-12-01. Code: `scripts/semantic_cf.py`, job PBS: `scripts/semantic_cf.pbs`.

## 1. Ý tưởng

LightGCN thông thường khởi tạo cả user và item ngẫu nhiên, rồi học cả hai. Dữ liệu của FMRec rất thưa, nên phần lớn item gần như không học được gì.

Semantic CF giữ nguyên LightGCN (propagation trên graph user-item, loss BPR), chỉ đổi phần khởi tạo:

- **Item:** embedding ego = embedding text của item (title, category/tags, description), **cố định** (không có gradient).
- **User:** embedding ego khởi tạo random `N(0, 1/sqrt(d))`, **learnable**.
- Không có projection: số chiều của LightGCN bằng số chiều của encoder (bge-base: 768, TF-IDF: 256).

Sau khi train, user nằm trong cùng không gian ngữ nghĩa với item. Vì vậy embedding user có thể dùng thay LightGCN để tìm user tương tự trong FMRec (`--save_embeddings` ghi file đúng định dạng của `train_lightgcn.py`).

Encoder mặc định: `BAAI/bge-base-en-v1.5`, pooling CLS, max 256 token. Text = `"<title> Category: <cat>. <description + feature, cắt ở 600 ký tự>"`.

## 2. Các phương pháp trong script

| Tên | Mô tả |
|---|---|
| `lgcn_file` | Chấm điểm bằng file embedding có sẵn (`--lgcn_json`), chính là file FMRec dùng để tìm neighbour. Không train. |
| `cf_repo` | `train_lightgcn.py` để nguyên mặc định: dim 64, 2 layer, 100 epoch full-batch, lr 1e-3, lấy epoch cuối. |
| `cf` | Cùng LightGCN, mini-batch BPR, chọn epoch theo NDCG@5 trên validation (early stopping). |
| `semcf` | Semantic CF như mục 1, chọn epoch theo validation. |
| `text` | Không train: user = trung bình embedding text của các item train, xếp hạng bằng cosine. |

Điểm số: `dot(user, item đã chuẩn hoá L2)` (`--score cos`, mặc định). Lý do: với LightGCN lấy trung bình các layer, item không có trong graph train chỉ còn layer 0, nên vector của nó ngắn hơn khoảng (L+1) lần. Nếu dùng dot thô, item "lạnh" luôn bị đẩy xuống. Trên Software, SemCF đạt N@5 0.39 với dot và 0.45 với cos.

## 3. Protocol đánh giá

- Graph chỉ gồm tương tác train. Item validation/test không vào graph.
- **Books (master):** dùng đúng file candidate cố định `results/books_candidates_1k_memrec_test.json` (1 target + 9 negative) và danh sách 1k user như `llmrank_fmrec_history.py`. Validation: item val + 9 negative lấy ngoài các item của user, seed theo từng user.
- **Amazon 3 domain (bài báo):** 20 candidate (test + 19 `test_neg`), thứ tự giống engine của nhánh release (sha256 deterministic shuffle, salt `test_candidates`).
- Metric: Hit/NDCG@{1,3,5,10,20} và MRR, một target, hoà điểm thì giữ thứ tự candidate. Định nghĩa giống `metrics()` trong `llmrank_fmrec_history.py`.
- Trung bình 3 seed: 2027, 2028, 2029.
- `summary.json` tách thêm **cold** (target không có trong graph train) và **warm**.

## 4. Kết quả hiện có (encoder TF-IDF + SVD-256, chạy trên CPU)

Đây là kết quả tạm vì máy chạy thử không tải được bge. Trung bình 3 seed, 1000 user mỗi domain, 20 candidate.

| Domain | Method | H@1 | H@3 | H@5 | N@3 | N@5 | N@5 cold / warm |
|---|---|---|---|---|---|---|---|
| Software | cf_repo | 0.120 | 0.251 | 0.367 | 0.195 | 0.243 | 0.110 / 0.297 |
| Software | cf | 0.146 | 0.292 | 0.404 | 0.229 | 0.275 | 0.106 / 0.344 |
| Software | semcf | 0.287 | 0.479 | 0.590 | 0.398 | 0.443 | 0.417 / 0.454 |
| Software | semcf (1 layer) | 0.305 | 0.491 | 0.597 | 0.412 | 0.456 | 0.489 / 0.442 |
| Software | text | 0.322 | 0.513 | 0.625 | 0.432 | **0.478** | 0.520 / 0.461 |
| Prime Pantry | cf_repo | 0.074 | 0.196 | 0.291 | 0.144 | 0.182 | 0.097 / 0.211 |
| Prime Pantry | cf | 0.079 | 0.198 | 0.302 | 0.147 | 0.190 | 0.075 / 0.229 |
| Prime Pantry | semcf | 0.172 | 0.321 | 0.424 | 0.258 | 0.301 | 0.231 / 0.324 |
| Prime Pantry | semcf (1 layer) | 0.181 | 0.333 | 0.444 | 0.269 | 0.314 | 0.311 / 0.315 |
| Prime Pantry | text | 0.191 | 0.363 | 0.469 | 0.290 | **0.334** | 0.347 / 0.330 |
| Video Games | cf_repo | 0.080 | 0.194 | 0.301 | 0.145 | 0.189 | 0.144 / 0.237 |
| Video Games | cf | 0.100 | 0.221 | 0.325 | 0.170 | 0.213 | 0.141 / 0.290 |
| Video Games | semcf | 0.291 | 0.468 | 0.583 | 0.392 | 0.439 | 0.381 / **0.502** |
| Video Games | semcf (1 layer) | 0.289 | 0.466 | 0.579 | 0.391 | 0.438 | 0.433 / 0.443 |
| Video Games | text | 0.295 | 0.487 | 0.607 | 0.406 | **0.456** | 0.464 / 0.446 |

So sánh với FMRec (Gemma-3-4B, cùng 20 candidate, seed 2027), N@5: Software 0.359 (bf16), 0.354 (LLM selector), 0.334 (không memory). Prime Pantry khoảng 0.23 và Video Games khoảng 0.30 (lần chạy 4-bit).

Chưa có số cho Books (master): dữ liệu `data/processed/instructrec-books/` không có trong máy local.

## 5. Nhận xét

1. **Dữ liệu rất thưa.** Mỗi user chỉ có khoảng 5 đến 7 item train. Target test không có trong graph train ở 29% user (Software), 25% (Prime Pantry) và 52% (Video Games). Với các user này, CF thường gần như xếp ngẫu nhiên (N@5 cold khoảng 0.1).
2. **SemCF hơn CF rất xa** trên cả 3 domain (N@5 tăng 0.11 đến 0.23), chủ yếu nhờ xử lý được item lạnh.
3. **Baseline chỉ dùng text mạnh nhất, và mạnh hơn cả FMRec.** Có thể vì negative được lấy ngẫu nhiên từ cả catalogue, còn item test thường cùng series/loại với lịch sử, nên độ giống về nội dung đã đủ để nhận ra. Cần đưa baseline này vào bảng so sánh, hoặc dùng negative khó hơn.
4. SemCF chỉ thắng text ở phần warm của Video Games (0.502 so với 0.446). Ở phần cold, SemCF thua vì user học được bị kéo về phía các item đã có trong graph.

## 6. Cách chạy

```bash
# trên login node, một lần
python -c "from huggingface_hub import snapshot_download as s; print(s('BAAI/bge-base-en-v1.5'))"

# 3 domain Amazon: lấy dữ liệu từ nhánh release mà không thêm vào master
git checkout origin/release-ecir2027 -- data/Software_1000u data/Prime_Pantry_1000u data/Video_Game && git reset -q data

# 1 job cho mọi dataset có dữ liệu (Books + 3 domain), dưới 1h
qsub -N semcf -v "OUT_ROOT=results/semantic_cf_bge" scripts/semantic_cf.pbs

# chạy tay một dataset
python scripts/semantic_cf.py --domain software --seeds 2027,2028,2029
python scripts/semantic_cf.py --data_path data/processed/instructrec-books/instructrec-books.inter \
  --eval_user_list data/eval_user_samples/eval_user_sample_1k_instructrec-books.json \
  --candidate_file results/books_candidates_1k_memrec_test.json \
  --lgcn_json results/lightgcn_books/lightgcn_embeddings.json --save_embeddings
```

Kết quả nằm ở `<OUT_ROOT>/<dataset>/summary.json` và `<method>_s<seed>.per_user.jsonl`. Bảng tổng hợp in ở cuối log của job.

## 7. Việc tiếp theo

- Chạy lại với bge-base thay cho TF-IDF.
- Dùng embedding user của SemCF (`--save_embeddings`) để FMRec tìm user tương tự, thay cho LightGCN.
- Thử kết hợp điểm text với điểm SemCF, vì hai cách mạnh ở hai nhóm khác nhau (cold và warm).
