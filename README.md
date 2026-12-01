# FMRec – Hướng 1: Semantic CF-guided corrective memory

Nhánh `master` dùng cho Hướng 1 (H1). Base method là FMRec: một frozen LLM (gemma-3-4b-it) rerank 20 candidate, kèm các corrective lesson rút ra từ ranking failure của chính user và của các user tương tự. H1 thay ID-CF (LightGCN) bằng Semantic CF (SemCF) để làm hai việc: (1) tìm neighbour khi retrieve memory, và (2) ước lượng redundancy trước khi gọi LLM lúc acquisition.

Ngoài phạm vi (thuộc Hướng 2): CF score/margin trong prompt, CF–LLM fusion gate, adaptive routing.

## Cấu trúc

```text
fmrec/                       engine FMRec (memory build, retrieval, selector, ranking), chép từ release-ecir2027 @ 00cb993
  local_llm.py               backend in-process (Unsloth / transformers), dùng mặc định
scripts/
  fmrec_eval.pbs             job PBS: eval-only một domain với memory dựng sẵn (MODES=fmrec nomem)
  fmrec_rank_amazon.py       wrapper ranking (= llmrank_fmrec_history.py của release)
  engine_utils.py            chạy engine như subprocess với setting của paper
  hf_openai_server.py        backend HTTP tuỳ chọn (BACKEND=hf)
  semantic_cf.py / .pbs      SemCF, CF, text baselines; --save_embeddings xuất user embedding cho FMRec
  neighbor_overlap.py        so neighbour FMRec dưới các file embedding khác nhau (offline, không LLM)
  complementarity.py         so per-user hai ranker: win/tie/loss, paired test, bootstrap CI, oracle, Borda
notes/semantic_cf.md         phương pháp và kết quả SemCF
server_guide.md              cách dùng server PBS
```

Không nằm trong git (lấy riêng trên server):
- `data/<DSET>/` (Software_1000u, Prime_Pantry_1000u, Video_Game): `git archive origin/release-ecir2027 data/<DSET> | tar x`
- `drive_export/<DSET>/`: `i_temporal_nuser1000_8shards.memory.json` (memory pool) và `<DSET>.lgcn_embeddings.json` (ID-CF).

## Plan 1: FMRec-Sem so với FMRec-ID so với nomem

Giữ cố định memory pool, K=4 neighbour, 3 lesson, `--selector none`, bf16, seed 2027. Chỉ đổi file user embedding mà FMRec dùng để chọn neighbour (cosine trên `users`, chỉ xét các user có lesson).

```bash
# 1) user embedding SemCF + text (GPU, ~10 phút)
python scripts/semantic_cf.py --domain software --methods semcf,text --seeds 2027 --save_embeddings \
    --out_dir results/semcf_emb/software
# 2) FMRec với neighbour SemCF (GPU, ~80 phút / 1000 user)
C="DOMAIN=software,MODEL_PATH=<gemma-3-4b-it>,SEED=2027,MODES=fmrec,LOAD_4BIT=0,HF_BATCH=8,EXTRA=--selector none"
qsub -v "$C,RUN_DIR=results/semmem/software/sem,LGCN_FILE=results/semcf_emb/software/semcf_s2027.emb.json" \
    -l walltime=02:00:00 -N fm_sem scripts/fmrec_eval.pbs
# 3) chẩn đoán neighbour (CPU) và so sánh per-user
python scripts/neighbor_overlap.py --domain software \
    --memory drive_export/Software_1000u/i_temporal_nuser1000_8shards.memory.json \
    --emb id=drive_export/Software_1000u/Software_1000u.lgcn_embeddings.json \
    --emb sem=results/semcf_emb/software/semcf_s2027.emb.json
python scripts/complementarity.py --base fmrec_id=results/repro/full16_sel/none \
    --run fmrec_sem=results/semmem/software/sem --run nomem=results/repro/full16_sel/nomem \
    --out results/complementarity/semmem_software
```

Reference (Software, seed 2027, bf16, ID-CF, selector none): FMRec N@5 0.359 / H@1 0.202; nomem N@5 0.334 / H@1 0.169.

## Metric

Một target trong 20 candidate; Hit@k, NDCG@k (k = 1, 3, 5), MRR. NDCG@1 = Hit@1.
