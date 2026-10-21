# FMRec: Failure Memory for LLM-based Recommendation

FMRec turns an LLM ranker's past **ranking failures** into compact corrective lessons and transfers them
across users through **collaborative similarity**. For a target user, FMRec

1. builds a failure memory offline: pairwise ranking trials on the training history; every failure is
   reflected into one structured lesson (Section 3.2);
2. retrieves a candidate failure pool with the user's own lessons and the lessons of the top-K most similar
   users under LightGCN user embeddings (Section 3.3, Eq. 5-7);
3. lets an LLM selector keep at most L lessons that apply to the current history and candidates (Eq. 8);
4. ranks the candidates with the selected lessons in the prompt, separated into the user's own lessons and
   similar users' lessons (Section 3.4, Eq. 9).

## Project Structure

```text
FMRec/
├── README.md
├── requirements.txt
├── configs/
│   └── fmrec.yaml                    # reference values of the paper's configuration
├── src/data/                         # RecDataset: .inter/.meta loading, leave-one-out split
├── scripts/
│   ├── prepare_amazon_data.py        # Amazon-2018 domain -> .inter/.meta + eval users + frozen candidates
│   ├── train_lightgcn.py             # LightGCN on training interactions only
│   ├── build_fmrec_lessons.py        # failure memory construction (pairwise trials + reflection)
│   ├── retrieve_fmrec_lessons.py     # candidate failure pool from self + collaborative neighbours
│   ├── llmrank_fmrec_history.py      # lesson selection + failure-augmented ranking + metrics
│   └── llm_backend.py                # OpenAI-compatible (vLLM) and Unsloth backends
└── results/                          # outputs (frozen candidate files, lessons, rankings)
```

## Environment Setup

```bash
conda create -n fmrec python=3.10
conda activate fmrec
pip install -r requirements.txt
pip install vllm            # to serve the LLM; Unsloth is supported as an alternative (--llm_backend unsloth)
```

All LLM calls go to an OpenAI-compatible endpoint. Serve the backbone once and point the scripts to it:

```bash
vllm serve google/gemma-3-4b-it --port 8000 --max-model-len 16384
export FMREC_API_BASE=http://127.0.0.1:8000/v1
```

Decoding is greedy (temperature 0). The backbone comparison uses `Qwen/Qwen2.5-7B-Instruct` in the same way
(`--model_name Qwen/Qwen2.5-7B-Instruct`).

## Data

We use three Amazon-2018 domains (Video Games, Software, Prime Pantry). For each domain, 1,000 users with at
least five interactions are sampled with a fixed seed; each user's last two interactions are the validation
and test items, and the rest is training. Every test user has 20 candidates (the test item and 19 sampled
negatives), frozen and shared by all methods.

`prepare_amazon_data.py` converts a sampled domain (`items.json`, `user_sequences_10.json`,
`user_negatives_10.json`, `selected_user_ids.json`) into the files used here:

```bash
python scripts/prepare_amazon_data.py --runtime_dir <sampled_domain_dir> --name software
```

```text
data/processed/software/software.inter            user_id  item_id  timestamp
data/processed/software/software.meta             item_id  asin  title  category  description
data/eval_user_samples/eval_user_sample_1k_software.json
results/software_candidates_1k_test.json          frozen 20 test candidates per user
```

The `.inter` order reproduces the original split exactly (`RecDataset` takes the last two items as validation
and test).

## Pipeline

All commands below use Software; replace the name for the other domains. `--seed` controls the pairwise
sampling, LightGCN training and random controls; the paper reports the mean of seeds 2027, 2028 and 2029.

### 1. LightGCN user embeddings (training interactions only)

```bash
python scripts/train_lightgcn.py \
  --data_path data/processed/software/software.inter \
  --output_path results/lightgcn_software_s2027/lightgcn_embeddings.json --seed 2027
```

Validation and test interactions never enter the collaborative graph.

### 2. Failure memory

```bash
python scripts/build_fmrec_lessons.py \
  --data_path data/processed/software/software.inter \
  --eval_user_list data/eval_user_samples/eval_user_sample_1k_software.json --user_scope eval \
  --output_dir results/fmrec_lessons_software_s2027 --num_trials 5 --seed 2027
```

For each user and each of the five trials, a positive is sampled from the training history, the history
shown to the LLM is the training history without that item (order preserved), and a negative is sampled from
the catalogue excluding every item of the user (train, validation, test). The pair is shown in a seeded random
A/B order. If the LLM picks the negative, it reflects on the failure and writes one lesson stating the missed
preference and the misleading characteristic of the chosen item. Each user therefore has at most five lessons.
No validation or test item is used.

### 3. Candidate failure pool

```bash
python scripts/retrieve_fmrec_lessons.py \
  --lightgcn_embeddings results/lightgcn_software_s2027/lightgcn_embeddings.json \
  --failure_memory results/fmrec_lessons_software_s2027/failure_memory.jsonl \
  --eval_user_list data/eval_user_samples/eval_user_sample_1k_software.json \
  --output_dir results/pool_software_s2027 --top_k_neighbors 4
```

### 4. Selection and ranking

```bash
python scripts/llmrank_fmrec_history.py \
  --data_path data/processed/software/software.inter \
  --eval_user_list data/eval_user_samples/eval_user_sample_1k_software.json \
  --candidate_file results/software_candidates_1k_test.json \
  --lessons_file results/pool_software_s2027/retrieved_lessons_by_user.jsonl \
  --selector llm --max_lesson_facts 3 --seed 2027 \
  --output_dir results/fmrec_software_s2027
```

`summary.json` reports Hit@k / NDCG@k (k = 1, 3, 5, 10), MRR, lesson statistics and LLM usage;
`per_user_results.jsonl` keeps each user's ranking, selected lessons and scores.

## Reproducing the Tables and Figures

| Experiment | Change to the commands above |
|---|---|
| Table 3, FMRec | steps 1-4 with `--seed 2027 / 2028 / 2029`; report the mean |
| Without memory (Fig. 5) | step 4 without `--lessons_file` |
| Fig. 3, Personal Only | step 3 with `--top_k_neighbors 0` |
| Fig. 3, Personal and Random User | step 3 with `--neighbor_mode random` |
| Fig. 3, Random User | step 3 with `--neighbor_mode random --no-include_self` |
| Table 4, without selector | step 4 with `--selector random` (L lessons sampled uniformly from the pool) |
| Fig. 4, sensitivity | step 3 with `--top_k_neighbors K` and step 4 with `--max_lesson_facts L`, K in {2,3,4,5}, L in {2,3,4} |
| Table 5, Qwen backbone | serve `Qwen/Qwen2.5-7B-Instruct` and run steps 2-4 with `--model_name Qwen/Qwen2.5-7B-Instruct` |

## Default Configuration

| Setting | Value |
|---|---|
| LLM | Gemma-3-4B-Instruct, temperature 0 |
| Candidates | 20 (1 test item + 19 negatives) |
| Pairwise trials per user | 5 (at most 5 lessons per user) |
| Similar users K | 4 (LightGCN, cosine) |
| Candidate pool | all lessons of the user and of the K neighbours (at most 20) |
| Selected lessons L | at most 3, relevance >= 0.6 |
| History in the selector / ranker prompt | last 5 training interactions |

## Notes

- The failure memory is built offline once per seed and is frozen during evaluation; nothing is written back
  at test time.
- `--llm_backend unsloth --model_name unsloth/gemma-3-4b-it-unsloth-bnb-4bit --load_in_4bit` runs the
  scripts with a local Unsloth model instead of an endpoint.
- `build_fmrec_lessons.py`, `retrieve_fmrec_lessons.py` and `llmrank_fmrec_history.py` accept `--max_users N`
  for a quick smoke test.
