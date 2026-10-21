# FMRec: Failure Memory for LLM-based Recommendation

FMRec turns an LLM ranker's past **ranking failures** into compact corrective lessons and transfers them
across users through **collaborative similarity**. For a target user, FMRec

1. builds a failure memory offline: pairwise ranking trials on the training history; every failure is
   reflected into one lesson (Section 3.2);
2. retrieves a candidate failure pool with the user's own lessons and the lessons of the top-K most similar
   users under LightGCN user embeddings (Section 3.3, Eq. 5-7);
3. lets an LLM selector keep at most L lessons that apply to the current history and candidates (Eq. 8);
4. ranks the candidates with the selected lessons in the prompt, listed separately as the user's own lessons
   and similar users' lessons (Section 3.4, Eq. 9).

## Project Structure

```text
FMRec/
├── README.md
├── requirements.txt
├── configs/fmrec.yaml                reference values of the paper's configuration
├── data/                             sampled Amazon-2018 domains (1,000 users each)
│   ├── Video_Game/  Software_1000u/  Prime_Pantry_1000u/
│       items.json  user_sequences_10.json  user_negatives_10.json  selected_user_ids.json
├── scripts/
│   ├── train_lightgcn.py             step 1: LightGCN user embeddings (training interactions only)
│   ├── build_fmrec_lessons.py        step 2: failure memory (pairwise trials + reflection)
│   ├── retrieve_fmrec_lessons.py     step 3: candidate failure pool (inspection of the retrieval)
│   ├── llmrank_fmrec_history.py      step 4: retrieval + lesson selection + ranking + metrics
│   └── engine_utils.py               shared runner of the engine
├── fmrec/                            the engine used by steps 2-4 (memory, retrieval, selector, ranking)
│   ├── cli.py            command-line arguments and the train / evaluation drivers
│   ├── memory_paper.py   failure-memory construction of the paper
│   ├── memory_build.py   probe prompt, lesson format, write gate, memory (de)serialisation
│   ├── lesson_reflection.py   LLM reflection of a failure into a lesson
│   ├── graph_index.py    lesson store, LightGCN neighbours, candidate pool retrieval
│   ├── selector.py       LLM lesson selector (and the random selector), lesson -> prompt facts
│   ├── lesson_render.py  how lessons appear in the ranking prompt
│   ├── ranking.py, evaluation.py, prompts.py, llm_client.py, ...
│   └── variants/         additional options of the engine that the paper's configuration does not use
└── results/                          outputs
```

## Environment Setup

```bash
conda create -n fmrec python=3.10 && conda activate fmrec
pip install -r requirements.txt
pip install vllm                      # to serve the LLM backbone
```

All LLM calls go to an OpenAI-compatible endpoint. Serve the backbone once and point the scripts to it:

```bash
vllm serve /path/to/gemma-3-4b-it --port 8000 --served-model-name gemma-3-4b-it \
  --max-model-len 16384 --max-num-seqs 32
export FMREC_API_BASE=http://127.0.0.1:8000/v1      # or pass --api_base
```

Decoding is greedy (temperature 0, seeded). Every script takes `--model_name` (the served name) and
`--api_base`.

## Data

The three Amazon-2018 domains (Video Games, Software, Prime Pantry) are sampled as in the paper: 1,000 users
with at least five interactions per domain, the last two interactions of each user as validation and test,
the rest as training. `data/<domain>/` holds

| File | Content |
|---|---|
| `items.json` | item id (ASIN) -> title, category, description |
| `user_sequences_10.json` | user -> `train` (chronological), `val`, `test` |
| `user_negatives_10.json` | user -> `val_neg`, `test_neg` (19 sampled negatives each) |
| `selected_user_ids.json` | the 1,000 evaluated users |

Each test user has 20 candidates (the test item and its 19 negatives, in a seeded order shared by all methods).

## Pipeline

Commands use Software; the domains are `video_games`, `software`, `prime_pantry`. `--seed` controls the
pairwise sampling, LightGCN training and the random controls; the paper reports the mean of seeds 2027,
2028 and 2029. Outputs go to `results/<domain>/...`.

### 1. LightGCN user embeddings (training interactions only)

```bash
python scripts/train_lightgcn.py --data_dir data/Software_1000u \
  --output_path results/software/lightgcn_s2027.json --seed 2027
```

Validation and test interactions never enter the collaborative graph.

### 2. Failure memory

```bash
python scripts/build_fmrec_lessons.py --domain software --seed 2027 --num_trials 5
```

For each user and each of the five trials, a positive is sampled from the training history, the history shown
to the LLM is the training history without that item (order preserved), and a negative is sampled from the
catalogue excluding every item of the user (train, validation and test). The pair is shown in a seeded random
order. If the LLM picks the negative, it reflects on the failure and writes one lesson (the factual case plus a
short rule about item attributes). A user has at most five lessons. No validation or test item and no user
profile is used. The users are split over `--num_shards` worker processes (default 8) and merged into
`results/software/memory_s2027/memory.json`.

### 3. Candidate failure pool (optional, for inspection)

```bash
python scripts/retrieve_fmrec_lessons.py --domain software --seed 2027 --top_k_neighbors 4
```

Writes each user's pool (own lessons plus all lessons of the K nearest users) with the source and similarity
of every lesson. Step 4 performs the same retrieval internally.

### 4. Selection, ranking and metrics

```bash
python scripts/llmrank_fmrec_history.py --domain software --seed 2027 \
  --selector llm --top_k_neighbors 4 --max_lesson_facts 3
```

`results/software/fmrec_s2027/summary.json` reports Hit@k / NDCG@k, lesson statistics and LLM usage; the
per-user rankings, candidates and selected lessons are in `results/software/fmrec_s2027/engine/`.

## Reproducing the Tables and Figures

| Experiment | Command (in addition to steps 1-3) |
|---|---|
| Table 3, FMRec | step 4 with `--seed 2027 / 2028 / 2029` (steps 1-3 with the same seed); report the mean |
| Without memory (Fig. 5) | step 4 with `--no_memory` |
| Fig. 3, Personal Only | step 4 with `--top_k_neighbors 0` |
| Fig. 3, Personal and Random User | step 4 with `--scope dense_lgcn_fmrec_pool_random` |
| Fig. 3, Random User | step 4 with `--scope dense_lgcn_fmrec_pool_random_noself` |
| Table 4, without selector | step 4 with `--selector random` (L lessons sampled uniformly from the pool) |
| Fig. 4, sensitivity | step 4 with `--top_k_neighbors K --max_lesson_facts L`, K in {2,3,4,5}, L in {2,3,4} |
| Table 5, Qwen backbone | serve Qwen2.5-7B-Instruct and run steps 2 and 4 with `--model_name <served name>` (the memory is built by the backbone being evaluated) |

## Default Configuration

| Setting | Value |
|---|---|
| LLM | Gemma-3-4B-Instruct, temperature 0 |
| Candidates | 20 (1 test item + 19 negatives) |
| Pairwise trials per user | 5 (at most 5 lessons per user) |
| Similar users K | 4 (LightGCN, cosine similarity) |
| Candidate pool | all lessons of the user and of the K neighbours (at most 20) |
| Selected lessons L | at most 3, relevance >= 0.6 |
| History in the prompts | last 5 training interactions |

## Notes

- The failure memory is built offline once per seed and is read-only at test time.
- The engine in `fmrec/` accepts many more options (`python -m fmrec --help`); the scripts pass the paper's
  configuration, and any extra argument given to a script is forwarded to the engine.
- `--max_users N` on `llmrank_fmrec_history.py` and `retrieve_fmrec_lessons.py`, and `--number_of_users N` on
  `build_fmrec_lessons.py`, run a quick smoke test on the first N users.
