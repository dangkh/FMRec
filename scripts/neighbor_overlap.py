#!/usr/bin/env python3
"""Compare the neighbours FMRec retrieves corrective memory from, under different user-embedding files.

FMRec (release-ecir2027, scope dense_lgcn_fmrec_pool) builds the lesson pool of a test user from its own
lessons + every lesson of its top-K most similar OTHER users, where "similar" = cosine of the user vectors in
--lightgcn_embeddings, restricted to users that own at least one lesson in the memory file. Any file in the
same layout ({"users": {uid: vec}, ...}) can be swapped in, e.g. a SemCF dump from
scripts/semantic_cf.py --save_embeddings. This script reproduces that neighbour rule offline (no LLM) and reports:

  * coverage: eval users / lesson owners present in each file (a missing lesson owner can never be a neighbour,
    a missing eval user gets no neighbour lessons at all);
  * overlap between files: mean |A & B| / K and Jaccard of the top-K neighbour sets;
  * cheap relevance proxies of the neighbour pool, per file:
      nbr_has_target    share of users with >= 1 neighbour whose TRAIN items contain the user's test item
      lesson_touch_cand share of neighbour lessons whose correct/wrong item is one of the user's 20 test candidates
      lesson_touch_tgt  share of users with >= 1 neighbour lesson whose correct item is the user's test item
      top3_touch_cand   same as lesson_touch_cand but on the 3 lessons that reach the prompt with --selector none
                        (own + neighbour lessons in one pool sorted by confidence, cut to 20, first 3: the engine order)
      top3_nbr_share    share of those 3 prompt slots taken by neighbour lessons (only these can change with the
                        embedding file; own lessons are the same for every file)
  * prompt_diff: share of users whose 3 prompt lessons differ from the first --emb file.

Usage (release checkout, CPU only, ~1 min):
  python scripts/neighbor_overlap.py --domain software \
      --memory drive_export/Software_1000u/i_temporal_nuser1000_8shards.memory.json \
      --emb id=drive_export/Software_1000u/Software_1000u.lgcn_embeddings.json \
      --emb sem=results/semantic_cf_bge/software/semcf_s2027.emb.json \
      --emb text=results/semantic_cf_bge/software/text.emb.json --k 4
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

AMAZON = {"software": "Software_1000u", "prime_pantry": "Prime_Pantry_1000u", "video_games": "Video_Game"}


def load_lessons(path):
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    graph = payload.get("graph", payload)
    rows = graph.get("lessons", [])
    by_user = defaultdict(list)
    for r in rows:
        by_user[str(r["source_user_id"])].append(r)
    for uid in by_user:
        by_user[uid].sort(key=lambda r: (-float(r.get("confidence", 0.0)), str(r.get("memory_id", ""))))
    return by_user


def load_users(path):
    with open(path, encoding="utf-8") as f:
        users = json.load(f).get("users", {})
    ids = list(users)
    mat = np.asarray([users[u] for u in ids], dtype=np.float32)
    mat /= np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12, None)
    return ids, mat


def topk_neighbours(ids, mat, owners, eval_users, k):
    """Engine rule: cosine among lesson owners, self excluded, ties broken by user id."""
    idx = {u: n for n, u in enumerate(ids)}
    own = sorted(u for u in owners if u in idx)
    own_mat = mat[[idx[u] for u in own]]
    out = {}
    for u in eval_users:
        if u not in idx:
            out[u] = []
            continue
        sims = own_mat @ mat[idx[u]]
        ranked = sorted(((-float(s), v) for s, v in zip(sims, own) if v != u))
        out[u] = [v for _, v in ranked[:k]]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", required=True, choices=sorted(AMAZON))
    p.add_argument("--data_dir", default=None, help="default data/<Domain>")
    p.add_argument("--memory", required=True)
    p.add_argument("--emb", action="append", required=True, help="name=path, repeat (first one is the reference)")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--max_facts", type=int, default=3)
    p.add_argument("--pool_size", type=int, default=20)
    p.add_argument("--out", default=None, help="optional json with per-user neighbours")
    a = p.parse_args()

    data_dir = a.data_dir or os.path.join("data", AMAZON[a.domain])
    load = lambda f: json.load(open(os.path.join(data_dir, f), encoding="utf-8"))
    seqs, negs = load("user_sequences_10.json"), load("user_negatives_10.json")
    sel = os.path.join(data_dir, "selected_user_ids.json")
    eval_users = [str(u) for u in (load("selected_user_ids.json") if os.path.exists(sel) else seqs)]
    train = {str(u): set(map(str, s.get("train", []))) for u, s in seqs.items()}
    target = {u: set(map(str, seqs[u].get("test", []))) for u in eval_users}
    cands = {u: target[u] | set(map(str, negs[u].get("test_neg", []))) for u in eval_users}

    lessons = load_lessons(a.memory)
    owners = set(lessons)
    n_les = sum(len(v) for v in lessons.values())
    print(f"{a.domain}: eval_users={len(eval_users)} lessons={n_les} lesson_owners={len(owners)} "
          f"eval_users_with_own_lessons={sum(u in owners for u in eval_users)} K={a.k}")

    nbrs, prompts = {}, {}
    print(f"\n{'emb':8s} {'users':>6s} {'eval_cov':>8s} {'owner_cov':>9s} {'nbr_has_tgt':>11s} "
          f"{'les_touch_cand':>14s} {'les_touch_tgt':>13s} {'top3_touch_cand':>15s} {'top3_nbr_share':>14s} {'pool_size':>9s} {'prompt_diff':>11s}")
    for spec in a.emb:
        name, path = spec.split("=", 1)
        ids, mat = load_users(path)
        idset = set(ids)
        nb = topk_neighbours(ids, mat, owners, eval_users, a.k)
        nbrs[name] = nb
        has_tgt = touch_tgt = 0
        touch, total, t3_touch, t3_total, pool, nbr_slots = 0, 0, 0, 0, [], 0
        prompts[name] = {}
        for u in eval_users:
            has_tgt += any(train.get(v, set()) & target[u] for v in nb[u])
            nl = [r for v in nb[u] for r in lessons[v]]
            touch += sum(str(r.get("correct_item_id")) in cands[u] or str(r.get("wrong_item_id")) in cands[u] for r in nl)
            total += len(nl)
            touch_tgt += any(str(r.get("correct_item_id")) in target[u] for r in nl)
            own = lessons.get(u, [])
            top = sorted(own + nl, key=lambda r: (-float(r.get("confidence", 0.0)), str(r.get("memory_id", ""))))
            top = top[:a.pool_size][:a.max_facts]
            nbr_slots += sum(str(r["source_user_id"]) != u for r in top)
            prompts[name][u] = [str(r.get("memory_id")) for r in top]
            t3_touch += sum(str(r.get("correct_item_id")) in cands[u] or str(r.get("wrong_item_id")) in cands[u] for r in top)
            t3_total += len(top)
            pool.append(len(own) + len(nl))
        n = len(eval_users)
        print(f"{name:8s} {len(ids):6d} {sum(u in idset for u in eval_users) / n:8.3f} "
              f"{len(owners & idset) / max(len(owners), 1):9.3f} {has_tgt / n:11.3f} "
              f"{touch / max(total, 1):14.3f} {touch_tgt / n:13.3f} {t3_touch / max(t3_total, 1):15.3f} "
              f"{nbr_slots / max(t3_total, 1):14.3f} {np.mean(pool):9.1f} "
              f"{np.mean([prompts[name][u] != prompts[a.emb[0].split('=', 1)[0]][u] for u in eval_users]):11.3f}")

    names = list(nbrs)
    if len(names) > 1:
        print("\nneighbour-set overlap (mean over eval users)")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                A, B = nbrs[names[i]], nbrs[names[j]]
                inter = [len(set(A[u]) & set(B[u])) for u in eval_users]
                jac = [len(set(A[u]) & set(B[u])) / max(len(set(A[u]) | set(B[u])), 1) for u in eval_users]
                print(f"  {names[i]} vs {names[j]}: |A&B|/K={np.mean(inter) / a.k:.3f} jaccard={np.mean(jac):.3f} "
                      f"identical_sets={np.mean([x == a.k for x in inter]):.3f}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(nbrs, f)


if __name__ == "__main__":
    main()
