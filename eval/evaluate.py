import logging
import time
from copy import deepcopy
import math
import os
import sys
import itertools

import numpy as np
import torch
from pytorch_lightning import seed_everything
from sklearn.metrics import roc_auc_score

# ensure project root on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
sys.path.append(PROJECT_ROOT)

from demo.kgrs import KGRS


def nDCG(sorted_items, pos_item, train_pos_item, k=5):
    dcg = 0.0
    train_pos_item = set(train_pos_item)
    filter_item = set(x for x in pos_item if x not in train_pos_item)
    max_correct = min(len(filter_item), k)

    train_hit_num = 0
    valid_num = 0
    recommended_items = set()
    for index in range(len(sorted_items)):
        if sorted_items[index] in train_pos_item:
            train_hit_num += 1
        else:
            valid_num += 1

        if (sorted_items[index] in filter_item) and (sorted_items[index] not in recommended_items):
            # Rank starts from 0
            dcg += 1.0 / math.log2(index - train_hit_num + 2)
            recommended_items.add(sorted_items[index])

        if valid_num >= k:
            break

    if max_correct == 0:
        return 0.0
    idcg = sum([1.0 / math.log2(i + 2) for i in range(max_correct)])
    return dcg / idcg


def load_data():
    train_pos = np.load(os.path.join(DATA_DIR, "train_pos.npy"))
    train_neg = np.load(os.path.join(DATA_DIR, "train_neg.npy"))
    np.random.shuffle(train_pos)
    np.random.shuffle(train_neg)

    all_users = set(train_pos[:, 0]) | set(train_neg[:, 0])
    all_items = set(train_pos[:, 1]) | set(train_neg[:, 1])
    n_user = int(max(all_users) + 1)
    n_item = int(max(all_items) + 1)

    train_pos_len = int(len(train_pos) * 0.8)
    train_neg_len = int(len(train_neg) * 0.8)
    test_pos = train_pos[train_pos_len:]
    test_neg = train_neg[train_neg_len:]
    train_pos = train_pos[:train_pos_len]
    train_neg = train_neg[:train_neg_len]

    return train_pos, train_neg, test_pos, test_neg, n_user, n_item

def get_user_pos_items(train_pos, test_pos):
    user_pos_items = {}
    user_train_pos_items = {}

    for record in train_pos:
        user, item = int(record[0]), int(record[1])
        user_train_pos_items.setdefault(user, set()).add(item)

    for record in test_pos:
        user, item = int(record[0]), int(record[1])
        user_pos_items.setdefault(user, set()).add(item)
        user_train_pos_items.setdefault(user, set())

    return user_pos_items, user_train_pos_items


def tune_hyperparams(max_trials: int = 8):
    """
    Small grid search using KGRS config_override.
    Returns best config and its metrics.
    """
    train_pos, train_neg, test_pos, test_neg, n_user, n_item = load_data()

    grid = {
        "emb_dim": [16, 32],
        "margin": [10, 30],
        "learning_rate": [2e-3, 1e-3],
        "weight_decay": [5e-4, 1e-4],
        "epoch_num": [10],
        "batch_size": [256],
    }

    combos = list(itertools.product(
        grid["emb_dim"],
        grid["margin"],
        grid["learning_rate"],
        grid["weight_decay"],
        grid["epoch_num"],
        grid["batch_size"],
    ))

    best = {"score": -1.0, "config": None, "auc": 0.0, "ndcg5": 0.0}
    trials = 0

    for combo in combos:
        if trials >= max_trials:
            break
        emb_dim, margin, lr, wd, epochs, batch_size = combo
        override = {
            "emb_dim": emb_dim,
            "margin": margin,
            "learning_rate": lr,
            "weight_decay": wd,
            "epoch_num": epochs,
            "batch_size": batch_size,
        }

        kg_lines = open(os.path.join(DATA_DIR, 'kg.txt'), encoding='utf-8').readlines()
        kgrs = KGRS(
        train_pos=deepcopy(train_pos),
        train_neg=deepcopy(train_neg),
        kg_lines=kg_lines,
        n_user=n_user,
        n_item=n_item
    )

        kgrs.training()

        test_data = np.concatenate((deepcopy(test_neg), deepcopy(test_pos)), axis=0)
        np.random.shuffle(test_data)
        test_label = test_data[:, 2]
        test_pairs = test_data[:, :2]

        scores = kgrs.eval_ctr(test_pairs)
        try:
            auc = float(roc_auc_score(y_true=test_label, y_score=scores))
        except Exception:
            auc = 0.0

        users = list(get_user_pos_items(train_pos=train_pos, test_pos=test_pos)[0].keys())
        user_item_lists = kgrs.eval_topk(users=users)
        user_pos_items, user_train_pos_items = get_user_pos_items(train_pos=train_pos, test_pos=test_pos)
        ndcg5 = np.mean([
            nDCG(user_item_lists[idx], user_pos_items[user], user_train_pos_items[user])
            for idx, user in enumerate(users)
        ]) if len(users) > 0 else 0.0

        score = auc + ndcg5
        print(f"Trial {trials+1}: emb_dim={emb_dim}, margin={margin}, lr={lr}, wd={wd}, epochs={epochs} -> AUC={auc:.4f}, nDCG5={ndcg5:.4f}")
        if score > best["score"]:
            best.update({"score": score, "config": override, "auc": auc, "ndcg5": ndcg5})
        trials += 1

    print("\nBest tuning result:", best)
    return best


def evaluate(config_override: dict = None):
    train_pos, train_neg, test_pos, test_neg, n_user, n_item = load_data()
    user_pos_items, user_train_pos_items = get_user_pos_items(train_pos=train_pos, test_pos=test_pos)

    logging.disable(logging.INFO)
    torch.set_num_threads(8)

    kg_lines = open(os.path.join(DATA_DIR, 'kg.txt'), encoding='utf-8').readlines()
    start_time = time.time()

    kgrs = KGRS(
        train_pos=deepcopy(train_pos),
        train_neg=deepcopy(train_neg),
        kg_lines=kg_lines,
        n_user=n_user,
        n_item=n_item,
        config_override=config_override,
    )

    init_time = time.time() - start_time
    kgrs.training()
    train_time = time.time() - start_time - init_time

    test_data = np.concatenate((deepcopy(test_neg), deepcopy(test_pos)), axis=0)
    np.random.shuffle(test_data)
    test_label = test_data[:, 2]
    test_pairs = test_data[:, :2]

    scores = kgrs.eval_ctr(test_pairs)
    auc = float(roc_auc_score(y_true=test_label, y_score=scores))

    users = list(user_pos_items.keys())
    user_item_lists = kgrs.eval_topk(users=users)
    ndcg5 = np.mean([
        nDCG(user_item_lists[index], user_pos_items[user], user_train_pos_items[user])
        for index, user in enumerate(users)
    ]) if len(users) > 0 else 0.0

    ctr_time = time.time() - start_time - init_time - train_time
    topk_time = time.time() - start_time - init_time - train_time - ctr_time

    init_timeout = train_timeout = ctr_timeout = topk_timeout = False

    return (
        auc,
        ndcg5,
        init_timeout,
        train_timeout,
        ctr_timeout,
        topk_timeout,
        init_time,
        train_time,
        ctr_time,
        topk_time,
    )


if __name__ == '__main__':
    seed_everything(1088, workers=True)
    print("Starting hyperparameter tuning (small grid)...")
    best = tune_hyperparams(max_trials=12)
    print("Tuning finished. Best config:", best.get("config"), "AUC:", best.get("auc"), "nDCG5:", best.get("ndcg5"))

    # Build a stronger final config (based on tuning result) for full training
    final_config = best.get("config", {}) if best and best.get("config") else {}
    final_config = dict(final_config)  # copy
    # Increase capacity / training time for final model
    final_config.update({
        "emb_dim": max(final_config.get("emb_dim", 16), 64),   # larger embedding
        "epoch_num": max(final_config.get("epoch_num", 10), 60),# more epochs
        "neg_rate": max(final_config.get("neg_rate", 1.5), 2.0),# more negative samples
        "batch_size": final_config.get("batch_size", 256),
        "learning_rate": final_config.get("learning_rate", 1e-3),
        "weight_decay": final_config.get("weight_decay", 5e-4),
    })

    print("Final training config:", final_config)
    start_time = time.time()

    (auc, ndcg5, init_timeout, train_timeout, ctr_timeout, topk_timeout,
     init_time, train_time, ctr_time, topk_time) = evaluate(config_override=final_config)

    print("\n--- Result ---")
    print(f"AUC Score : {auc:.4f}")
    print(f"nDCG@5 Score : {ndcg5:.4f}")
    print("------------------------")
    print(f"⏱ Initialization Time: {init_time:.2f} seconds")
    print(f"⏱ Training Time : {train_time:.2f} seconds")
    print(f"⏱ CTR Evaluation Time: {ctr_time:.2f} seconds")
    print(f"⏱ TopK Evaluation Time: {topk_time:.2f} seconds")
    print("------------------------")
    total_time = time.time() - start_time
    print(f"⏱ Execution Time: {total_time:.2f} seconds")