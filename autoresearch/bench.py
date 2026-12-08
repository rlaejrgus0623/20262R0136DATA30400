"""LOCKED benchmark definition shared by the pipeline and the scorer (do not edit during research).

The validation benchmark is fixed so that every experiment is compared on exactly the same queries:

  split     train_gold.json is split by product ID with numpy default_rng(42): holdout 10%, tune 10%,
            fit 80% (identical to retrieval.split_training as used for v1-v10).
  real      every holdout query with its 5 reviews; its gold product has no known reviews.
  seen      every holdout query with reviews[:3] as the query; its gold product's reviews[3:] are known
            (as if it were a training product). Tests the case "gold is a training product".
  unseen    the same 3-review queries with nothing known about the gold.
  J         0.54 * R@10(real) + 0.46 * R@10(seen): the test mixture (about 46% of test gold products are
            training products, estimated in v6 and confirmed by Kaggle for v6-v10).

The worker scores with its own pinned copy of this file and of evaluate.py; an experiment that edits
these files cannot change how it is scored. Only the standard library and numpy are used.
"""
import hashlib
import json

import numpy as np

SEED = 42
SEEN_SHARE = 0.46           # weight of the "seen" part in J (test share of training-product golds)
PROXY_QUERY_REVIEWS = (0, 1, 2)
PROXY_KNOWN_REVIEWS = (3, 4)
PARTS = ("real", "seen", "unseen")
VERSION = 1


def split_training(train, rng):
    """fit / tune / holdout rows by product ID (exactly the v1-v10 split)."""
    ids = sorted({row["item_id"] for row in train})
    if len(ids) < 3:
        raise ValueError("Training needs at least three different products.")
    order = rng.permutation(len(ids))
    hold_count = max(1, len(ids) // 10)
    hold = {ids[i] for i in order[:hold_count]}
    tune = {ids[i] for i in order[hold_count:2 * hold_count]}
    return (
        [row for row in train if row["item_id"] not in hold | tune],
        [row for row in train if row["item_id"] in tune],
        [row for row in train if row["item_id"] in hold],
    )


def splits(train):
    """The fixed split: the first draw of default_rng(42), as in retrieval.run."""
    return split_training(train, np.random.default_rng(SEED))


def manifest(hold_rows):
    """Identity of the validation benchmark. The pipeline writes it next to its predictions and the
    scorer recomputes it; a mismatch means the experiment evaluated something else."""
    ids = [row["query_id"] for row in hold_rows]
    body = {
        "version": VERSION,
        "n_holdout": len(ids),
        "holdout_query_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "proxy_query_reviews": list(PROXY_QUERY_REVIEWS),
        "proxy_known_reviews": list(PROXY_KNOWN_REVIEWS),
        "seen_share": SEEN_SHARE,
    }
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def J(real, seen):
    return (1 - SEEN_SHARE) * real + SEEN_SHARE * seen
