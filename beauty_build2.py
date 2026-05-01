import json
import random
from bisect import bisect_right
from pathlib import Path
from collections import defaultdict

import pandas as pd


# =========================================================
# CONFIG
# =========================================================
TRAIN_CSV = Path("beauty_official_split1/All_Beauty.train.csv")
VALID_CSV = Path("beauty_official_split1/All_Beauty.valid.csv")
TEST_CSV  = Path("beauty_official_split1/All_Beauty.test.csv")

REVIEWS_JSONL = Path(r"C:\Users\Others\Desktop\reclaif\datasets\beauty\All_Beauty.jsonl")
META_JSONL = Path(r"C:\Users\Others\Desktop\reclaif\datasets\beauty\meta_All_Beauty.jsonl")

OUTPUT_JSONL = Path("beauty_prompt_examples2.jsonl")

SEQ_LEN = 10
NUM_CANDIDATES = 10
RANDOM_SEED = 42

MAX_FEATURES = 2
MAX_DESC_CHARS = 220
MAX_REVIEW_CHARS = 180
MAX_TITLE_CHARS = 140
MAX_CATEGORY_COUNT = 4


# =========================================================
# HELPERS
# =========================================================
def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Bad JSON at {path}, line {line_no}: {e}")


def clean_text(x, max_len=None):
    if x is None:
        s = ""
    elif isinstance(x, list):
        s = " ".join(str(v) for v in x if v is not None)
    else:
        s = str(x)

    s = " ".join(s.replace("\r", " ").replace("\n", " ").split())

    if max_len is not None and len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def safe_float_str(x):
    try:
        if x is None or x == "":
            return ""
        return f"{float(x):.2f}"
    except Exception:
        return ""


# =========================================================
# LOAD META
# =========================================================
def load_meta_map(path: Path):
    meta_map = {}

    for row in iter_jsonl(path):
        parent_asin = clean_text(row.get("parent_asin"))
        if not parent_asin:
            continue

        if parent_asin in meta_map:
            continue

        details = row.get("details") or {}

        brand = ""
        if isinstance(details, dict):
            for key in ["Brand", "Manufacturer", "brand", "manufacturer"]:
                if key in details and details[key]:
                    brand = clean_text(details[key])
                    break

        meta_map[parent_asin] = {
            "title": clean_text(row.get("title")),
            "store": clean_text(row.get("store")),
            "brand": brand,
            "features": [clean_text(x) for x in (row.get("features") or []) if clean_text(x)],
            "description": clean_text(row.get("description") or []),
            "price": safe_float_str(row.get("price")),
            "average_rating": safe_float_str(row.get("average_rating")),
            "rating_number": row.get("rating_number"),
        }

    return meta_map

def summarize_meta(parent_asin: str, meta_map: dict) -> str:
    meta = meta_map.get(parent_asin)

    if meta is None:
        return (
            f"item_id: {parent_asin}\n"
            f"title: [missing]\n"
            f"store: [missing]\n"
            f"brand: [missing]\n"
            f"price_usd: [missing]\n"
            f"avg_rating: [missing]\n"
            f"rating_count: [missing]\n"
            f"features: [missing]\n"
            f"description: [missing]"
        )

    lines = [
        f"item_id: {parent_asin}",
        f"title: {meta['title'] or '[missing]'}",
        f"store: {meta['store'] or '[missing]'}",
        f"brand: {meta['brand'] or '[missing]'}",
        f"price_usd: {meta['price'] or '[missing]'}",
        f"avg_rating: {meta['average_rating'] or '[missing]'}",
        f"rating_count: {meta['rating_number'] if meta['rating_number'] not in [None, ''] else '[missing]'}",
    ]

    if meta["features"]:
        lines.append(f"features: {' | '.join(meta['features'])}")
    else:
        lines.append("features: [missing]")

    if meta["description"]:
        lines.append(f"description: {meta['description']}")
    else:
        lines.append("description: [missing]")

    return "\n".join(lines)

# =========================================================
# LOAD USER REVIEW EVIDENCE
# =========================================================
def build_user_item_review_index(path: Path):
    """
    Maps (user_id, parent_asin) -> sorted list of review evidence by timestamp.
    """
    temp = defaultdict(list)

    for row in iter_jsonl(path):
        user_id = clean_text(row.get("user_id"))
        parent_asin = clean_text(row.get("parent_asin") or row.get("asin"))
        ts = row.get("timestamp")

        if not user_id or not parent_asin or not isinstance(ts, (int, float)):
            continue

        payload = {
            "rating": row.get("rating"),
            "review_title": clean_text(row.get("title")),
            "review_text": clean_text(row.get("text")),
            "verified_purchase": bool(row.get("verified_purchase", False)),
        }

        temp[(user_id, parent_asin)].append((int(ts), payload))

    index = {}
    for key, pairs in temp.items():
        pairs.sort(key=lambda x: x[0])
        times = [p[0] for p in pairs]
        payloads = [p[1] for p in pairs]
        index[key] = (times, payloads)

    return index


def get_latest_review_before(index: dict, user_id: str, parent_asin: str, cutoff_ts: int):
    key = (user_id, parent_asin)
    if key not in index:
        return None

    times, payloads = index[key]
    pos = bisect_right(times, cutoff_ts - 1) - 1

    if pos < 0:
        return None

    return payloads[pos]


def summarize_user_review(review_obj):
    if review_obj is None:
        return "user_review: [missing]"

    rating = review_obj.get("rating")
    try:
        rating_str = str(float(rating))
    except Exception:
        rating_str = "[missing]"

    title = review_obj.get("review_title") or "[missing]"
    text = review_obj.get("review_text") or "[missing]"
    verified = "true" if review_obj.get("verified_purchase", False) else "false"

    return (
        f"user_rating: {rating_str}\n"
        f"user_review_title: {title}\n"
        f"user_review_text: {text}\n"
        f"user_verified_purchase: {verified}"
    )


# =========================================================
# OFFICIAL SPLIT LOADING
# =========================================================
def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"user_id", "parent_asin", "timestamp", "history"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    df["history"] = df["history"].fillna("").astype(str)
    df["history_list"] = df["history"].apply(
        lambda x: [t for t in x.strip().split() if t]
    )
    return df


def build_item_pool(dfs):
    pool = set()
    for df in dfs:
        pool.update(df["parent_asin"].astype(str).tolist())
        for hist in df["history_list"]:
            pool.update(hist)
    return sorted(pool)


# =========================================================
# PROMPT BUILDER
# =========================================================
def build_prompt(user_id, history_ids, candidate_ids, target_timestamp, meta_map, review_index):
    history_blocks = []
    for i, parent_asin in enumerate(history_ids, start=1):
        meta_block = summarize_meta(parent_asin, meta_map)
        review_block = summarize_user_review(
            get_latest_review_before(review_index, user_id, parent_asin, target_timestamp)
        )

        history_blocks.append(
            f"[History Item {i}]\n{meta_block}\n{review_block}"
        )

    candidate_blocks = []
    for i, parent_asin in enumerate(candidate_ids, start=1):
        meta_block = summarize_meta(parent_asin, meta_map)
        candidate_blocks.append(f"[Candidate Item {i}]\n{meta_block}")

    history_text = "\n\n".join(history_blocks) if history_blocks else "[No history]"
    candidate_text = "\n\n".join(candidate_blocks)

    prompt = f"""You are a recommendation engine for beauty and personal care products.

Rank the candidate items for the user based only on the user's interaction history and the product information below.

User interaction history (oldest to newest):
{history_text}

Candidate items:
{candidate_text}

Task:
1. Infer 1-3 user preferences from the history.
2. Rank ALL {len(candidate_ids)} candidate items from most to least suitable.
3. Select only from the provided candidate list.
4. Use the item_id values exactly as given.
5. Return valid compact JSON only.

Required JSON schema:
{{"query_intent":["..."],"recommendations":[{{"rank":1,"product_id":"...","reason":"..."}}]}}
"""
    return prompt.strip()


# =========================================================
# MAIN BUILD
# =========================================================
def build_records_for_split(df, split_name, item_pool, meta_map, review_index, start_query_id):
    records = []
    query_id = start_query_id

    for row_idx, row in df.iterrows():
        user_id = str(row["user_id"])
        target = str(row["parent_asin"])
        target_ts = int(row["timestamp"])

        history_ids = list(row["history_list"])[-SEQ_LEN:]

        negatives_pool = [x for x in item_pool if x != target and x not in history_ids]
        if len(negatives_pool) < NUM_CANDIDATES - 1:
            continue

        rng = random.Random(RANDOM_SEED + query_id)
        negatives = rng.sample(negatives_pool, NUM_CANDIDATES - 1)

        candidates = negatives + [target]
        rng.shuffle(candidates)

        prompt = build_prompt(
            user_id=user_id,
            history_ids=history_ids,
            candidate_ids=candidates,
            target_timestamp=target_ts,
            meta_map=meta_map,
            review_index=review_index,
        )

        records.append({
            "query_id": query_id,
            "query": "beauty_next_item_recommendation",
            "split": split_name,
            "product_locale": "us",
            "source": "beauty_official_seq10_enriched",
            "candidate_product_ids": candidates,
            "prompt": prompt,
            "target_product_id": target,   # optional, useful for debugging only
        })
        query_id += 1

    return records, query_id


def save_jsonl(records, path: Path):
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    for p in [TRAIN_CSV, VALID_CSV, TEST_CSV, REVIEWS_JSONL, META_JSONL]:
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")

    print("[1/5] Loading official splits...")
    train_df = load_split(TRAIN_CSV)
    valid_df = load_split(VALID_CSV)
    test_df = load_split(TEST_CSV)

    print("[2/5] Building item pool...")
    item_pool = build_item_pool([train_df, valid_df, test_df])

    print("[3/5] Loading metadata...")
    meta_map = load_meta_map(META_JSONL)
    print(f"Loaded meta for {len(meta_map)} parent_asin")

    print("[4/5] Building user review index...")
    review_index = build_user_item_review_index(REVIEWS_JSONL)
    print(f"Built review index for {len(review_index)} (user_id, parent_asin) pairs")

    print("[5/5] Building enriched prompt examples...")
    all_records = []
    next_query_id = 0

    train_records, next_query_id = build_records_for_split(
        train_df, "train", item_pool, meta_map, review_index, next_query_id
    )
    valid_records, next_query_id = build_records_for_split(
        valid_df, "valid", item_pool, meta_map, review_index, next_query_id
    )
    test_records, next_query_id = build_records_for_split(
        test_df, "test", item_pool, meta_map, review_index, next_query_id
    )

    all_records.extend(train_records)
    all_records.extend(valid_records)
    all_records.extend(test_records)

    save_jsonl(all_records, OUTPUT_JSONL)

    print(f"\nSaved: {OUTPUT_JSONL}")
    print(f"Train records: {len(train_records)}")
    print(f"Valid records: {len(valid_records)}")
    print(f"Test records : {len(test_records)}")
    print(f"Total records: {len(all_records)}")


if __name__ == "__main__":
    main()