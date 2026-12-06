import argparse
import gc
import pickle
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
import scipy.sparse as sp
import torch
from catboost import CatBoostRanker, Pool as CbPool
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
WORKERS = 10
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
URL_TOK = re.compile(r"[a-zа-яё0-9]+")

BM25F_PARAMS = dict(k1=1.0, b_title=0.6, b_body=0.4, w_title=8.0, w_body=1.0)
MAX_BODY_CHARS = 4000
MAX_BODY_LEMMAS = 300

BI_MODEL = "intfloat/multilingual-e5-small"
BI_SUFFIX = "e5s"
BI_BODY_CHARS, BI_MAXLEN, BI_BATCH = 400, 128, 64
BI_Q_MAXLEN = 64
BI_D_PREFIX, BI_Q_PREFIX = "passage: ", "query: "

_morph = pymorphy3.MorphAnalyzer()
_lemma_cache = {}


def _init_worker():
    global _morph
    _morph = pymorphy3.MorphAnalyzer()


def lemmatize_text(text, limit=None):
    if not isinstance(text, str) or not text:
        return ""
    toks = TOKEN_RE.findall(text.lower())[:limit]
    out = []
    for tok in toks:
        lem = _lemma_cache.get(tok)
        if lem is None:
            lem = _morph.parse(tok)[0].normal_form
            _lemma_cache[tok] = lem
        out.append(lem)
    return " ".join(out)


# ---------- загрузка ----------
def load_train_pairs():
    df = pd.read_csv(DATA_DIR / "vkmarco-doctrain-qrels.tsv", sep=r"\s+", header=None,
                     names=["QueryId", "Q0", "DocumentId", "Label"], dtype=str)
    df["Label"] = df.Label.astype(int)
    return df[["QueryId", "DocumentId", "Label"]].sort_values(
        ["QueryId", "DocumentId"]).reset_index(drop=True)


def load_queries(name):
    return pd.read_csv(DATA_DIR / name, sep="\t", header=None,
                       names=["QueryId", "QueryText"], dtype=str)


def load_query_lemmas():
    out = {}
    for name in ("vkmarco-doctrain-queries.tsv", "vkmarco-doceval-queries.tsv"):
        for qid, text in load_queries(name).itertuples(index=False, name=None):
            out[qid] = lemmatize_text(text)
    return out


def load_eval_objects():
    return pd.read_csv(DATA_DIR / "objects.csv", dtype=str)


# ---------- кэш документов ----------
def clean(text):
    return (text or "").replace("\t", " ").replace("\n", " ").strip()


def collect_docs():
    t0 = time.time()
    qrels = pd.read_csv(DATA_DIR / "vkmarco-doctrain-qrels.tsv", sep=r"\s+", header=None,
                        names=["QueryId", "Q0", "DocumentId", "Label"], dtype=str)
    objs = pd.read_csv(DATA_DIR / "objects.csv", dtype=str)
    need = set(qrels.DocumentId) | set(objs.DocumentId)
    print(f"нужно документов: {len(need)}")

    found = 0
    with open(DATA_DIR / "vkmarco-docs.tsv", encoding="utf-8", errors="replace") as src, \
            open(CACHE_DIR / "docs_raw.tsv", "w", encoding="utf-8") as raw, \
            open(CACHE_DIR / "docs_url.tsv", "w", encoding="utf-8") as urls:
        for line in tqdm(src, desc="corpus", total=1258656):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4 or parts[0] not in need:
                continue
            raw.write(f"{parts[0]}\t{clean(parts[2])}\t{clean(parts[3][:MAX_BODY_CHARS])}\n")
            urls.write(f"{parts[0]}\t{clean(parts[1])}\n")
            found += 1
    print(f"отобрано {found} за {time.time()-t0:.0f} с")


def lemmatize_rows(rows):
    return [(did, lemmatize_text(t), lemmatize_text(b, MAX_BODY_LEMMAS))
            for did, t, b in rows]


def build_lemmas():
    src = CACHE_DIR / "docs_raw.tsv"
    total = sum(1 for _ in open(src, encoding="utf-8"))
    with open(CACHE_DIR / "docs_lemma.tsv", "w", encoding="utf-8") as dst, \
            Pool(WORKERS, initializer=_init_worker) as pool:
        reader = pd.read_csv(src, sep="\t", dtype=str, chunksize=2000, quoting=3,
                             header=None, names=["DocumentId", "Title", "Body"])
        for chunk in tqdm(reader, total=total // 2000 + 1, desc="lemmas"):
            rows = list(chunk.itertuples(index=False, name=None))
            batches = [rows[i:i + 100] for i in range(0, len(rows), 100)]
            for res in pool.imap(lemmatize_rows, batches):
                for did, t, b in res:
                    dst.write(f"{did}\t{t}\t{b}\n")


def ensure_cache():
    if not (CACHE_DIR / "docs_raw.tsv").exists() or not (CACHE_DIR / "docs_url.tsv").exists():
        collect_docs()
    if not (CACHE_DIR / "docs_lemma.tsv").exists():
        build_lemmas()


# ---------- статистики ----------
def term_counts(tokens, term_to_id):
    ids = [term_to_id[t] for t in tokens if t in term_to_id]
    if not ids:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    uniq, cnt = np.unique(np.asarray(ids, dtype=np.int32), return_counts=True)
    return uniq.astype(np.int32), cnt.astype(np.int32)


def build_stats():
    path = CACHE_DIR / "bm25f_stats.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)

    q_lemmas = load_query_lemmas()
    vocab = sorted({t for text in q_lemmas.values() for t in text.split()})
    term_to_id = {t: i for i, t in enumerate(vocab)}
    n_terms = len(vocab)
    print(f"терминов в запросах: {n_terms}")

    src = CACHE_DIR / "docs_lemma.tsv"
    total = sum(1 for _ in open(src, encoding="utf-8"))
    doc_ids = []
    title_lens, body_lens = np.zeros(total, np.float32), np.zeros(total, np.float32)
    t_idx, t_dat, b_idx, b_dat, t_ptr, b_ptr = [], [], [], [], [0], [0]

    reader = pd.read_csv(src, sep="\t", dtype=str, chunksize=10000, quoting=3,
                         header=None, names=["DocumentId", "Title_lemma", "Body_lemma"])
    row = 0
    for chunk in tqdm(reader, total=total // 10000 + 1, desc="stats"):
        for did, title, body in chunk.itertuples(index=False, name=None):
            doc_ids.append(did)
            t_tok = title.split() if isinstance(title, str) else []
            b_tok = body.split() if isinstance(body, str) else []
            title_lens[row], body_lens[row] = len(t_tok), len(b_tok)

            ids, cnt = term_counts(t_tok, term_to_id)
            t_idx.append(ids); t_dat.append(cnt); t_ptr.append(t_ptr[-1] + len(ids))
            ids, cnt = term_counts(b_tok, term_to_id)
            b_idx.append(ids); b_dat.append(cnt); b_ptr.append(b_ptr[-1] + len(ids))
            row += 1

    shape = (len(doc_ids), n_terms)
    title_csr = sp.csr_matrix((np.concatenate(t_dat), np.concatenate(t_idx), np.asarray(t_ptr)),
                              shape=shape)
    body_csr = sp.csr_matrix((np.concatenate(b_dat), np.concatenate(b_idx), np.asarray(b_ptr)),
                             shape=shape)

    df = (np.bincount(title_csr.indices.astype(np.int64), minlength=n_terms)
          + np.bincount(body_csr.indices.astype(np.int64), minlength=n_terms)).astype(np.float32)
    idf = np.log((len(doc_ids) - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

    stats = dict(term_to_id=term_to_id, idf=idf, title_csr=title_csr, body_csr=body_csr,
                 title_lens=title_lens, body_lens=body_lens,
                 avg_title_len=float(title_lens.mean()), avg_body_len=float(body_lens.mean()),
                 doc_ids=doc_ids, q_lemmas=q_lemmas)
    with open(path, "wb") as f:
        pickle.dump(stats, f)
    return stats


# ---------- текстовые признаки ----------
FEATURE_NAMES = ["bm25f", "bm25_title", "bm25_body", "match_ratio",
                 "title_len", "body_len", "query_len"]


def row_tf(X, row, tids):
    s, e = X.indptr[row], X.indptr[row + 1]
    idx = X.indices[s:e]
    out = np.zeros(len(tids), dtype=np.float32)
    if len(idx) == 0:
        return out
    pos = np.clip(np.searchsorted(idx, tids), 0, len(idx) - 1)
    hit = idx[pos] == tids
    out[hit] = X.data[s + pos[hit]]
    return out


def query_features(q_tids, rows, stats, p):
    n = len(rows)
    F = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    if n == 0 or len(q_tids) == 0:
        return F

    tf_t = np.stack([row_tf(stats["title_csr"], r, q_tids) for r in rows])
    tf_b = np.stack([row_tf(stats["body_csr"], r, q_tids) for r in rows])

    idf = stats["idf"][q_tids]
    k1 = p["k1"]
    nt = 1 - p["b_title"] + p["b_title"] * stats["title_lens"][rows] / stats["avg_title_len"]
    nb = 1 - p["b_body"] + p["b_body"] * stats["body_lens"][rows] / stats["avg_body_len"]

    tf = p["w_title"] * tf_t / nt[:, None] + p["w_body"] * tf_b / nb[:, None]
    F[:, 0] = (idf * tf * (k1 + 1) / (tf + k1)).sum(1)
    F[:, 1] = (idf * tf_t * (k1 + 1) / (tf_t + k1)).sum(1)
    F[:, 2] = (idf * tf_b * (k1 + 1) / (tf_b + k1)).sum(1)
    F[:, 3] = ((tf_t + tf_b) > 0).sum(1) / len(q_tids)
    F[:, 4] = np.log1p(stats["title_lens"][rows])
    F[:, 5] = np.log1p(stats["body_lens"][rows])
    F[:, 6] = len(q_tids)
    return F


def build_text_features(pairs, stats):
    doc_row = {d: i for i, d in enumerate(stats["doc_ids"])}
    term_to_id = stats["term_to_id"]
    X = np.zeros((len(pairs), len(FEATURE_NAMES)), np.float32)
    didn = pairs.DocumentId.values
    groups = pairs.groupby("QueryId").indices

    for qid, pos in tqdm(groups.items(), total=len(groups), desc="text feats"):
        q_tids = np.asarray([term_to_id[t] for t in stats["q_lemmas"].get(qid, "").split()
                             if t in term_to_id], dtype=np.int32)
        rows = np.asarray([doc_row.get(d, -1) for d in didn[pos]], dtype=np.int64)
        ok = rows >= 0
        if ok.any():
            X[pos[ok]] = query_features(q_tids, rows[ok], stats, BM25F_PARAMS)
    return X


# ---------- bi-encoder ----------
def load_bi():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BI_MODEL)
    mdl = AutoModel.from_pretrained(BI_MODEL).eval()
    print(f"bi-encoder: {BI_MODEL} | размерность {mdl.config.hidden_size}")
    return tok, mdl


@torch.no_grad()
def embed(tok, mdl, texts, maxlen, batch=BI_BATCH):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True,
                  max_length=maxlen, return_tensors="pt")
        h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        v = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy().astype("float16"))
    return np.concatenate(out) if out else None


def ensure_doc_ids(stats):
    path = CACHE_DIR / f"doc_ids_{BI_SUFFIX}.txt"
    if path.exists():
        ids = path.read_text(encoding="utf-8").split("\n")
        if len(ids) == len(stats["doc_ids"]):
            return ids
        print("doc_ids не совпадают по длине — перезаписываю")
    path.write_text("\n".join(stats["doc_ids"]), encoding="utf-8")
    return stats["doc_ids"]


def ensure_doc_emb(doc_ids):
    path = CACHE_DIR / f"doc_emb_{BI_SUFFIX}.npy"
    prog = CACHE_DIR / f"doc_emb_{BI_SUFFIX}.progress"
    n = len(doc_ids)

    if path.exists() and prog.exists() and int(prog.read_text()) >= n:
        emb = np.load(path, mmap_mode="r")
        print(f"эмбеддинги документов из кэша: {emb.shape}")
        return emb

    tok, mdl = load_bi()
    dim = mdl.config.hidden_size
    emb = np.lib.format.open_memmap(path, mode="w+" if not path.exists() else "r+",
                                    dtype="float16", shape=(n, dim))
    doc_row = {d: i for i, d in enumerate(doc_ids)}
    start = int(prog.read_text()) if prog.exists() else 0
    if start:
        print(f"продолжаю с {start}/{n}")

    reader = pd.read_csv(CACHE_DIR / "docs_raw.tsv", sep="\t", dtype=str, chunksize=2000,
                         quoting=3, header=None, names=["DocumentId", "Title", "Body"])
    bar = tqdm(total=n, initial=start, desc="doc emb", unit="doc")
    done, t1 = start, time.time()

    for chunk in reader:
        rows, texts = [], []
        for did, title, body in chunk.itertuples(index=False, name=None):
            r = doc_row.get(did, -1)
            if r < 0 or r < start:
                continue
            rows.append(r)
            t = title if isinstance(title, str) else ""
            b = body if isinstance(body, str) else ""
            texts.append(BI_D_PREFIX + t + " " + b[:BI_BODY_CHARS])

        if not rows:
            continue

        vec = embed(tok, mdl, texts, BI_MAXLEN)
        for r, v in zip(rows, vec):
            emb[r] = v
            done += 1
        emb.flush()
        prog.write_text(str(done))
        bar.update(len(rows))

        speed = (done - start) / max(time.time() - t1, 1e-6)
        bar.set_postfix(док_с=f"{speed:.0f}", осталось_мин=f"{(n-done)/max(speed,1e-6)/60:.0f}")

    bar.close()
    print(f"эмбеддинги документов: {(time.time()-t1)/60:.0f} мин -> {path.name}")
    del tok, mdl
    gc.collect()
    return np.load(path, mmap_mode="r")


def ensure_query_emb():
    path = CACHE_DIR / f"query_emb_{BI_SUFFIX}.npy"
    ids_path = CACHE_DIR / f"query_ids_{BI_SUFFIX}.txt"
    if path.exists() and ids_path.exists():
        print(f"эмбеддинги запросов из кэша: {np.load(path).shape}")
        return np.load(path), ids_path.read_text(encoding="utf-8").split("\n")

    q_text = {}
    for f in ("vkmarco-doctrain-queries.tsv", "vkmarco-doceval-queries.tsv"):
        df = load_queries(f)
        q_text.update(dict(zip(df.QueryId, df.QueryText)))
    qids = sorted(q_text)

    tok, mdl = load_bi()
    vec = embed(tok, mdl, [BI_Q_PREFIX + q_text[q] for q in qids], BI_Q_MAXLEN)
    np.save(path, vec)
    ids_path.write_text("\n".join(qids), encoding="utf-8")
    print(f"эмбеддинги запросов: {len(qids)} -> {path.name}")

    del tok, mdl
    gc.collect()
    return vec, qids


def cos_feature(pairs, doc_emb, q_emb, qids, doc_ids):
    dpos = {d: i for i, d in enumerate(doc_ids)}
    qpos = {q: i for i, q in enumerate(qids)}
    qidx = np.fromiter((qpos[q] for q in pairs.QueryId), np.int64, len(pairs))
    didx = np.fromiter((dpos[d] for d in pairs.DocumentId), np.int64, len(pairs))

    out = np.zeros(len(pairs), np.float32)
    for s in range(0, len(pairs), 50000):
        sl = slice(s, s + 50000)
        out[sl] = np.einsum("ij,ij->i",
                            q_emb[qidx[sl]].astype(np.float32),
                            doc_emb[didx[sl]].astype(np.float32))
    return out


# ---------- URL-признаки ----------
TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
              ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l",
               "m", "n", "o", "p", "r", "s", "t", "u", "f", "h", "ts", "ch",
               "sh", "sch", "", "y", "", "e", "yu", "ya"]))
URL_NAMES = ["coverage_url", "tf_sum_url", "q_words_in_domain",
             "url_len", "url_tokens", "url_depth", "url_is_root",
             "tld_ru", "tld_com", "tld_rf", "domain_docs_q", "domain_docs_all"]


def translit(s):
    return "".join(TR.get(c, c) for c in s)


def get_domain(url):
    u = re.sub(r"^https?://", "", (url or "").lower())
    host = u.split("/")[0].split(":")[0]
    return host[4:] if host.startswith("www.") else host


def build_url_features(pairs, stats):
    urls = {}
    for chunk in pd.read_csv(CACHE_DIR / "docs_url.tsv", sep="\t", dtype=str, quoting=3,
                             chunksize=50000, header=None, names=["DocumentId", "URL"]):
        urls.update(dict(zip(chunk.DocumentId, chunk.URL)))

    doc_ids = stats["doc_ids"]
    doc_row = {d: i for i, d in enumerate(doc_ids)}
    url_by_doc = [urls.get(d, "") for d in doc_ids]
    dom_by_doc = [get_domain(u) for u in url_by_doc]
    tok_by_doc = [set(URL_TOK.findall(u.lower())) for u in url_by_doc]
    dom_count = Counter(dom_by_doc)

    U = np.zeros((len(pairs), len(URL_NAMES)), np.float32)
    didn = pairs.DocumentId.values

    for qid, pos in tqdm(pairs.groupby("QueryId").indices.items(),
                         total=pairs.QueryId.nunique(), desc="url feats"):
        q_tr = [translit(t) for t in stats["q_lemmas"].get(qid, "").split()
                if re.search(r"[а-яё]", t)]
        if not q_tr:
            continue

        rows = [doc_row.get(d, -1) for d in didn[pos]]
        doms = [dom_by_doc[i] if i >= 0 else "" for i in rows]
        dom_q = Counter(doms)

        for j, (p, i) in enumerate(zip(pos, rows)):
            if i < 0:
                continue
            u, toks, dom = url_by_doc[i], tok_by_doc[i], dom_by_doc[i]
            hits = sum(t in toks for t in q_tr)

            U[p, 0] = hits / len(q_tr)
            U[p, 1] = hits
            U[p, 2] = sum(t in set(URL_TOK.findall(dom)) for t in q_tr) / len(q_tr)
            U[p, 3] = len(u)
            U[p, 4] = len(toks)
            U[p, 5] = sum(1 for s in re.sub(r"^https?://", "", u.lower()).split("/")[1:] if s)
            U[p, 6] = float(U[p, 5] == 0)
            U[p, 7] = float(dom.endswith(".ru"))
            U[p, 8] = float(dom.endswith(".com"))
            U[p, 9] = float(dom.endswith(".рф") or dom.endswith(".xn--p1ai"))
            U[p, 10] = dom_q[dom]
            U[p, 11] = dom_count[dom]
    return U


# ---------- сборка ----------
def group_ids(df):
    return np.unique(df.QueryId.values, return_inverse=True)[1]


def add_query_norm(X, gid):
    Z = np.zeros_like(X)
    for g in np.unique(gid):
        idx = gid == g
        block = X[idx]
        Z[idx] = (block - block.mean(0)) / (block.std(0) + 1e-6)
    return np.hstack([X, Z])


def build_matrix(pairs, stats, doc_emb, q_emb, qids, doc_ids):
    text = build_text_features(pairs, stats)
    cos = cos_feature(pairs, doc_emb, q_emb, qids, doc_ids)[:, None]
    urls = build_url_features(pairs, stats)
    return add_query_norm(np.hstack([text, cos, urls]), group_ids(pairs))


# ---------- запуск ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--submission_file")
    args = parser.parse_args()

    global DATA_DIR
    DATA_DIR = Path(args.data_dir).resolve()

    torch.set_num_threads(10)
    t0 = time.time()

    ensure_cache()
    stats = build_stats()
    print(f"кэш и статистики: {time.time()-t0:.0f} с")

    doc_ids = ensure_doc_ids(stats)
    doc_emb = ensure_doc_emb(doc_ids)
    q_emb, qids = ensure_query_emb()
    print(f"эмбеддинги готовы: {time.time()-t0:.0f} с")

    pairs = load_train_pairs()
    X = build_matrix(pairs, stats, doc_emb, q_emb, qids, doc_ids)
    print(f"матрица: {X.shape} за {time.time()-t0:.0f} с")

    y, gid = pairs.Label.values, group_ids(pairs)
    rng = np.random.RandomState(SEED)
    uniq = np.unique(gid)
    val_q = rng.choice(uniq, size=len(uniq) // 10, replace=False)
    is_val = np.isin(gid, val_q)
    _, g_tr = np.unique(gid[~is_val], return_inverse=True)
    _, g_va = np.unique(gid[is_val], return_inverse=True)

    model = CatBoostRanker(
        iterations=1200, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        loss_function="YetiRank", eval_metric="NDCG:top=10",
        random_seed=SEED, border_count=128, thread_count=8,
        early_stopping_rounds=100, use_best_model=True, verbose=100,
    )
    model.fit(CbPool(X[~is_val], label=y[~is_val], group_id=g_tr),
              eval_set=CbPool(X[is_val], label=y[is_val], group_id=g_va))
    print(f"обучено за {time.time()-t0:.0f} с, best_iter={model.get_best_iteration()}")

    if args.submission_file:
        objs = load_eval_objects()
        order = np.argsort(objs.QueryId.values, kind="stable")
        scored = objs.iloc[order].reset_index(drop=True)

        Xt = build_matrix(scored, stats, doc_emb, q_emb, qids, doc_ids)
        scores = np.zeros(len(objs), dtype=np.float64)
        scores[order] = model.predict(Xt)

        sub = pd.DataFrame({"ObjectId": objs.ObjectId.values, "Score": scores})

        sub.to_csv(args.submission_file, index=False)
        print(f"сабмит: {args.submission_file} ({len(sub)} строк)")

    print(f"всего {time.time()-t0:.0f} с")


if __name__ == "__main__":
    main()
    