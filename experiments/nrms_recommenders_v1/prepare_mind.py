"""우리 1pos4neg (train / validation 절반 / test) → Microsoft Recommenders NRMS · NAML 이 읽는 MIND 형식.

    python experiments/nrms_recommenders_v1/prepare_mind.py \
        --train <train 1pos4neg> --validation <validation 절반> --test <test 1pos4neg> \
        --articles data/raw/articles.parquet --fasttext ~/minji/fasttext/cc.da.300.vec.gz --out <폴더> [--view title]

--view (기사에서 어떤 텍스트를 어느 칸에 넣을지)
  title           (기본, 예전과 같음) 제목 칸 = 제목.                                           → NRMS
  title_subtitle  제목 칸 = 제목 + 부제목 (제목이 앞이라 잘려도 제목은 남는다).                    → NRMS
  naml_a          (교수님 12/4 결정 = A) 제목 칸 = 제목 + 부제목 (title_subtitle 과 같음), 본문 칸 = 본문,
                  카테고리 칸 = category, 하위 카테고리 칸 = subcategory 중 하나 (--subcat, 없으면 빈 값 → 0번).   → NAML
                  본문 칸에 원 논문처럼 실제 본문이 들어가고, 제목 칸은 NRMS 제목 + 부제목 실험과 같다.
  naml            (B, 12/4 이전 방식) 제목 칸 = 제목, 본문 칸 = 부제목 + 본문, 카테고리 · 하위 카테고리는 naml_a 와 같음.
                  MIND 에서 NAML 의 본문 칸에는 abstract 가 들어가서, EB-NeRD 의 abstract 에 해당하는 부제목을
                  앞에 두고 본문을 이어 붙였다. 본문 칸은 앞 --body-size 단어만 쓴다.
--subcat (naml_a · naml: 하위 카테고리 칸에 subcategory 목록의 어느 것을 넣을지. MIND 는 기사마다 하나, EB-NeRD 는 0~5개)
  last   (기본, 12/4 결정) 마지막 = 가장 좁은 분류. 목록은 넓은 → 좁은 순서다(이웃한 쌍 7,326개 모두 뒤 번호가 앞 번호에 포함).
         MIND 의 하위 카테고리(예: football_nfl)와 뜻이 같고, Adressa 에서 NewsRecLib 이 경로의 마지막 단계를 쓴 것과 같다.
  first  첫 번째 = 가장 넓은 분류 (12/4 저녁 이전 방식).
  title_subtitle · naml_a · naml 은 모델이 읽는 길이(--title-size 30, --body-size 50 = 공개 코드 MIND 설정)까지만 단어 사전에 넣고,
  news.tsv 의 긴 칸(제목 + 부제목, 부제목 + 본문)은 그 길이까지 자른 단어를 공백으로 이어 쓴다 (공개 코드 토크나이저로
  다시 잘라도 같은 단어가 나온다). 잘린 비율은 vocab_stats.json 에 남긴다.

결과 (폴더가 이미 있으면 멈춤)
  news.tsv                     모든 split 의 기사 하나로 (기사 번호, 카테고리, 하위 카테고리, 제목 칸, 본문 칸, -, -, -).
                               title · title_subtitle 은 카테고리 · 본문 칸이 비어 있다 ('-', '').
                               공개 코드 반복자는 처음 읽은 기사 파일을 기억하므로 split 마다 다른 파일을 쓰지 않는다.
  {train,valid,test}_behaviors.tsv   1pos4neg 한 행 = 한 줄: impression_id, user_id, 시각, history(공백), 후보-정답표시(공백)
  {train,valid,test}_meta.parquet    줄 순서 그대로 impression_id · user_id · 시각 · 후보 · 정답 · 후보 c1 · c2 (점수 파일 만들 때 씀)
  word_dict.pkl, embedding.npy, uid2index.pkl   공개 코드가 요구하는 사전들
  vert_dict.pkl, subvert_dict.pkl                (naml 만) 카테고리 · 하위 카테고리 사전 (1부터, 0 = 모름)
  vocab_stats.json
단어: 공개 코드의 word_tokenize (소문자, [\\w]+|[.,!?;|]) 로 자른 단어. 사전 = 모든 기사의 (모델이 읽는) 단어 중 fastText 에 있는 것
  + train 기사에만 있고 fastText 에 없는 것 (0 벡터로 시작, 학습 중 갱신). 그 밖은 0번 (모름).
  fastText 조회 순서: 소문자 → 첫 글자 대문자 → 대문자. 정답 라벨은 쓰지 않으므로 test 기사 제목 단어의 사전 벡터는 누설이 아니다.
"""
import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
from recommenders.models.newsrec.newsrec_utils import word_tokenize

COLS = ["impression_id", "user_id", "impression_time", "history_article_ids", "candidate_article_ids", "candidate_labels",
        "candidate_c1", "candidate_c2"]


def clean(s) -> str:
    return " ".join(str(s or "").split())   # 탭 · 줄바꿈 제거


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--articles", required=True)
    ap.add_argument("--fasttext", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", choices=["title", "title_subtitle", "naml_a", "naml"], default="title")
    ap.add_argument("--title-size", type=int, default=30, help="title_subtitle · naml: 제목 칸 단어 수 (공개 코드 설정)")
    ap.add_argument("--body-size", type=int, default=50, help="naml: 본문 칸 단어 수 (공개 코드 설정)")
    ap.add_argument("--subcat", choices=["last", "first"], default="last", help="naml: 하위 카테고리 목록에서 넣을 것")
    ap.add_argument("--limit", type=int, default=0, help="(테스트용) 각 파일 앞 N행만")
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    if out.exists():
        sys.exit(f"멈춤: {out} 가 이미 있습니다 (덮어쓰지 않음)")

    D = {}
    for k, f in [("train", a.train), ("valid", a.validation), ("test", a.test)]:
        d = pl.read_parquet(f, columns=COLS)
        if a.limit:
            d = d.head(a.limit)
        lab = np.array(d["candidate_labels"].to_list())
        if lab.shape[1] != 5 or not (lab.sum(1) == 1).all():
            sys.exit(f"{f}: 행마다 후보 5개 · 정답 1개여야 합니다")
        if (d["history_article_ids"].list.len() == 0).any():
            sys.exit(f"{f}: history 가 빈 행이 있습니다")
        D[k] = d
        print(f"{k}: {d.height:,}행")

    ids = {k: set(x for col in ("history_article_ids", "candidate_article_ids") for row in d[col].to_list() for x in row) for k, d in D.items()}
    all_ids = sorted(set().union(*ids.values()))
    arts = pl.read_parquet(a.articles, columns=["article_id", "title", "subtitle", "body", "category", "subcategory"])
    title = dict(zip(arts["article_id"].to_list(), arts["title"].to_list()))
    miss = [x for x in all_ids if x not in title]
    extra_stats = {"view": a.view}
    if a.view == "title":                       # 예전과 똑같이 (제목 단어 전부를 사전에)
        title_col = {x: clean(title.get(x, "")) for x in all_ids}
        toks = {x: word_tokenize(title_col[x]) for x in all_ids}
        body_col, body_toks = {x: "" for x in all_ids}, {x: [] for x in all_ids}
    else:
        sub = dict(zip(arts["article_id"].to_list(), arts["subtitle"].to_list()))
        body = dict(zip(arts["article_id"].to_list(), arts["body"].to_list()))
        if a.view == "title_subtitle":
            full = {x: word_tokenize(clean(f"{title.get(x) or ''} {sub.get(x) or ''}")) for x in all_ids}
            body_full = {x: [] for x in all_ids}
        elif a.view == "naml_a":                # 제목 칸 = 제목 + 부제목, 본문 칸 = 본문
            full = {x: word_tokenize(clean(f"{title.get(x) or ''} {sub.get(x) or ''}")) for x in all_ids}
            body_full = {x: word_tokenize(clean(body.get(x) or "")) for x in all_ids}
        else:
            full = {x: word_tokenize(clean(title.get(x, ""))) for x in all_ids}
            body_full = {x: word_tokenize(clean(f"{sub.get(x) or ''} {body.get(x) or ''}")) for x in all_ids}
        toks = {x: t[:a.title_size] for x, t in full.items()}
        body_toks = {x: t[:a.body_size] for x, t in body_full.items()}
        title_col = {x: " ".join(t) for x, t in toks.items()}
        body_col = {x: " ".join(t) for x, t in body_toks.items()}
        n = max(1, len(all_ids))
        extra_stats.update({
            "title_size": a.title_size, "title_slot_tokens_mean": sum(map(len, full.values())) / n,
            "title_slot_truncated_share": sum(len(t) > a.title_size for t in full.values()) / n})
        if a.view in ("naml", "naml_a"):
            extra_stats.update({
                "body_size": a.body_size, "body_slot_tokens_mean_before_cut": sum(map(len, body_full.values())) / n,
                "body_slot_truncated_share": sum(len(t) > a.body_size for t in body_full.values()) / n,
                "body_slot_empty_share": sum(len(t) == 0 for t in body_toks.values()) / n})
    vert = {x: "-" for x in all_ids}
    subvert = {x: "-" for x in all_ids}
    if a.view in ("naml", "naml_a"):
        cat = dict(zip(arts["article_id"].to_list(), arts["category"].to_list()))
        subc = dict(zip(arts["article_id"].to_list(), arts["subcategory"].to_list()))
        vert = {x: "" if cat.get(x) is None else str(cat[x]) for x in all_ids}
        pick = -1 if a.subcat == "last" else 0
        subvert = {x: str(subc[x][pick]) if subc.get(x) is not None and len(subc[x]) else "" for x in all_ids}
        vert_dict = {v: i + 1 for i, v in enumerate(sorted({v for v in vert.values() if v}, key=int))}
        subvert_dict = {v: i + 1 for i, v in enumerate(sorted({v for v in subvert.values() if v}, key=int))}
        extra_stats.update({"subcat": a.subcat, "vert_num": len(vert_dict) + 1, "subvert_num": len(subvert_dict) + 1,
                            "vert_missing_share": sum(v == "" for v in vert.values()) / max(1, len(all_ids)),
                            "subvert_missing_share": sum(v == "" for v in subvert.values()) / max(1, len(all_ids))})
    all_toks = {x: toks[x] + body_toks[x] for x in all_ids}
    all_words = {w for t in all_toks.values() for w in t}
    train_words = {w for x in ids["train"] for w in all_toks[x]}

    want = {}
    for w in all_words:
        for rank, f in enumerate(dict.fromkeys((w, w.capitalize(), w.upper()))):
            want.setdefault(f, []).append((w, rank))
    found, dim = {}, None
    ft = str(Path(a.fasttext).expanduser())
    with (gzip.open if ft.endswith(".gz") else open)(ft, "rt", encoding="utf-8", errors="ignore") as fh:
        first = fh.readline().split()
        if len(first) != 2:
            fh.seek(0)
        for line in fh:
            sp = line.rstrip().split(" ")
            hits = want.get(sp[0])
            if not hits:
                continue
            vec = np.asarray(sp[1:], dtype=np.float32)
            dim = dim or len(vec)
            if len(vec) != dim:
                continue
            for w, rank in hits:
                if w not in found or found[w][0] > rank:
                    found[w] = (rank, vec)
    if not found:
        sys.exit("fastText 에서 단어를 하나도 못 찾았습니다")
    vocab = sorted(set(found) | train_words)
    word_dict = {w: i + 1 for i, w in enumerate(vocab)}          # 0 = 패딩 · 모름
    emb = np.zeros((len(vocab) + 1, dim), dtype=np.float32)
    for w, (_, v) in found.items():
        emb[word_dict[w]] = v

    out.mkdir(parents=True)
    with open(out / "news.tsv", "w", encoding="utf-8") as f:
        for x in all_ids:
            f.write(f"{x}\t{vert[x]}\t{subvert[x]}\t{title_col[x]}\t{body_col[x]}\t\t[]\t[]\n")
    users = sorted({u for d in D.values() for u in d["user_id"].to_list()})
    uid2index = {str(u): i + 1 for i, u in enumerate(users)}
    for k, d in D.items():
        with open(out / f"{k}_behaviors.tsv", "w", encoding="utf-8") as f:
            for imp, u, t, h, c, y in zip(d["impression_id"].to_list(), d["user_id"].to_list(), d["impression_time"].to_list(),
                                          d["history_article_ids"].to_list(), d["candidate_article_ids"].to_list(), d["candidate_labels"].to_list()):
                f.write(f"{imp}\t{u}\t{t}\t{' '.join(map(str, h))}\t{' '.join(f'{ci}-{yi}' for ci, yi in zip(c, y))}\n")
        d.drop("history_article_ids").write_parquet(out / f"{k}_meta.parquet")
    pickle.dump(word_dict, open(out / "word_dict.pkl", "wb"))
    pickle.dump(uid2index, open(out / "uid2index.pkl", "wb"))
    np.save(out / "embedding.npy", emb)
    if a.view in ("naml", "naml_a"):
        pickle.dump(vert_dict, open(out / "vert_dict.pkl", "wb"))
        pickle.dump(subvert_dict, open(out / "subvert_dict.pkl", "wb"))
    toks = all_toks
    n_tok = sum(len(t) for t in toks.values())
    stats = {"rows": {k: d.height for k, d in D.items()}, "articles": len(all_ids), "articles_without_title": len(miss),
             "title_words_unique": len(all_words), "vocab": len(vocab), "fasttext_found": len(found),
             "token_coverage_fasttext": sum(1 for t in toks.values() for w in t if w in found) / max(1, n_tok),
             "token_unknown": sum(1 for t in toks.values() for w in t if w not in word_dict) / max(1, n_tok),
             "embedding_dim": dim, **extra_stats, "train": a.train, "validation": a.validation, "test": a.test, "fasttext": ft}
    (out / "vocab_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
