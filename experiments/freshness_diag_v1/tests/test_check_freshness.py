"""check_freshness.py 가짜 데이터 시험. 실제 데이터는 읽지 않는다.

    python experiments/freshness_diag_v1/tests/test_check_freshness.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "check_freshness.py"
T = pd.Timestamp
fails = []


def check(name, ok):
    print(("  통과: " if ok else "  실패: ") + name)
    if not ok:
        fails.append(name)


def near(a, b):
    return abs(a - b) < 1e-9


def write_case(d: Path):
    raw = d / "raw"
    (raw / "train").mkdir(parents=True)
    (raw / "validation").mkdir(parents=True)
    pd.DataFrame({"article_id": [1, 2, 3, 4, 5, 6, 7],
                  "published_time": [T("2023-05-10 00:00"), T("2023-05-18 06:00"), T("2023-05-17 00:00"),
                                     T("2023-05-01 00:00"), None, T("2023-05-26 08:00"), T("2023-05-28 09:00")]
                  }).to_parquet(raw / "articles.parquet")
    # 공식 train 클릭: 기사 1 을 3번(05-18 08·09·11시), 기사 2 를 1번(05-18 10시)
    pd.DataFrame({"impression_time": [T("2023-05-18 08:00"), T("2023-05-18 09:00"), T("2023-05-18 10:00"),
                                      T("2023-05-18 11:00")],
                  "article_ids_clicked": [[1], [1], [2], [1]]}).to_parquet(raw / "train" / "behaviors.parquet")
    # 공식 validation 클릭: 기사 6 을 05-26 09시 · 05-26 10시(노출과 같은 시각, 안 셈), 기사 7 을 05-28 10시
    pd.DataFrame({"impression_time": [T("2023-05-26 09:00"), T("2023-05-26 10:00"), T("2023-05-28 10:00")],
                  "article_ids_clicked": [[6], [6], [7]]}).to_parquet(raw / "validation" / "behaviors.parquet")
    pd.DataFrame({"article_id": [1, 2, 3, 4, 5]}).to_parquet(d / "master.parquet")

    def seq(path, times, cands, labels):
        pd.DataFrame({"impression_time": times, "candidate_article_ids": cands,
                      "candidate_labels": labels, "history_article_ids": [[1]] * len(times)}).to_parquet(path)

    seq(d / "train.parquet", [T("2023-05-18 12:00")], [[1, 2, 3, 4, 5]], [[1, 0, 0, 0, 0]])
    seq(d / "val.parquet", [T("2023-05-26 10:00")], [[6, 1, 2, 3, 4]], [[1, 0, 0, 0, 0]])
    seq(d / "test.parquet", [T("2023-05-28 11:00"), T("2023-05-28 12:00")],
        [[7, 1, 2, 3, 4], [2, 1, 3, 4, 5]], [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]])
    return raw


def run(d: Path, raw: Path, out: Path, **over):
    args = {"--raw": raw, "--train": d / "train.parquet", "--val": d / "val.parquet",
            "--test": d / "test.parquet", "--master": d / "master.parquet", "--out": out}
    args.update(over)
    cmd = [sys.executable, str(SCRIPT)] + [str(x) for kv in args.items() for x in kv]
    return subprocess.run(cmd, capture_output=True, text=True)


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    raw = write_case(d)
    out = d / "res" / "r.json"
    p = run(d, raw, out)
    check("정상 실행", p.returncode == 0)
    if p.returncode != 0:
        print(p.stdout, p.stderr)
    r = json.loads(out.read_text())
    S = r["splits"]

    check("클릭 기록 수 7, 처음 05-18 08:00, 끝 05-28 10:00",
          r["click_record"]["count"] == 7 and r["click_record"]["first"] == "2023-05-18 08:00:00"
          and r["click_record"]["last"] == "2023-05-28 10:00:00")
    check("행 수 1/1/2, Test 노출 처음·끝",
          [S[k]["rows"] for k in ["Train", "Validation", "Test"]] == [1, 1, 2]
          and S["Test"]["impression_first"] == "2023-05-28 11:00:00"
          and S["Test"]["impression_last"] == "2023-05-28 12:00:00")

    tr, va, te = S["Train"]["positive"], S["Validation"]["positive"], S["Test"]["positive"]
    # Train 정답 1: 목록에 있음, Train 클릭 있음, 05-10 발행(Train 첫 노출 05-18 12시 이전), 경과 8.5일, 직전 12h 클릭 3
    check("Train 정답: 목록 100%, 클릭 100%, 새로 나옴 0%",
          near(tr["in_train_article_master"], 1) and near(tr["clicked_in_train_period"], 1)
          and near(tr["published_in_this_period"], 0))
    check("Train 정답: 7일 넘음, 직전 12h 클릭 3", near(tr["age_since_publish"]["7일 넘음"], 1)
          and tr["recent_clicks_median"] == 3 and near(tr["recent_clicks_zero"], 0))
    # Validation 정답 6: 목록 없음, 05-26 08시 발행 = 첫 노출(10시) 이전 → 새로 나옴 아님, 경과 2시간, 직전 12h 클릭 1 (10시 클릭은 안 셈)
    check("Val 정답: 목록 0%, 새로 나옴 0%, 12시간 안 100%",
          near(va["in_train_article_master"], 0) and near(va["published_in_this_period"], 0)
          and near(va["age_since_publish"]["12시간 안"], 1))
    check("Val 정답: 노출과 같은 시각 클릭은 안 셈 (클릭 1)", va["recent_clicks_median"] == 1)
    # Test 정답 7(새, 05-28 09시 발행 ≥ 첫 노출? 첫 노출 11시라 아님 → 0), 2(목록, 05-18 06시 발행, 10일 경과)
    check("Test 정답: 목록 50%, Train 클릭 50%", near(te["in_train_article_master"], 0.5)
          and near(te["clicked_in_train_period"], 0.5))
    check("Test 정답: 12시간 안 50%, 7일 넘음 50%", near(te["age_since_publish"]["12시간 안"], 0.5)
          and near(te["age_since_publish"]["7일 넘음"], 0.5))
    check("Test 정답: 직전 12h 클릭 0 비율 50% (기사 2 는 05-18 클릭뿐)", near(te["recent_clicks_zero"], 0.5))
    # Test 오답 8개 중 기사 5 (발행 시각 없음) 1개
    check("Test 오답: 발행 시각 없음 1/8", near(S["Test"]["negative"]["age_since_publish"]["발행 시각 없음"], 1 / 8))
    check("오답 수 4/4/8", [S[k]["negative"]["count"] for k in ["Train", "Validation", "Test"]] == [4, 4, 8])

    # 새로 나옴: Test 첫 노출을 05-28 08시로 당기면 기사 7(09시 발행)이 '새로 나옴'
    seq_t = pd.read_parquet(d / "test.parquet")
    seq_t.loc[0, "impression_time"] = T("2023-05-28 08:00")
    seq_t.to_parquet(d / "test2.parquet")
    out2 = d / "res" / "r2.json"
    p = run(d, raw, out2, **{"--test": d / "test2.parquet"})
    te2 = json.loads(out2.read_text())["splits"]["Test"]["positive"]
    check("기간 안 발행 = 첫 노출 이후 발행 (50%), 노출 뒤 발행 50%",
          near(te2["published_in_this_period"], 0.5) and near(te2["age_since_publish"]["노출 뒤 발행"], 0.5))

    p = run(d, raw, out)
    check("결과 파일이 있으면 멈춤 (덮어쓰지 않음)", p.returncode != 0 and "이미 있습니다" in p.stderr)

    p = run(d, raw, d / "res" / "r3.json", **{"--master": d / "none.parquet"})
    check("입력 파일이 없으면 멈춤", p.returncode != 0 and "파일이 없습니다" in p.stderr)

    bad = pd.read_parquet(d / "val.parquet")
    bad.at[0, "candidate_labels"] = [1, 1, 0, 0, 0]
    bad.to_parquet(d / "bad.parquet")
    p = run(d, raw, d / "res" / "r4.json", **{"--val": d / "bad.parquet"})
    check("정답이 2개인 행이 있으면 멈춤", p.returncode != 0 and "정확히 1개" in p.stderr)
    check("멈춘 경우 결과 파일 없음", not (d / "res" / "r4.json").exists() and not (d / "res" / "r3.json").exists())

print("모두 통과" if not fails else f"실패 {len(fails)}개: {fails}")
sys.exit(1 if fails else 0)
