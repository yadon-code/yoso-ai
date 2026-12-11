"""締切前のオッズ（3連単と、単勝・複勝・2連単・2連複・拡連複・3連複）を、締切の 15・10・5・2・1 分前に記録する
（回収率AI の「確定オッズの予想」を学ぶため）。
本番（live.py）とは別に、Mac で1日動かす。本番の通知・記録には触らない。

    python src/v3/snap_odds.py              # 今日（最終レースの締切まで動く）
    python src/v3/snap_odds.py 2026-11-27

- 出走表（番組表 B）から締切時刻を読む（無ければ公式からその日の B を取る）。
- 1回 = 公式サイトのオッズのページ5枚（3連単・単勝複勝・2連単2連複・拡連複・3連複）を同時に取る。
  1レース 5回×5枚 = 25枚。1日約150〜190レースで 約3,600〜4,800枚。全体で1秒2枚まで。
  公式ページは1枚 7〜10秒かかるので、順番に取ると1回40秒かかり、予定が重なると取りこぼす（11/30 に 720回中 202回を取りこぼした）。
  そのため1回の5枚を同時に取り、回どうしも同時に6つまで進める。
- 保存: data_full/odds_snap/snap_YYYYMMDD.jsonl（1行=1回。odds は backtest.COMBOS の順、発売なしは null。
  ほかの券種は others に、odds_pages.py の列名・並び（組み合わせの辞書順）で入れる。others_fetched_at はほかの券種を取り終えた時刻）
  2026-11-28 までの行は 3連単だけ（others が無い）。
- 途中で止めてもう一度動かすと、残りの時刻から続ける（取った分は残る）。
"""
import datetime as dt
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import paths  # noqa: F401
import download_odds as dod
import odds_pages
import parse
from collect_raw import fetch as fetch_raw
from fetchutil import ERR, RateLimiter, get_text
from paths import DATA, RAW

JST = dt.timezone(dt.timedelta(hours=9))
OFFSETS_MIN = [15, 10, 5, 2, 1]
RATE_PER_SEC = 2.0   # 公式サイトへの取得は全体で1秒2枚まで
JOB_WORKERS = 6      # 同時に進める「回」の数（1回=ページ5枚を同時に取る。公式ページは1枚7〜10秒かかるため）
LATE_RATIO = 0.2     # 予定の時刻から、締切までの時間の2割まで遅れても取る
OUT = DATA / "odds_snap"


def schedule(day, tries=12, wait_sec=300):
    """番組表から締切時刻を読む。朝はネットにつながるのが遅れることがあるので、取れなければ5分ごとに12回（約1時間）やり直す。
    （2026-11-29 は 7:00 にネットにつながっておらず、1日分まるごと記録できなかった）"""
    p = RAW / "B" / f"B{day:%y%m%d}.TXT"
    for i in range(tries):
        if p.exists():
            break
        r = fetch_raw("B", day)
        print("番組表を取ります:", r, flush=True)
        if p.exists() or r == "none":
            break
        time.sleep(wait_sec)
    rows = parse.parse_programs(p) if p.exists() else []
    races = {}
    for r in rows:
        if r.get("deadline"):
            h, m = map(int, r["deadline"].split(":"))
            races[(r["venue_code"], int(r["race_no"]))] = dt.datetime(day.year, day.month, day.day, h, m, tzinfo=JST)
    return races


def main():
    day = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(JST).date()
    races = schedule(day)
    if not races:
        print("この日のレースが見つかりません（番組表が取れない）", day, flush=True)
        sys.exit(2)  # v3_snap.sh が少し待ってやり直す
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"snap_{day:%Y%m%d}.jsonl"
    done = set()
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(l)
            except ValueError:  # 書いている途中で止まった行は読み飛ばす（その回はもう取り直せない）
                continue
            done.add((r["venue_code"], r["race_no"], r["target_min"]))
    jobs = sorted((dl - dt.timedelta(minutes=m), jo, rno, m, dl) for (jo, rno), dl in races.items() for m in OFFSETS_MIN
                  if (jo, rno, m) not in done)
    lim = RateLimiter(RATE_PER_SEC)
    lock = threading.Lock()
    print(f"{day}: {len(races)} レース、記録の予定 {len(jobs)} 回", flush=True)
    pool = ThreadPoolExecutor(max_workers=JOB_WORKERS)
    for when, jo, rno, m, dl in jobs:
        now = dt.datetime.now(JST)
        if when < now - dt.timedelta(seconds=late_limit_sec(m)):
            continue  # 遅れすぎた時刻は取らない（あとからでは同じものは取れない）
        if when > now:
            time.sleep((when - now).total_seconds())
        pool.submit(take, day, jo, rno, m, dl, lim, path, lock)
    pool.shutdown(wait=True)


def late_limit_sec(m):
    """予定の時刻からどれだけ遅れても取るか（秒）。締切までの時間の2割まで（15分前→180秒、1分前→12秒）。"""
    return 60 * m * LATE_RATIO


def fetch_page(url, lim):
    h = get_text(url, lim, tries=2, timeout=20)
    return h if h and h != ERR else ""


def take(day, jo, rno, m, dl, lim, path, lock):
    """1回分（ページ5枚）を同時に取って1行書く。"""
    hd = f"{day:%Y%m%d}"
    try:
        with ThreadPoolExecutor(max_workers=1 + len(odds_pages.PAGES)) as ex:
            f3t = ex.submit(fetch_page, dod.URL.format(rno=rno, jcd=jo, hd=hd), lim)
            fo = {p: ex.submit(fetch_page, odds_pages.URL.format(page=p, rno=rno, jcd=jo, hd=hd), lim) for p in odds_pages.PAGES}
            html = f3t.result()
            t = dt.datetime.now(JST)
            got = {p: f.result() for p, f in fo.items()}
        t2 = dt.datetime.now(JST)
        odds = None
        vals = dod.RE_ODDS.findall(html)
        if len(vals) == 120:
            d = {}
            for c, v in zip(dod.ORDER, vals):
                try:
                    d[c] = float(v.replace(",", ""))
                except ValueError:
                    d[c] = None
            odds = [d[c] for c in sorted(d, key=_order)]  # backtest.COMBOS の順
        others, n_ok = {}, 0
        for p, h in got.items():
            g = odds_pages.parse(p, h)
            n_ok += bool(g)
            others.update(g)
        rec = {"date": day.isoformat(), "venue_code": jo, "race_no": rno, "target_min": m,
               "fetched_at": t.strftime("%Y-%m-%d %H:%M:%S"), "seconds_before": int((dl - t).total_seconds()),
               "ok": odds is not None, "odds": odds,
               "others_ok": n_ok, "others_fetched_at": t2.strftime("%Y-%m-%d %H:%M:%S"),
               "others_seconds_before": int((dl - t2).total_seconds()), "others": others}
        with lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:  # 1回の失敗で1日全体を止めない
        print("記録に失敗:", jo, rno, m, e, flush=True)

_COMBOS = None


def _order(c):
    global _COMBOS
    if _COMBOS is None:
        from itertools import permutations
        _COMBOS = {f"{a}-{b}-{c}": i for i, (a, b, c) in enumerate(permutations(range(1, 7), 3))}
    return _COMBOS[c]


if __name__ == "__main__":
    main()
