"""毎日の自動予想（live.yml）の見張り（.github/workflows/watch.yml から15分おきに動かす）。

2026-11-29 の昼、GitHub 側の不調で live.yml の回が2つ続けて起動しない（startup_failure）まま、
夜の予約まで約8時間止まり、127 レースの予想が抜けた（docs/起動失敗の調査_20261129.md）。
起動しなかった回はジョブが1つも作られないので、live.yml の「止まったら知らせる」も動かない。そこで外から見張る。

やること:
  1. live.yml の回が「動いている・待っている」かを見る。
  2. どれも無く、今日のレースがまだ残っていて、昼間（DISPATCH_FROM〜DISPATCH_UNTIL）なら、live.yml を呼び直す。
     呼び直しは同じ時間帯（1時間ごとの区切り）に1回まで（連打しない）。
  3. 起動しなかった回（startup_failure）を見つけたとき・呼び直したときは、Discord の「📢 お知らせ」に1回だけ知らせる。

「呼び直した」「知らせた」「呼び直しに失敗した」の印は、Actions のキャッシュの名前
（watch-redispatch-… / watch-notified-… / watch-dispatchfail-…）で残す
（中身は空。印を付けるのは watch.yml の actions/cache/save）。
予想のロジック・買い目・今までの通知の文面には触らない。

    python src/watch.py            本番（呼び直し・知らせを実際にする）
    python src/watch.py --dry-run  どうするかを表示するだけ
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request

JST = dt.timezone(dt.timedelta(hours=9))

DISPATCH_FROM = dt.time(7, 30)    # これより前（夜中・早朝）は呼ばない。朝の部の予約は 7:20
DISPATCH_UNTIL = dt.time(22, 50)  # これより後は呼ばない（いちばん遅いナイターの最終レースでも 22:45 ごろ）
FALLBACK_UNTIL = dt.time(21, 0)   # 公式サイトを読めないときは、この時刻まではレースが残っているとみなす
LOOKBACK_HOURS = 24               # 起動しなかった回を探す範囲
ALIVE = {"queued", "in_progress", "waiting", "requested", "pending"}  # 動いている・待っている回
BAD = {"startup_failure"}         # 起動しなかった回

REDISPATCH_PREFIX = "watch-redispatch-"
NOTIFIED_PREFIX = "watch-notified-"
DISPATCH_FAIL_PREFIX = "watch-dispatchfail-"
ROOM = "📢 お知らせ"                       # live.yml の「止まったら知らせる」と同じ部屋
ROOM_ID_ENV = "DISCORD_ANNOUNCE_THREAD_ID"  # その部屋のID（GitHub の Variables。秘密ではない）
INDEX_URL = "https://www.boatrace.jp/owpc/pc/race/index?hd={hd}"


def slot_key(now: dt.datetime) -> str:
    """呼び直しの印の名前（1時間ごとの区切り）。"""
    return f"{REDISPATCH_PREFIX}{now.astimezone(JST):%Y%m%d-%H}"


def notified_ids(keys) -> set:
    """もう知らせた回（run の ID）。"""
    ids = set()
    for k in keys:
        if k.startswith(NOTIFIED_PREFIX):
            ids |= {x for x in k[len(NOTIFIED_PREFIX):].split("_") if x}
    return ids


def dispatch_fail_key(now: dt.datetime) -> str:
    """呼び直しに失敗したときの印の名前（1時間ごとの区切り。「失敗しました」の知らせを1時間に1回にする）。"""
    return f"{DISPATCH_FAIL_PREFIX}{now.astimezone(JST):%Y%m%d-%H}"


DISPATCHED_LINE = "🔁 自動予想の回が動いていなかったので、見張りが呼び直しました。"
DISPATCH_FAILED_LINE = ("⚠️ 自動予想の回が動いていないので呼び直そうとしましたが、失敗しました。"
                        "15分おきに試し続けます（この知らせは1時間に1回まで）。")


def failed_dispatch_message(message: str, already_told: bool) -> str:
    """呼び直しに失敗したときの知らせ。この1時間にもう知らせていれば、その行を外す（起動しなかった回の知らせは残す）。"""
    lines = [x for x in message.split("\n") if x != DISPATCHED_LINE]
    if not already_told:
        lines.insert(0, DISPATCH_FAILED_LINE)
    return "\n".join(lines)


def use_room_id(room_id: str, room: str = ROOM) -> bool:
    """live.yml と同じ Discord の部屋（📢 お知らせ）に送るため、部屋のIDを notify.py の覚え書きに入れる。

    live.yml は記録の金庫から data/discord_threads.json（部屋のID）を戻してから送るが、見張りは金庫を開けない。
    そこで部屋のIDを GitHub の Variables（DISCORD_ANNOUNCE_THREAD_ID）から受け取る。
    無いとき（・数字でないとき）は何もしない（フォーラムなら、知らせのたびに新しい投稿ができる。今までの動き）。
    """
    room_id = (room_id or "").strip()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import notify
    if not room_id.isdigit():
        if room_id or notify._webhook():
            print(f"::warning title=見張り::{ROOM_ID_ENV} が未設定なので、Discord がフォーラムなら"
                  f"「{room}」とは別の新しい投稿に送ります", flush=True)
        return False
    threads = {}
    if notify.THREADS.exists():
        threads = json.loads(notify.THREADS.read_text(encoding="utf-8"))
    threads[room] = room_id
    notify.THREADS.parent.mkdir(parents=True, exist_ok=True)
    notify.THREADS.write_text(json.dumps(threads, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


def races_left_from_index(html: str):
    """公式サイトの「本日のレース」から、まだ最終レースまで終わっていない場があるか。読めなければ None。

    場ごとの <tbody> に「最終Ｒ発売終了」とあれば、その場は終わり。「中止」も終わりとみなす。
    """
    venues = [b for b in re.findall(r"<tbody>(.*?)</tbody>", html, re.S) if re.search(r"jcd=\d\d", b)]
    if not venues:
        return None
    done = re.compile(r"最終\s*[RＲ]?\s*発売終了|中止")
    return any(not done.search(b) for b in venues)


def _parse_time(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def decide(now: dt.datetime, runs, cache_keys, races_left):
    """どうするかを決める（ネットにはつながない。tests/test_watch.py で確かめる）。

    runs: live.yml の回の一覧（GitHub API の workflow_runs の形: id, status, conclusion, created_at, html_url）
    cache_keys: 今ある印（キャッシュの名前）
    races_left: 今日のレースが残っているか（True / False / None = 公式サイトを読めなかった）
    戻り値: {"dispatch": 呼び直すか, "new_failures": 知らせていない起動しなかった回, "message": Discord に送る文（無ければ ""）,
             "redispatch_key": 呼び直したときに付ける印, "notified_key": 知らせたときに付ける印, "reason": 判断の理由}
    """
    now = now.astimezone(JST)
    keys = set(cache_keys)
    since = now - dt.timedelta(hours=LOOKBACK_HOURS)
    alive = [r for r in runs if r.get("status") in ALIVE]
    done_ids = notified_ids(keys)
    new_failures = sorted(
        (r for r in runs
         if r.get("status") == "completed" and r.get("conclusion") in BAD
         and _parse_time(r["created_at"]) >= since and str(r["id"]) not in done_ids),
        key=lambda r: r["created_at"])

    if races_left is None:
        left = now.time() < FALLBACK_UNTIL
        left_note = "公式サイトを読めないので時刻で判断"
    else:
        left = races_left
        left_note = "公式サイトで確認"

    key = slot_key(now)
    if alive:
        dispatch, reason = False, f"live.yml の回が動いている・待っている（{len(alive)}件）"
    elif not (DISPATCH_FROM <= now.time() <= DISPATCH_UNTIL):
        dispatch, reason = False, "夜中・早朝なので呼ばない"
    elif not left:
        dispatch, reason = False, f"今日のレースは残っていない（{left_note}）"
    elif key in keys:
        dispatch, reason = False, "この時間帯はもう呼び直した（連打しない）"
    else:
        dispatch, reason = True, f"live.yml の回が無く、今日のレースが残っている（{left_note}）"

    lines = []
    if dispatch:
        lines.append(DISPATCHED_LINE)
    if new_failures:
        lines.append("⚠️ 自動予想の回が起動しませんでした（GitHub 側の不調のことが多いです）。")
        lines += [f"・{_parse_time(r['created_at']).astimezone(JST):%m/%d %H:%M} {r.get('html_url', '')}"
                  for r in new_failures]
        if not dispatch:
            if alive:
                lines.append("いまは別の回が動いているので、呼び直しはしません。")
            elif not left:
                lines.append("今日のレースは残っていないので、呼び直しはしません。")
            elif key in keys:
                lines.append("この1時間のうちに呼び直したばかりなので、次の時間帯にもう一度見ます。")
            else:
                lines.append("夜中・早朝なので、呼び直しはしません。")
    return {
        "dispatch": dispatch,
        "new_failures": [r["id"] for r in new_failures],
        "message": "\n".join(lines),
        "redispatch_key": key if dispatch else "",
        "notified_key": NOTIFIED_PREFIX + "_".join(str(r["id"]) for r in new_failures) if new_failures else "",
        "reason": reason,
    }


# ---- ここから下は GitHub と公式サイトにつなぐ部分 ----

def _api(path, method="GET", data=None):
    url = "https://api.github.com" + path
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method, headers={
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "yoso-ai-watch",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def fetch_races_left(now):
    try:
        req = urllib.request.Request(INDEX_URL.format(hd=f"{now.astimezone(JST):%Y%m%d}"),
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return races_left_from_index(r.read().decode("utf-8", "replace"))
    except Exception as e:  # 読めなくても見張りは続ける（時刻で判断）
        print(f"公式サイトを読めませんでした: {e}", flush=True)
        return None


def _output(**kw):
    out = os.environ.get("GITHUB_OUTPUT")
    for k, v in kw.items():
        print(f"{k}={v}", flush=True)
        if out:
            with open(out, "a", encoding="utf-8") as f:
                f.write(f"{k}={v}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="どうするかを表示するだけ（呼び直し・知らせをしない）")
    a = ap.parse_args()

    repo = os.environ["GITHUB_REPOSITORY"]
    now = dt.datetime.now(JST)
    since = (now - dt.timedelta(hours=LOOKBACK_HOURS)).astimezone(dt.timezone.utc)
    runs = _api(f"/repos/{repo}/actions/workflows/live.yml/runs?per_page=100"
                f"&created=%3E%3D{since:%Y-%m-%dT%H:%M:%SZ}")["workflow_runs"]
    caches = _api(f"/repos/{repo}/actions/caches?key=watch-&per_page=100")["actions_caches"]
    races_left = fetch_races_left(now)
    d = decide(now, runs, [c["key"] for c in caches], races_left)
    print(f"{now:%m/%d %H:%M} 判断: {'呼び直す' if d['dispatch'] else '呼び直さない'}（{d['reason']}）"
          f" / 起動しなかった回（未通知）: {d['new_failures'] or 'なし'}", flush=True)
    if a.dry_run:
        print("（--dry-run なので、呼び直し・知らせはしません）\n" + d["message"], flush=True)
        return 0

    ok = True
    message = d["message"]
    cache_keys = {c["key"] for c in caches}
    redispatch_key = fail_key = ""
    if d["dispatch"]:
        try:
            _api(f"/repos/{repo}/actions/workflows/live.yml/dispatches", "POST",
                 {"ref": "main", "inputs": {"mode": "live"}})
            redispatch_key = d["redispatch_key"]
            print("live.yml を呼び直しました", flush=True)
        except Exception as e:  # 401/403/5xx・時間切れなど
            ok = False
            told = dispatch_fail_key(now) in cache_keys
            fail_key = "" if told else dispatch_fail_key(now)   # もう付いていれば付け直さない
            print(f"::warning title=見張り::live.yml を呼び直せませんでした（次の見張りでもう一度試します）: {e}", flush=True)
            message = failed_dispatch_message(message, already_told=told)

    notified_key = ""
    if message:
        use_room_id(os.environ.get(ROOM_ID_ENV, ""))
        from notify import send
        if send(message):
            notified_key = d["notified_key"]
        else:
            print("::warning title=見張り::Discord に送れませんでした（次の見張りでもう一度送ります）", flush=True)
    # 呼び直せなかったときの印（fail_key）は、送れたかどうかに関係なく付ける
    # （呼び直しは15分おきに試し続けるが、「失敗しました」の知らせは同じ1時間に1回まで）
    _output(redispatch_key=redispatch_key, notified_key=notified_key, fail_key=fail_key)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
