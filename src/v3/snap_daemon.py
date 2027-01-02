"""締切前オッズの記録（snap_odds.py）を毎日動かす常駐。LaunchAgent（scripts/launchd/com.yadon.yoso-snap.plist）から起動する。

scripts/v3_snap.sh と同じ動き（毎朝 7:00 に snap_odds.py を起動 → 外付けへ写す → 次の 7:00 まで待つ。
番組表が取れない日は23時まで10分ごとにやり直す）を Python で書いたもの。
Python にした理由: launchd から起動した zsh・ls・rsync は、macOS の決まりでデスクトップのフォルダを読めない
（2026-11-30 に試して Operation not permitted）。anaconda の python は読めるので、デスクトップに触る処理は全部 python で行う。

- 二重に動かない: data_full/logs/snap.lock に鍵（v3_snap.sh の lockf と同じ鍵）。取れなければすぐ正常終了。
- Mac が勝手に眠らないよう、動いている間は caffeinate -i -w <自分の番号> を付ける。
- ログ: data_full/logs/snap.log に追記（v3_snap.sh と同じ場所）。
"""
import datetime as dt
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/v3
REPO = HERE.parent.parent
DATA = Path(os.environ.get("YOSO_DATA", Path.home() / "Desktop" / "競艇AI" / "data_full"))
LOG = DATA / "logs" / "snap.log"
LOCK = DATA / "logs" / "snap.lock"
PY = Path.home() / "Desktop" / "競艇AI" / "venv" / "bin" / "python"
EXT = Path("/Volumes/WD Blue 2TB/AI退避/競艇AI/data_full")
START_HOUR = 7
RETRY_UNTIL_HOUR = 23
RETRY_WAIT_SEC = 600


def log(msg, f):
    f.write(msg + "\n")
    f.flush()


def sync(f):
    """外付けへ足していく写し（消さない）。サイズか更新時刻が違うファイルだけ写す。"""
    n = 0
    try:  # 外付けに関わる失敗（つながっていない・権限が無い）は、全部ここで受けて記録は止めない
        if not EXT.parent.parent.exists():
            log("外付けがつながっていないので写しませんでした", f)
            return
        for src in DATA.rglob("*"):
            if not src.is_file() or src.suffix == ".tmp" or src.name == "snap.lock":
                continue
            dst = EXT / src.relative_to(DATA)
            st = src.stat()
            if dst.exists():
                d = dst.stat()
                if d.st_size == st.st_size and int(d.st_mtime) >= int(st.st_mtime):
                    continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
        log(f"外付けへ写しました: {dt.datetime.now():%F %T}（{n} ファイル）", f)
    except Exception as e:  # 写せなくても記録は止めない
        log(f"外付けへの写しに失敗: {e}", f)


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "a")
    f = open(LOG, "a", encoding="utf-8")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log(f"== {dt.datetime.now():%F %T} もう動いているので終わります（常駐）", f)
        return 0
    caf = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    os.chdir(REPO)
    log(f"== {dt.datetime.now():%F %T} 常駐を始めました（LaunchAgent・pid {os.getpid()}）", f)
    try:
        while True:
            log(f"== {dt.datetime.now():%F %T} 開始", f)
            code = subprocess.call([str(PY), str(HERE / "snap_odds.py")], stdout=f, stderr=subprocess.STDOUT)
            sync(f)
            now = dt.datetime.now()
            if code == 2 and now.hour < RETRY_UNTIL_HOUR:  # 番組表が取れない（ネット不通など）
                time.sleep(RETRY_WAIT_SEC)
                continue
            nxt = (now + dt.timedelta(days=1)).replace(hour=START_HOUR, minute=0, second=0, microsecond=0)
            time.sleep(max(60, (nxt - dt.datetime.now()).total_seconds()))
    finally:
        caf.terminate()


if __name__ == "__main__":
    sys.exit(main())
