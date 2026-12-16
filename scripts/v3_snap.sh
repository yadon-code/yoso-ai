#!/bin/zsh
# 締切前のオッズの記録（src/v3/snap_odds.py）を毎日動かす。Mac で動かしっぱなし用。
# 2026-12 から LaunchAgent（scripts/launchd/com.yadon.yoso-snap.plist）で自動で動く。再起動しても動き出す。
# 手で動かすなら: nohup caffeinate -i zsh scripts/v3_snap.sh >> ~/Desktop/競艇AI/data_full/logs/snap.log 2>&1 &
# （鍵があるので、自動のものが動いていれば手で動かしたほうはすぐ終わる）
# 全体を { } でくくって最初に全部読ませる（動いている最中にこのファイルを書き換えても壊れないように）
{
# 二重に動かないよう鍵を取る（自動起動 LaunchAgent と手で動かしたものが重ならないように）。取れなければ正常終了
LOCK="$HOME/Desktop/競艇AI/data_full/logs/snap.lock"
if [ -z "${SNAP_LOCKED:-}" ]; then
  SNAP_LOCKED=1 /usr/bin/lockf -k -s -t 0 "$LOCK" /bin/zsh "$0" "$@"
  rc=$?
  if [ $rc -eq 75 ]; then echo "== $(date '+%F %T') もう動いているので終わります"; exit 0; fi
  exit $rc
fi
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/Desktop/競艇AI/venv/bin/python}"
while true; do
  echo "== $(date '+%F %T') 開始"
  "$PY" src/v3/snap_odds.py
  code=$?
  zsh scripts/v3_sync.sh
  # 番組表が取れなかった（ネットにつながっていない等）ときは、23時までは10分後にやり直す（ミッドナイトの最終締切は 22:45 ごろ）。それ以外は次の日の 7:00 まで待つ
  if [ $code -eq 2 ] && [ $(date +%H) -lt 23 ]; then
    sleep 600
    continue
  fi
  now=$(date +%s); next=$(date -v+1d -v7H -v0M -v0S +%s)
  sleep $(( next - now ))
done
exit
}
