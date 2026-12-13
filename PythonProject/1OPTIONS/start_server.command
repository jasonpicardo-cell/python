#!/bin/zsh
# Starts nse_chain_server.py in a Terminal window before the open, so the day's
# replay, candles, day type (opening drive, read at 10:15) and the taker-flow
# history all begin at 09:15. 14 of the 42 recorded sessions to 2026-12-11
# started after 9:20 and could not classify the day.
#
# launchd opens this at 08:50 Mon-Fri (com.1options.server.plist, installed in
# ~/Library/LaunchAgents). It runs in Terminal, not in the background, because
# the daily Kite login is interactive (browser + 2FA) and the server only runs
# it from a terminal. Skips NSE holidays (the server's built-in list) and does
# nothing if the server is already up.
#
# Remove:  launchctl bootout gui/$(id -u)/com.1options.server
#          rm ~/Library/LaunchAgents/com.1options.server.plist
cd "${0:A:h}" || exit 1
today=$(date +%F)
if ! python3 - "$today" <<'PY'
import re, sys
src = open("nse_chain_server.py", encoding="utf-8").read()
m = re.search(r"_NSE_HOLIDAYS_BUILTIN\s*=\s*\{(.*?)\}", src, re.S)
sys.exit(1 if m and f'"{sys.argv[1]}"' in m.group(1) else 0)
PY
then
  echo "NSE holiday ($today): not starting the server."
  exit 0
fi
if curl -sk -m 3 https://127.0.0.1:8765/api/health | grep -q '"ok"'; then
  echo "nse_chain_server.py is already running."
  exit 0
fi
exec python3 nse_chain_server.py
