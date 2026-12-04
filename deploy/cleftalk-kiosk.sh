#!/bin/bash
# ClefTalk kiosk watcher - runs inside the labwc desktop session.
#
# The GPIO 17 switch (/opt/switch_controller.py) starts/stops cleftalk.service.
# This script follows the server: when http://127.0.0.1:8000 answers it opens
# the UI full screen in Chromium; when the server goes away it closes it.

URL="http://127.0.0.1:8000/"
KIOSK_URL="${URL}?kiosk"       # ?kiosk hides the mouse cursor in the page
PROFILE="$HOME/.cache/cleftalk-kiosk"   # separate profile = only this window is ever closed
LOG="$HOME/.cache/cleftalk-kiosk.log"

exec >>"$LOG" 2>&1
# Only one watcher at a time.
exec 9>"$XDG_RUNTIME_DIR/cleftalk-kiosk.lock"
flock -n 9 || { echo "$(date '+%F %T') already running"; exit 0; }

server_up() { curl -fs -o /dev/null --max-time 2 "$URL"; }
kiosk_pid() { pgrep -f -o -- "--user-data-dir=$PROFILE"; }

open_kiosk() {
    echo "$(date '+%F %T') server up -> opening kiosk"
    # Clear the "Chromium didn't shut down correctly" bubble after a hard close.
    sed -i 's/"exited_cleanly":false/"exited_cleanly":true/; s/"exit_type":"[^"]*"/"exit_type":"Normal"/' \
        "$PROFILE/Default/Preferences" 2>/dev/null
    chromium --kiosk --app="$KIOSK_URL" \
        --user-data-dir="$PROFILE" \
        --noerrdialogs --disable-infobars --no-first-run \
        --disable-session-crashed-bubble --disable-features=Translate \
        --password-store=basic --autoplay-policy=no-user-gesture-required \
        --check-for-update-interval=31536000 \
        >/dev/null 2>&1 9>&- &   # 9>&-: browser must not hold the watcher lock
}

close_kiosk() {
    echo "$(date '+%F %T') server down -> closing kiosk"
    pkill -f -- "--user-data-dir=$PROFILE"
}

fails=0
while true; do
    if server_up; then
        fails=0
        # Open on switch-on, and reopen if the window gets closed/crashes.
        [ -z "$(kiosk_pid)" ] && open_kiosk
    else
        fails=$((fails + 1))
        # ~6 s of no answer = switched off (ignores one slow response).
        [ $fails -ge 3 ] && [ -n "$(kiosk_pid)" ] && close_kiosk
    fi
    sleep 2
done
