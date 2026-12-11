#!/usr/bin/env bash
# usage: watchdog.sh <status file> <tmux session>   Returns when the status file ends in DONE/FAILED or the session is gone.
while ! tail -1 "$1" 2>/dev/null | grep -qE '^(DONE|FAILED)'; do tmux has-session -t "=$2" 2>/dev/null || { echo "session $2 ended early"; break; }; sleep 30; done; cat "$1"
