#!/usr/bin/env bash
# Ask running SMC jobs (run_from_config.jl with smc_checkpoint, the default) for something, without a signal:
#   smc_request.sh save|stop|finish [root] [wait seconds]
# save: write the checkpoint now; stop: write it and exit (code 75, smc_resume = true continues); finish: end the recorded phase now and
# write the normal outputs (needs 4 recorded states). Every job with an smc_running.txt below root (default .) is asked; a job answers
# between two draws (SEOBNRv5PHM: under a minute) and removes the request. With a wait, returns 0 once all requests are answered (stop
# and finish: the processes have ended), 1 at the timeout. Jobs still loading or compiling have no smc_running.txt and are not asked.
set -u
case "${1:-}" in save) F=REQUEST_SAVE;; stop) F=REQUEST_STOP;; finish) F=REQUEST_FINISH;; *) sed -n '2,8p' "$0"; exit 2;; esac
ROOT=${2:-.}; WAIT=${3:-0}; pids=(); dirs=()
while IFS= read -r r; do
    p=$(tr -dc 0-9 < "$r"); d=$(dirname "$r")
    kill -0 "$p" 2>/dev/null || { echo "dead job (pid $p): $d"; continue; }
    : > "$d/$F"; pids+=("$p"); dirs+=("$d"); echo "asked $1: pid $p, $d"
done < <(find -L "$ROOT" -name smc_running.txt 2>/dev/null)
[ ${#pids[@]} = 0 ] && { echo "no running SMC job below $ROOT"; exit 0; }
[ "$WAIT" = 0 ] && exit 0
end=$(( $(date +%s) + WAIT ))
while :; do
    n=0
    for i in "${!pids[@]}"; do
        if [ "$1" = save ]; then [ -f "${dirs[$i]}/$F" ] && kill -0 "${pids[$i]}" 2>/dev/null && n=$((n + 1))
        else kill -0 "${pids[$i]}" 2>/dev/null && n=$((n + 1)); fi
    done
    [ $n = 0 ] && { echo "answered"; exit 0; }
    [ "$(date +%s)" -ge $end ] && { echo "timeout: $n job(s) have not answered"; exit 1; }
    sleep 2
done
