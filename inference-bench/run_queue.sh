#!/bin/bash
# Submit run.sh runs from a queue file as the per-user job limits allow.
#
# run.sh submits a server job (short QoS) and then its client job (the clients' QoS caps
# submitted jobs per user, 8 at the time of writing). Submitting past that cap leaves the server
# queued without a client. This script submits the next queued run only while fewer than
# MAX_CLIENTS client jobs are queued or running, then waits and checks again.
#
# Queue file: one run per line, the arguments of run.sh (config first, then KEY=VALUE); blank
# lines and lines starting with # are skipped. Values with spaces in double quotes, as on a shell
# command line.
#
# Run from the Megatron-LM repo root, in the background:
#   nohup inference-bench/run_queue.sh inference-bench/queues/swe_reps.txt > run_queue.log 2>&1 &
set -uo pipefail
QUEUE=${1:?usage: inference-bench/run_queue.sh <queue file>}
MAX_CLIENTS=${MAX_CLIENTS:-8}
INTERVAL=${INTERVAL:-300}

clients() { squeue --me -h -n client.sh | wc -l; }

while IFS= read -r line || [ -n "${line}" ]; do
    [[ -z "${line// }" || "${line}" == \#* ]] && continue
    until [ "$(clients)" -lt "${MAX_CLIENTS}" ]; do sleep "${INTERVAL}"; done
    echo "$(date '+%F %T') submit: ${line}"
    if ! eval "inference-bench/run.sh ${line}"; then
        echo "$(date '+%F %T') FAILED: ${line}"
    fi
done < "${QUEUE}"
echo "$(date '+%F %T') queue done"
