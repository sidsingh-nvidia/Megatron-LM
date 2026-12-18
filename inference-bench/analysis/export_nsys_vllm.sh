#!/bin/bash
# Export vLLM nsys reports to SQLite after the job, inside the vLLM image. vLLM's PROFILE=1 run
# installs nsight-systems-cli from NVIDIA's devtools apt repo, which may be newer than the nsys of
# other images (an older nsys cannot open its reports): install the same here.
#   bash export_nsys_vllm.sh <report.nsys-rep> [...]     (each -> <report>.sqlite, in parallel)
set -euo pipefail
if ! command -v nsys > /dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    {
        apt-get update
        apt-get install -y --no-install-recommends gnupg
        echo "deb http://developer.download.nvidia.com/devtools/repos/ubuntu$(source /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture) /" \
            > /etc/apt/sources.list.d/nvidia-devtools.list
        apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub
        apt-get update
        apt-get install -y nsight-systems-cli
    } > /tmp/nsys_install.log 2>&1 || { tail -20 /tmp/nsys_install.log; exit 1; }
fi
nsys --version
for rep in "$@"; do
    nsys export --type sqlite --force-overwrite true -o "${rep%.1.nsys-rep}.sqlite" "$rep" > /dev/null 2>&1 &
done
wait
ls -la "${@/%.1.nsys-rep/.sqlite}"
