#!/usr/bin/env bash
# P2 timed with one search at a time (--method mse, --method kl), so MSE calibration and KL
# calibration each get their own scaling results. Same method as run_experiments.sh:
# median of 20 runs per launch, 3 launches per point. Logs go to results/raw.
set -euo pipefail
cd "$(dirname "$0")/.."
B=cmake-build-release
OUT=results/raw
unset DISPLAY
LAUNCHES=3
launches() { for _ in $(seq $LAUNCHES); do "$@"; done; }
mpi() {
    local p=$1
    shift
    if [ "$p" -le 22 ]; then
        mpirun -np "$p" --bind-to core --map-by core "$B/calib_mpi" "$@"
    else
        mpirun -np "$p" --use-hwthread-cpus --bind-to hwthread "$B/calib_mpi" "$@"
    fi
}
for M in mse kl; do
    echo "P2 strong scaling, $M"
    for L in 01 08 14 19; do
        for P in 1 2 4 8 16 22 32 44; do
            echo "== layer $L images 512 p $P"
            launches mpi "$P" "data/layer${L}_act.bin" --images 512 --method $M
        done
    done > "$OUT/p2_strong_$M.txt" 2>/dev/null
    echo "P2 weak scaling, $M"
    for P in 1 2 4 8 16 22 32 44; do
        echo "== p $P images $((64 * P))"
        launches mpi "$P" data/layer01_act.bin --images $((64 * P)) --method $M
    done > "$OUT/p2_weak_$M.txt" 2>/dev/null
done
