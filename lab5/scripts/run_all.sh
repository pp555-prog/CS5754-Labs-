#!/usr/bin/env bash
# Build, check correctness, time baseline vs. optimized, and profile both.
# Usage (from the lab5 directory):  bash scripts/run_all.sh [trials]
# Everything is written to results/.
set -u
TRIALS=${1:-5}
cd "$(dirname "$0")/.."
mkdir -p results
make -s all || { echo "BUILD FAILED"; exit 1; }
NP=$(nproc)

{
  echo "host:  $(hostname)"
  echo "date:  $(date)"
  echo "cpu:  $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  echo "nproc: $NP"
  gcc --version | head -1
} | tee results/system.txt

echo; echo "== correctness (expected token 25135) =="
./gpt2 | tee results/out_baseline.txt
OMP_NUM_THREADS=1 ./gpt2_opt | tee results/out_opt.txt

# time_it LABEL CMD...: TRIALS runs, one line per run: "<wall seconds> <PHASE line if printed>"
time_it() {
  local label=$1; shift
  : > "results/time_$label.txt"
  for i in $(seq "$TRIALS"); do
    local s e
    s=$(date +%s.%N)
    "$@" > "results/last_$label.txt"
    e=$(date +%s.%N)
    echo "$(awk -v s="$s" -v e="$e" 'BEGIN{printf "%.4f", e-s}') $(grep PHASE "results/last_$label.txt")" \
      >> "results/time_$label.txt"
  done
  rm -f "results/last_$label.txt"
}

echo; echo "== timing ($TRIALS trials each) =="
time_it baseline        ./gpt2
time_it baseline_phases ./gpt2_phases
time_it opt_1thread     env OMP_NUM_THREADS=1 ./gpt2_opt
time_it opt_${NP}thread env OMP_NUM_THREADS="$NP" ./gpt2_opt

median() { awk '{print $1}' "$1" | sort -n | awk '{a[NR]=$1} END{print (NR%2)? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }
B=$(median results/time_baseline.txt)
{
  printf "%-18s %10s %8s\n" version median_s speedup
  for l in baseline baseline_phases opt_1thread opt_${NP}thread; do
    m=$(median "results/time_$l.txt")
    printf "%-18s %10s %7.2fx\n" "$l" "$m" "$(awk -v b="$B" -v m="$m" 'BEGIN{print b/m}')"
  done
  echo; echo "per-run phase timers:"
  for l in baseline_phases opt_1thread opt_${NP}thread; do echo "-- $l"; cat "results/time_$l.txt"; done
} | tee results/summary.txt

echo; echo "== gprof =="
rm -f gmon.out
./gpt2_pg > /dev/null && gprof -b ./gpt2_pg gmon.out > results/gprof_baseline.txt
rm -f gmon.out
OMP_NUM_THREADS=1 ./gpt2_opt_pg > /dev/null && gprof -b ./gpt2_opt_pg gmon.out > results/gprof_opt.txt
rm -f gmon.out
head -15 results/gprof_baseline.txt; echo ...; head -15 results/gprof_opt.txt

# perf sees time inside libc (rand, malloc) and the kernel (page faults), which gprof cannot.
if command -v perf > /dev/null 2>&1; then
  echo; echo "== perf =="
  EV=task-clock,cycles,instructions,cache-references,cache-misses,page-faults
  perf stat -e $EV -o results/perfstat_baseline.txt ./gpt2 > /dev/null
  OMP_NUM_THREADS=1 perf stat -e $EV -o results/perfstat_opt.txt ./gpt2_opt > /dev/null
  perf record -q -o perf.base.data ./gpt2 > /dev/null 2>&1 &&
    perf report -i perf.base.data --stdio --no-children --sort symbol 2>/dev/null | grep -v '^#' | grep -v '^$' | head -25 > results/perf_baseline.txt
  OMP_NUM_THREADS=1 perf record -q -o perf.opt.data ./gpt2_opt > /dev/null 2>&1 &&
    perf report -i perf.opt.data --stdio --no-children --sort symbol 2>/dev/null | grep -v '^#' | grep -v '^$' | head -25 > results/perf_opt.txt
  rm -f perf.base.data* perf.opt.data*
  cat results/perfstat_baseline.txt results/perfstat_opt.txt
  echo "-- baseline hot symbols";  cat results/perf_baseline.txt
  echo "-- optimized hot symbols"; cat results/perf_opt.txt
else
  echo; echo "(perf not available: skipping perf stat / perf record)"
fi

echo; echo "Done. All results are in results/."
