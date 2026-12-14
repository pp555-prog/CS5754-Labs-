# Lab 5 build. "make" builds the baseline exactly as the handout specifies (gcc gpt2.c, no -O)
# and the optimized version, plus the instrumented builds used for profiling.
CC      = gcc
OPT     = -O3 -march=native -fopenmp -ffp-contract=off

all: gpt2 gpt2_opt gpt2_phases gpt2_pg gpt2_opt_pg

# Baseline: the handout's "gcc gpt2.c" (no optimization flags)
gpt2: gpt2.c
	$(CC) gpt2.c -o $@ -lm

# Baseline + phase timers (init vs forward); identical code otherwise
gpt2_phases: gpt2.c
	$(CC) -DPHASE_TIMING gpt2.c -o $@ -lm

gpt2_opt: gpt2_opt.c
	$(CC) $(OPT) gpt2_opt.c -o $@ -lm

# gprof builds (-fno-inline on the optimized one so its functions stay visible)
gpt2_pg: gpt2.c
	$(CC) -pg gpt2.c -o $@ -lm
gpt2_opt_pg: gpt2_opt.c
	$(CC) $(OPT) -fno-inline -pg gpt2_opt.c -o $@ -lm

clean:
	rm -f gpt2 gpt2_opt gpt2_phases gpt2_pg gpt2_opt_pg gmon.out perf.data*

.PHONY: all clean
