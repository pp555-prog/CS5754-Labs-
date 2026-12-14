/*
 * gpt2_opt.c: optimized version of gpt2.c (same model, same weights, same prediction).
 *
 * What changed, and why (see lab5_report.pdf for the profiling data behind each step):
 *
 *  1. Weight initialization (the dominant cost of the baseline):
 *     - rand() is replaced by an inlined, lock-free reimplementation of glibc's rand() (the
 *       TYPE_3 additive-feedback generator).  It produces the bit-identical sequence for
 *       srand(42), so every weight is bit-identical to the baseline.  This is checked at run
 *       time against the real rand() (verify_rng / verify_weights).
 *     - All weights live in one contiguous, 2 MB-aligned arena (laid out in the exact order the
 *       baseline draws random numbers) instead of ~260,000 separate row mallocs, with
 *       transparent huge pages requested to cut page faults ~500x.
 *     - Random integers are generated in chunks and converted to floats in a separate,
 *       SIMD-vectorizable loop.
 *  2. Forward pass:
 *     - Linear layers process all tokens of the sequence at once ("batched GEMV"): each weight
 *       row is loaded from memory once and reused for every token while it sits in L1,
 *       instead of streaming the whole weight matrix once per token.
 *     - Dot products are vectorized (OpenMP SIMD reductions -> AVX/AVX2/AVX-512) with four
 *       independent accumulator chains to hide FP-add latency.
 *     - Output rows of every linear layer, and attention heads, are split across threads with
 *       OpenMP (optional: OMP_NUM_THREADS=1 gives the single-core result).
 *     - Activations are contiguous [seq][features] arrays allocated once, with no per-row
 *       malloc/free or Q/K/V head copies.
 *  3. Build: -O3 -march=native -fopenmp -ffp-contract=off (no FMA contraction, so the weight
 *     formula rounds exactly like the baseline).
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define EPSILON 1e-5
#define EMBEDDING_SIZE 768
#define NUM_BLOCKS 12
#define NUM_HEADS 12
#define HEAD_DIM (EMBEDDING_SIZE / NUM_HEADS)
#define VOCAB_SIZE 50257
#define MAX_POSITION_EMBEDDINGS 1024
#define MLP_HIDDEN (4 * EMBEDDING_SIZE)

typedef struct {
    const float *w;  // weights, row-major [out][in], contiguous
    float *b;        // biases [out]
    int in, out;
} Linear;

typedef struct {
    Linear q, k, v, fc1, fc2;
} Block;

typedef struct {
    float *wte;  // [VOCAB_SIZE][EMBEDDING_SIZE]
    float *wpe;  // [MAX_POSITION_EMBEDDINGS][EMBEDDING_SIZE]
    Block blocks[NUM_BLOCKS];
    Linear logits;
    float *arena;
    size_t arena_n;
} Model;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------------------------------
 * glibc-compatible rand()
 *
 * glibc's rand() is random_r() with the TYPE_3 state: r[n] = r[n-31] + r[n-3] (mod 2^32),
 * output r[n] >> 1.  srand(s) fills r[0..30] with a Park-Miller LCG, copies r[0..2] to
 * r[31..33] and discards the first 310 outputs.  The real rand() also takes a lock on every
 * call; this version keeps the state in a 34-entry ring and is fully inlined.
 * ---------------------------------------------------------------------------------------- */
#define RING 34
typedef struct {
    uint32_t r[RING];
    int idx;  // slot of the next value n (slot = n mod 34)
} GlibcRand;

static void grand_seed(GlibcRand *g, unsigned seed) {
    int32_t r[344];
    if (seed == 0) seed = 1;
    r[0] = (int32_t)seed;
    for (int i = 1; i < 31; i++) {
        int64_t w = (16807LL * r[i - 1]) % 2147483647LL;
        if (w < 0) w += 2147483647LL;
        r[i] = (int32_t)w;
    }
    for (int i = 31; i < 34; i++) r[i] = r[i - 31];
    for (int i = 34; i < 344; i++) r[i] = (int32_t)((uint32_t)r[i - 31] + (uint32_t)r[i - 3]);
    for (int i = 344 - RING; i < 344; i++) g->r[i % RING] = (uint32_t)r[i];
    g->idx = 344 % RING;
}

static inline int grand_next(GlibcRand *g) {
    int i = g->idx;
    int a = i + 3;  if (a >= RING) a -= RING;   // slot of n-31
    int b = i + 31; if (b >= RING) b -= RING;   // slot of n-3
    uint32_t v = g->r[a] + g->r[b];
    g->r[i] = v;
    g->idx = (i + 1 == RING) ? 0 : i + 1;
    return (int)(v >> 1);
}

/* Fill dst[0..n) with ((float)rand() / RAND_MAX) * 0.02f - 0.01f, exactly as the baseline.
 * Integers are generated in chunks (inherently serial), then converted in a separate loop
 * that the compiler vectorizes.  fp-contract=off keeps "x*0.02f - 0.01f" as two roundings
 * (no FMA), matching the baseline bit for bit. */
#define CHUNK 4096
__attribute__((optimize("fp-contract=off")))
static void fill_uniform(float *restrict dst, size_t n, GlibcRand *g) {
    int buf[CHUNK];
    GlibcRand s = *g;  // local copy keeps the ring in registers/L1
    for (size_t base = 0; base < n; base += CHUNK) {
        size_t m = (n - base < CHUNK) ? n - base : CHUNK;
        for (size_t i = 0; i < m; i++) buf[i] = grand_next(&s);
        float *restrict d = dst + base;
        for (size_t i = 0; i < m; i++) d[i] = ((float)buf[i] / RAND_MAX) * 0.02f - 0.01f;
    }
    *g = s;
}

/* Check the generator against the real glibc rand(). */
static int verify_rng(void) {
    GlibcRand g;
    grand_seed(&g, 42);
    srand(42);
    for (int i = 0; i < 200000; i++)
        if (grand_next(&g) != rand()) return 0;
    return 1;
}

/* Check the first weights bit-for-bit against the baseline formula evaluated with rand().
 * volatile forces each intermediate to be rounded to float, exactly as in the -O0 baseline. */
static int verify_weights(const float *arena, size_t n) {
    srand(42);
    for (size_t i = 0; i < n; i++) {
        volatile float a = (float)rand() / RAND_MAX;
        volatile float b = a * 0.02f;
        volatile float ref = b - 0.01f;
        float r = ref;
        if (memcmp(&r, &arena[i], sizeof(float)) != 0) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------------------------
 * Weights
 * ---------------------------------------------------------------------------------------- */
static void set_linear(Linear *L, float **cursor, int in, int out) {
    L->w = *cursor;
    *cursor += (size_t)in * out;
    L->b = (float *)calloc((size_t)out, sizeof(float));  // biases are 0, as in the baseline
    L->in = in;
    L->out = out;
}

static Model initialize_weights(void) {
    Model M;
    const size_t E = EMBEDDING_SIZE;
    const size_t per_block = 3 * E * E + E * MLP_HIDDEN + (size_t)MLP_HIDDEN * E;
    M.arena_n = (size_t)VOCAB_SIZE * E + (size_t)MAX_POSITION_EMBEDDINGS * E +
                NUM_BLOCKS * per_block + (size_t)VOCAB_SIZE * E;

    // One 2 MB-aligned allocation for all ~163M weights, with huge pages requested.
    const size_t HUGE = 2u << 20;
    size_t bytes = (M.arena_n * sizeof(float) + HUGE - 1) / HUGE * HUGE;
    M.arena = (float *)aligned_alloc(HUGE, bytes);
    if (!M.arena) { fprintf(stderr, "out of memory\n"); exit(1); }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(M.arena, bytes, MADV_HUGEPAGE);
#endif
    // Fault the pages in parallel (one touch per 4 KB page); a no-op cost with one thread.
    {
        char *p = (char *)M.arena;
        long npages = (long)(bytes / 4096);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < npages; i++) p[i * 4096] = 0;
    }

    // Lay the arena out in exactly the order the baseline draws random numbers:
    // wte, wpe, then per block q, k, v, fc1, fc2 (each row-major), then logits.
    float *cur = M.arena;
    M.wte = cur; cur += (size_t)VOCAB_SIZE * E;
    M.wpe = cur; cur += (size_t)MAX_POSITION_EMBEDDINGS * E;
    for (int b = 0; b < NUM_BLOCKS; b++) {
        set_linear(&M.blocks[b].q, &cur, E, E);
        set_linear(&M.blocks[b].k, &cur, E, E);
        set_linear(&M.blocks[b].v, &cur, E, E);
        set_linear(&M.blocks[b].fc1, &cur, E, MLP_HIDDEN);
        set_linear(&M.blocks[b].fc2, &cur, MLP_HIDDEN, E);
    }
    set_linear(&M.logits, &cur, E, VOCAB_SIZE);

    // The whole random stream is then a single sequential fill.
    GlibcRand g;
    grand_seed(&g, 42);
    fill_uniform(M.arena, M.arena_n, &g);

    printf("GPT-2 Weights initialization complete.\n");
    return M;
}

static void free_weights(Model *M) {
    for (int b = 0; b < NUM_BLOCKS; b++) {
        free(M->blocks[b].q.b);  free(M->blocks[b].k.b);  free(M->blocks[b].v.b);
        free(M->blocks[b].fc1.b); free(M->blocks[b].fc2.b);
    }
    free(M->logits.b);
    free(M->arena);
}

/* ------------------------------------------------------------------------------------------
 * Kernels
 * ---------------------------------------------------------------------------------------- */
static inline float dotf(const float *restrict a, const float *restrict b, int n) {
    float s = 0.0f;
#pragma omp simd reduction(+ : s)
    for (int j = 0; j < n; j++) s += a[j] * b[j];
    return s;
}

/* Y[t][o] = b[o] + X[t] . W[o] for t < seq.  Batched GEMV: each weight row is read from memory
 * once and reused for up to 4 tokens per pass while it sits in L1 (a row is 3 or 12 KB). */
static void linear_seq(const float *restrict X, int seq, const Linear *L, float *restrict Y) {
    const int in = L->in, out = L->out;
    const float *W = L->w;
    const float *bias = L->b;
#pragma omp parallel for schedule(static)
    for (int o = 0; o < out; o++) {
        const float *restrict w = W + (size_t)o * in;
        const float bo = bias[o];
        int t = 0;
        for (; t + 4 <= seq; t += 4) {
            const float *x0 = X + (size_t)t * in, *x1 = x0 + in, *x2 = x1 + in, *x3 = x2 + in;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
            for (int j = 0; j < in; j++) {
                const float wj = w[j];
                s0 += x0[j] * wj;
                s1 += x1[j] * wj;
                s2 += x2[j] * wj;
                s3 += x3[j] * wj;
            }
            Y[(size_t)(t + 0) * out + o] = bo + s0;
            Y[(size_t)(t + 1) * out + o] = bo + s1;
            Y[(size_t)(t + 2) * out + o] = bo + s2;
            Y[(size_t)(t + 3) * out + o] = bo + s3;
        }
        for (; t < seq; t++) Y[(size_t)t * out + o] = bo + dotf(X + (size_t)t * in, w, in);
    }
}

/* Layer normalization (no gain/bias, as in the baseline). */
static void layer_norm(const float *restrict x, float *restrict y, int seq, int n) {
    for (int i = 0; i < seq; i++) {
        const float *xi = x + (size_t)i * n;
        float *yi = y + (size_t)i * n;
        float mean = 0.0f;
#pragma omp simd reduction(+ : mean)
        for (int j = 0; j < n; j++) mean += xi[j];
        mean /= n;
        float var = 0.0f;
#pragma omp simd reduction(+ : var)
        for (int j = 0; j < n; j++) var += (xi[j] - mean) * (xi[j] - mean);
        var /= n;
        const float inv = (float)(1.0 / sqrt(var + EPSILON));
#pragma omp simd
        for (int j = 0; j < n; j++) yi[j] = (xi[j] - mean) * inv;
    }
}

/* Multi-head attention straight on the [seq][E] Q/K/V arrays (head h = columns h*64..h*64+63),
 * writing the concatenated head outputs into A[seq][E].  No mask, as in the baseline. */
static void multi_head_attention(const float *Q, const float *K, const float *V, int seq, float *A) {
    const float inv_sqrt_d = 1.0f / sqrtf((float)HEAD_DIM);  // 1/8, exact
#pragma omp parallel for schedule(static)
    for (int h = 0; h < NUM_HEADS; h++) {
        float *wts = (float *)malloc((size_t)seq * sizeof(float));
        const int off = h * HEAD_DIM;
        for (int i = 0; i < seq; i++) {
            const float *q = Q + (size_t)i * EMBEDDING_SIZE + off;
            float sum_exp = 0.0f;
            for (int j = 0; j < seq; j++) {
                const float s = dotf(q, K + (size_t)j * EMBEDDING_SIZE + off, HEAD_DIM) * inv_sqrt_d;
                wts[j] = expf(s);
                sum_exp += wts[j];
            }
            const float inv_sum = 1.0f / sum_exp;
            float *a = A + (size_t)i * EMBEDDING_SIZE + off;
            for (int k = 0; k < HEAD_DIM; k++) a[k] = 0.0f;
            for (int j = 0; j < seq; j++) {
                const float p = wts[j] * inv_sum;
                const float *v = V + (size_t)j * EMBEDDING_SIZE + off;
#pragma omp simd
                for (int k = 0; k < HEAD_DIM; k++) a[k] += p * v[k];
            }
        }
        free(wts);
    }
}

static void gelu_inplace(float *x, int n) {
    const float c = (float)sqrt(2.0 / M_PI);
    for (int i = 0; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    }
}

static void add_inplace(float *restrict x, const float *restrict y, size_t n) {
#pragma omp simd
    for (size_t i = 0; i < n; i++) x[i] += y[i];
}

/* ------------------------------------------------------------------------------------------
 * Model
 * ---------------------------------------------------------------------------------------- */
typedef struct {
    float *ln, *q, *k, *v, *att, *hid, *mlp;
} Scratch;

/* One transformer block, updating x[seq][E] in place:
 *   x = x + attn(norm(x));   x = x + fc2(gelu(fc1(norm(x)))) */
static void block_forward(float *x, int seq, const Block *B, Scratch *S) {
    const size_t SE = (size_t)seq * EMBEDDING_SIZE;
    layer_norm(x, S->ln, seq, EMBEDDING_SIZE);
    linear_seq(S->ln, seq, &B->q, S->q);
    linear_seq(S->ln, seq, &B->k, S->k);
    linear_seq(S->ln, seq, &B->v, S->v);
    multi_head_attention(S->q, S->k, S->v, seq, S->att);
    add_inplace(x, S->att, SE);

    layer_norm(x, S->ln, seq, EMBEDDING_SIZE);
    linear_seq(S->ln, seq, &B->fc1, S->hid);
    gelu_inplace(S->hid, seq * MLP_HIDDEN);
    linear_seq(S->hid, seq, &B->fc2, S->mlp);
    add_inplace(x, S->mlp, SE);
}

static float *model(const int *tokens, int seq, const Model *M) {
    const size_t SE = (size_t)seq * EMBEDDING_SIZE;
    float *x = (float *)malloc(SE * sizeof(float));
    for (int i = 0; i < seq; i++)  // token + position embeddings (past_length = 0)
        for (int j = 0; j < EMBEDDING_SIZE; j++)
            x[(size_t)i * EMBEDDING_SIZE + j] =
                M->wte[(size_t)tokens[i] * EMBEDDING_SIZE + j] + M->wpe[(size_t)i * EMBEDDING_SIZE + j];

    Scratch S;
    S.ln = malloc(SE * sizeof(float));
    S.q = malloc(SE * sizeof(float));
    S.k = malloc(SE * sizeof(float));
    S.v = malloc(SE * sizeof(float));
    S.att = malloc(SE * sizeof(float));
    S.mlp = malloc(SE * sizeof(float));
    S.hid = malloc((size_t)seq * MLP_HIDDEN * sizeof(float));

    for (int b = 0; b < NUM_BLOCKS; b++) block_forward(x, seq, &M->blocks[b], &S);

    // Logits for the last token only
    float *logits = (float *)malloc((size_t)VOCAB_SIZE * sizeof(float));
    linear_seq(x + (size_t)(seq - 1) * EMBEDDING_SIZE, 1, &M->logits, logits);

    free(S.ln); free(S.q); free(S.k); free(S.v); free(S.att); free(S.mlp); free(S.hid);
    free(x);
    return logits;
}

int main(void) {
    const int seqLength = 5;
    const int tokens[] = {10, 20, 30, 40, 50};

    if (!verify_rng()) {
        fprintf(stderr, "ERROR: inlined generator does not match this libc's rand(); "
                        "weights would differ from the baseline.\n");
        return 1;
    }

    double t0 = now_s();
    Model M = initialize_weights();
    double t1 = now_s();
    float *logits = model(tokens, seqLength, &M);
    double t2 = now_s();

    int max_index = 0;
    float max_value = logits[0];
    for (int i = 1; i < VOCAB_SIZE; i++)
        if (logits[i] > max_value) { max_value = logits[i]; max_index = i; }

    // It should be 25135
    printf("Predicted next token ID: %d\n", max_index);

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("PHASE init_s=%.4f forward_s=%.4f threads=%d weights_bit_identical=%s\n", t1 - t0, t2 - t1,
           threads, verify_weights(M.arena, 1u << 20) ? "yes" : "NO");

    free(logits);
    free_weights(&M);
    return 0;
}
