/*
 * Independent C99 + GMP + 256-bit MPFR Exact Verifier for Tao Row 36a
 * (Sphere Packing Density in R^4, Decoupled-Origin Cyclic Truncated 3-Point Bound).
 *
 * Shares ZERO code and ZERO numerical libraries with verify.py (Python + FLINT/Arb):
 *   - Pure C99 strict zero-float JSON parser
 *   - Layer 0: Exact GMP mpq_t geometry, normalization, and density bound check
 *   - Layer 1: Exact GMP mpq_t LDL^T positive definiteness of all harmonic blocks A^(l)
 *   - Layer 2: Exact GMP positive-Taylor-shift tail bound + 256-bit directed-rounding MPFR
 *              orthogonal Laguerre 2nd-order Taylor bisection proving Q(w) > 0 on [0, inf)
 *              and P(z) < 0 on [rho1, inf) (distinct algorithm from verify.py's Sturm sequence)
 *   - Layer 3: 256-bit directed-rounding MPFR Laguerre 2nd-order Taylor bisection for 1D pair bound
 *   - Layer 4: 256-bit directed-rounding MPFR Degree-3 Taylor Model (TM3) branch-and-bound
 *              for all-short cyclic triangles (rho0 <= u <= v <= w <= rho1)
 *   - Layer 5: 256-bit directed-rounding MPFR boundary-conforming (u, v, s) Degree-3 Taylor
 *              Model (TM3) branch-and-bound for far-opposite triangles
 *              (rho0 <= u <= v <= rho1, tau = -1 + s*(tau_max(u,v) + 1), s in [0, 1])
 *
 * Zero-allocation pre-initialized MPFR scratch workspace for native speed at full 256-bit precision.
 *
 * Compile:
 *   gcc -O3 -Wall -Wextra -o verify_mpfr verify_mpfr.c -lmpfr -lgmp -lm
 *
 * Author: Sonny
 */

#include <ctype.h>
#include <gmp.h>
#include <math.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PREC 256
#define MAX_D2 128
#define MAX_L  40
#define MAX_M  24

static void fail(const char *msg) {
    fprintf(stderr, "VERIFICATION FAILED: %s\n", msg);
    exit(1);
}

static void fail_fmt(const char *fmt, const char *arg) {
    fprintf(stderr, "VERIFICATION FAILED: ");
    fprintf(stderr, fmt, arg);
    fprintf(stderr, "\n");
    exit(1);
}

/* ------------------------------------------------------------------------- */
/* 256-bit Directed-Rounding MPFR Interval Arithmetic (Zero-Malloc Scratch)  */
/* ------------------------------------------------------------------------- */

typedef struct {
    mpfr_t lo;
    mpfr_t hi;
} iv_t;

/* Global single-threaded scratch registers (zero malloc/free inside inner loops) */
static mpfr_t S_p1, S_p2, S_p3, S_p4, S_lo, S_hi;

static void init_scratch(void) {
    mpfr_init2(S_p1, PREC); mpfr_init2(S_p2, PREC);
    mpfr_init2(S_p3, PREC); mpfr_init2(S_p4, PREC);
    mpfr_init2(S_lo, PREC); mpfr_init2(S_hi, PREC);
}

static void iv_init(iv_t *x) { mpfr_init2(x->lo, PREC); mpfr_init2(x->hi, PREC); }
static void iv_clear(iv_t *x) { mpfr_clear(x->lo); mpfr_clear(x->hi); }
static inline void iv_set(iv_t *r, const iv_t *a) { mpfr_set(r->lo, a->lo, MPFR_RNDD); mpfr_set(r->hi, a->hi, MPFR_RNDU); }
static inline void iv_set_si(iv_t *r, long v) { mpfr_set_si(r->lo, v, MPFR_RNDD); mpfr_set_si(r->hi, v, MPFR_RNDU); }
static inline void iv_set_d(iv_t *r, double v) { mpfr_set_d(r->lo, v, MPFR_RNDD); mpfr_set_d(r->hi, v, MPFR_RNDU); }
static inline void iv_set_q(iv_t *r, const mpq_t q) { mpfr_set_q(r->lo, q, MPFR_RNDD); mpfr_set_q(r->hi, q, MPFR_RNDU); }
static inline void iv_set_mpfr(iv_t *r, const mpfr_t a, const mpfr_t b) { mpfr_set(r->lo, a, MPFR_RNDD); mpfr_set(r->hi, b, MPFR_RNDU); }

static inline void iv_add(iv_t *r, const iv_t *a, const iv_t *b) {
    mpfr_add(r->lo, a->lo, b->lo, MPFR_RNDD);
    mpfr_add(r->hi, a->hi, b->hi, MPFR_RNDU);
}

static inline void iv_sub(iv_t *r, const iv_t *a, const iv_t *b) {
    mpfr_sub(S_lo, a->lo, b->hi, MPFR_RNDD);
    mpfr_sub(S_hi, a->hi, b->lo, MPFR_RNDU);
    mpfr_set(r->lo, S_lo, MPFR_RNDD);
    mpfr_set(r->hi, S_hi, MPFR_RNDU);
}

static inline void iv_mul(iv_t *r, const iv_t *a, const iv_t *b) {
    /* Fast sign-classified interval multiplication (2 mpfr_mul instead of 8 when signs are known!) */
    int alo = mpfr_sgn(a->lo), ahi = mpfr_sgn(a->hi);
    int blo = mpfr_sgn(b->lo), bhi = mpfr_sgn(b->hi);
    if (alo >= 0) {
        if (blo >= 0) {
            mpfr_mul(S_lo, a->lo, b->lo, MPFR_RNDD);
            mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(S_hi, a->lo, b->hi, MPFR_RNDU);
        } else {
            mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU);
        }
    } else if (ahi <= 0) {
        if (blo >= 0) {
            mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(S_hi, a->hi, b->lo, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(S_lo, a->hi, b->hi, MPFR_RNDD);
            mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU);
        } else {
            mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU);
        }
    } else {
        if (blo >= 0) {
            mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU);
        } else {
            mpfr_mul(S_p1, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(S_p2, a->hi, b->lo, MPFR_RNDD);
            mpfr_min(S_lo, S_p1, S_p2, MPFR_RNDD);
            mpfr_mul(S_p3, a->lo, b->lo, MPFR_RNDU);
            mpfr_mul(S_p4, a->hi, b->hi, MPFR_RNDU);
            mpfr_max(S_hi, S_p3, S_p4, MPFR_RNDU);
        }
    }
    mpfr_set(r->lo, S_lo, MPFR_RNDD);
    mpfr_set(r->hi, S_hi, MPFR_RNDU);
}

static inline void iv_fma(iv_t *acc, const iv_t *a, const iv_t *b) {
    /* acc += a * b using scratch */
    iv_t tmp;
    tmp.lo[0] = S_p1[0]; /* avoid aliasing: use direct iv_mul into static? Better: inline add */
    (void)tmp;
    int alo = mpfr_sgn(a->lo), ahi = mpfr_sgn(a->hi);
    int blo = mpfr_sgn(b->lo), bhi = mpfr_sgn(b->hi);
    if (alo >= 0) {
        if (blo >= 0) { mpfr_mul(S_lo, a->lo, b->lo, MPFR_RNDD); mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU); }
        else if (bhi <= 0) { mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD); mpfr_mul(S_hi, a->lo, b->hi, MPFR_RNDU); }
        else { mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD); mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU); }
    } else if (ahi <= 0) {
        if (blo >= 0) { mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD); mpfr_mul(S_hi, a->hi, b->lo, MPFR_RNDU); }
        else if (bhi <= 0) { mpfr_mul(S_lo, a->hi, b->hi, MPFR_RNDD); mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU); }
        else { mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD); mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU); }
    } else {
        if (blo >= 0) { mpfr_mul(S_lo, a->lo, b->hi, MPFR_RNDD); mpfr_mul(S_hi, a->hi, b->hi, MPFR_RNDU); }
        else if (bhi <= 0) { mpfr_mul(S_lo, a->hi, b->lo, MPFR_RNDD); mpfr_mul(S_hi, a->lo, b->lo, MPFR_RNDU); }
        else {
            mpfr_mul(S_p1, a->lo, b->hi, MPFR_RNDD); mpfr_mul(S_p2, a->hi, b->lo, MPFR_RNDD);
            mpfr_min(S_lo, S_p1, S_p2, MPFR_RNDD);
            mpfr_mul(S_p3, a->lo, b->lo, MPFR_RNDU); mpfr_mul(S_p4, a->hi, b->hi, MPFR_RNDU);
            mpfr_max(S_hi, S_p3, S_p4, MPFR_RNDU);
        }
    }
    mpfr_add(acc->lo, acc->lo, S_lo, MPFR_RNDD);
    mpfr_add(acc->hi, acc->hi, S_hi, MPFR_RNDU);
}

static inline void iv_mul_2si(iv_t *r, const iv_t *a, long e) {
    mpfr_mul_2si(r->lo, a->lo, e, MPFR_RNDD);
    mpfr_mul_2si(r->hi, a->hi, e, MPFR_RNDU);
}

static inline void iv_inv_pos(iv_t *r, const iv_t *a) {
    if (mpfr_sgn(a->lo) <= 0) fail("iv_inv_pos called on non-positive interval");
    mpfr_ui_div(S_lo, 1, a->hi, MPFR_RNDD);
    mpfr_ui_div(S_hi, 1, a->lo, MPFR_RNDU);
    mpfr_set(r->lo, S_lo, MPFR_RNDD);
    mpfr_set(r->hi, S_hi, MPFR_RNDU);
}

static inline void iv_rsqrt_pos(iv_t *r, const iv_t *a) {
    if (mpfr_sgn(a->lo) <= 0) fail("iv_rsqrt_pos called on non-positive interval");
    mpfr_rec_sqrt(S_lo, a->hi, MPFR_RNDD);
    mpfr_rec_sqrt(S_hi, a->lo, MPFR_RNDU);
    mpfr_set(r->lo, S_lo, MPFR_RNDD);
    mpfr_set(r->hi, S_hi, MPFR_RNDU);
}

static inline void iv_exp(iv_t *r, const iv_t *a) {
    mpfr_exp(r->lo, a->lo, MPFR_RNDD);
    mpfr_exp(r->hi, a->hi, MPFR_RNDU);
}

static inline void iv_abs_upper(mpfr_t out, const iv_t *a) {
    mpfr_abs(S_p1, a->lo, MPFR_RNDU);
    mpfr_abs(S_p2, a->hi, MPFR_RNDU);
    mpfr_max(out, S_p1, S_p2, MPFR_RNDU);
}

/* ------------------------------------------------------------------------- */
/* Minimal Strict Zero-Float JSON Parser                                     */
/* ------------------------------------------------------------------------- */

typedef struct { const char *buf; size_t pos; size_t len; } jparse_t;

static void jskip(jparse_t *p) { while (p->pos < p->len && isspace((unsigned char)p->buf[p->pos])) p->pos++; }
static char jpeek(jparse_t *p) { jskip(p); return (p->pos < p->len) ? p->buf[p->pos] : '\0'; }

static void jexpect(jparse_t *p, char c) {
    jskip(p);
    if (p->pos >= p->len || p->buf[p->pos] != c) {
        char msg[128];
        snprintf(msg, sizeof(msg), "JSON parse error: expected '%c' at byte %zu", c, p->pos);
        fail(msg);
    }
    p->pos++;
}

static char *jread_string(jparse_t *p) {
    jexpect(p, '"');
    size_t start = p->pos;
    while (p->pos < p->len && p->buf[p->pos] != '"') {
        if (p->buf[p->pos] == '\\') fail("Unexpected escape in JSON string");
        p->pos++;
    }
    if (p->pos >= p->len) fail("Unterminated JSON string");
    size_t n = p->pos - start;
    char *s = (char *)malloc(n + 1);
    if (!s) fail("OOM");
    memcpy(s, p->buf + start, n); s[n] = '\0';
    p->pos++;
    return s;
}

static long jread_int(jparse_t *p) {
    jskip(p);
    size_t start = p->pos;
    if (p->pos < p->len && p->buf[p->pos] == '-') p->pos++;
    if (p->pos >= p->len || !isdigit((unsigned char)p->buf[p->pos])) fail("Expected JSON integer");
    while (p->pos < p->len && isdigit((unsigned char)p->buf[p->pos])) p->pos++;
    if (p->pos < p->len && (p->buf[p->pos] == '.' || p->buf[p->pos] == 'e' || p->buf[p->pos] == 'E'))
        fail("Forbidden floating-point literal in strict exact-rational JSON");
    char *tmp = (char *)malloc(p->pos - start + 1);
    memcpy(tmp, p->buf + start, p->pos - start); tmp[p->pos - start] = '\0';
    long val = strtol(tmp, NULL, 10);
    free(tmp);
    return val;
}

static void parse_exact_mpq(mpq_t out, const char *s, const char *field) {
    if (!s || !*s) fail_fmt("Empty rational string in %s", field);
    for (const char *q = s; *q; q++)
        if (*q == '.' || *q == 'e' || *q == 'E') fail_fmt("Forbidden float notation in %s", field);
    const char *slash = strchr(s, '/');
    if (slash && (strchr(slash + 1, '/') || slash[1] == '-' || slash[1] == '\0'))
        fail_fmt("Malformed fraction in %s", field);
    if (mpq_set_str(out, s, 10) != 0) fail_fmt("Invalid rational string in %s", field);
    mpq_canonicalize(out);
    if (mpz_sgn(mpq_denref(out)) <= 0) fail_fmt("Non-positive denominator in %s", field);
}

static void jread_mpq(jparse_t *p, mpq_t out, const char *field) {
    char *s = jread_string(p);
    parse_exact_mpq(out, s, field);
    free(s);
}

/* ------------------------------------------------------------------------- */
/* Certificate Structure                                                     */
/* ------------------------------------------------------------------------- */

typedef struct {
    int dimension, D2, L, max_m;
    int m_rad[MAX_L + 1];
    mpq_t rho0, r_s, R_ratio, R_s, rho1, beta, claimed, exact_bound;
    mpq_t c_lag[MAX_D2 + 1], P_mono[MAX_D2 + 1], Q_mono[MAX_D2 + 1];
    mpq_t A[MAX_L + 1][MAX_M + 1][MAX_M + 1];

    iv_t rho0_iv, rho1_iv, beta_iv, inv_span_iv, mid_rho_iv;
    iv_t c_lag_iv[MAX_D2 + 1], q_lag_iv[MAX_D2 + 1], negp_lag_iv[MAX_D2 + 1];
    iv_t b_vec_iv[MAX_M];
    iv_t A_sub_iv[MAX_L + 1][MAX_M][MAX_M];
    iv_t inv_lp1_iv[MAX_L + 1];
    iv_t inv_kp2_iv[MAX_D2 + 2];
} cert_t;

static void load_cert(const char *path, cert_t *C) {
    FILE *fp = fopen(path, "rb");
    if (!fp) fail_fmt("Cannot open certificate file: %s", path);
    fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)fsz + 1);
    if (!buf) fail("OOM");
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) fail("Short read");
    buf[fsz] = '\0'; fclose(fp);

    memset(C, 0, sizeof(*C));
    mpq_init(C->rho0); mpq_init(C->r_s); mpq_init(C->R_ratio);
    mpq_init(C->R_s); mpq_init(C->rho1); mpq_init(C->beta);
    mpq_init(C->claimed); mpq_init(C->exact_bound);
    for (int k = 0; k <= MAX_D2; k++) {
        mpq_init(C->c_lag[k]); mpq_init(C->P_mono[k]); mpq_init(C->Q_mono[k]);
        iv_init(&C->c_lag_iv[k]); iv_init(&C->q_lag_iv[k]); iv_init(&C->negp_lag_iv[k]);
    }
    for (int k = 0; k <= MAX_D2 + 1; k++) iv_init(&C->inv_kp2_iv[k]);
    for (int l = 0; l <= MAX_L; l++) {
        iv_init(&C->inv_lp1_iv[l]);
        for (int i = 0; i <= MAX_M; i++) for (int j = 0; j <= MAX_M; j++) mpq_init(C->A[l][i][j]);
        for (int i = 0; i < MAX_M; i++) for (int j = 0; j < MAX_M; j++) iv_init(&C->A_sub_iv[l][i][j]);
    }
    for (int i = 0; i < MAX_M; i++) iv_init(&C->b_vec_iv[i]);
    iv_init(&C->rho0_iv); iv_init(&C->rho1_iv); iv_init(&C->beta_iv);
    iv_init(&C->inv_span_iv); iv_init(&C->mid_rho_iv);

    jparse_t p = {buf, 0, (size_t)fsz};
    jexpect(&p, '{');
    int got_schema = 0, got_c = 0, got_A = 0, got_m = 0;
    while (jpeek(&p) != '}') {
        char *key = jread_string(&p);
        jexpect(&p, ':');
        if (strcmp(key, "schema") == 0) {
            char *v = jread_string(&p);
            if (strcmp(v, "c36a-cyclic-3pt-r4-upper-v1") != 0) fail("Unexpected schema");
            free(v); got_schema = 1;
        } else if (strcmp(key, "author") == 0 || strcmp(key, "exact_bound") == 0) {
            free(jread_string(&p));
        } else if (strcmp(key, "dimension") == 0) { C->dimension = (int)jread_int(&p); }
        else if (strcmp(key, "D2") == 0) { C->D2 = (int)jread_int(&p); if (C->D2 < 1 || C->D2 > MAX_D2 || C->D2 % 2 != 1) fail("Invalid D2"); }
        else if (strcmp(key, "L") == 0) { C->L = (int)jread_int(&p); if (C->L < 1 || C->L > MAX_L) fail("Invalid L"); }
        else if (strcmp(key, "rho0") == 0) jread_mpq(&p, C->rho0, "rho0");
        else if (strcmp(key, "r_s") == 0) jread_mpq(&p, C->r_s, "r_s");
        else if (strcmp(key, "R_ratio") == 0) jread_mpq(&p, C->R_ratio, "R_ratio");
        else if (strcmp(key, "R_s") == 0) jread_mpq(&p, C->R_s, "R_s");
        else if (strcmp(key, "rho1") == 0) jread_mpq(&p, C->rho1, "rho1");
        else if (strcmp(key, "beta") == 0) jread_mpq(&p, C->beta, "beta");
        else if (strcmp(key, "claimed_upper_bound") == 0) jread_mpq(&p, C->claimed, "claimed_upper_bound");
        else if (strcmp(key, "m_radial") == 0) {
            jexpect(&p, '['); int idx = 0;
            while (jpeek(&p) != ']') {
                if (idx > MAX_L) fail("Too many m_radial");
                C->m_rad[idx++] = (int)jread_int(&p);
                if (jpeek(&p) == ',') jexpect(&p, ',');
            }
            jexpect(&p, ']'); got_m = idx;
        } else if (strcmp(key, "c_laguerre") == 0) {
            jexpect(&p, '['); int idx = 0;
            while (jpeek(&p) != ']') {
                if (idx > MAX_D2) fail("Too many c_laguerre");
                jread_mpq(&p, C->c_lag[idx++], "c_laguerre");
                if (jpeek(&p) == ',') jexpect(&p, ',');
            }
            jexpect(&p, ']'); got_c = idx;
        } else if (strcmp(key, "A_blocks") == 0) {
            jexpect(&p, '['); int l = 0;
            while (jpeek(&p) != ']') {
                if (l > MAX_L) fail("Too many A_blocks");
                jexpect(&p, '['); int i = 0;
                while (jpeek(&p) != ']') {
                    if (i > MAX_M) fail("Row too large");
                    jexpect(&p, '['); int j = 0;
                    while (jpeek(&p) != ']') {
                        if (j > MAX_M) fail("Col too large");
                        jread_mpq(&p, C->A[l][i][j], "A_blocks"); j++;
                        if (jpeek(&p) == ',') jexpect(&p, ',');
                    }
                    jexpect(&p, ']'); i++;
                    if (jpeek(&p) == ',') jexpect(&p, ',');
                }
                jexpect(&p, ']'); l++;
                if (jpeek(&p) == ',') jexpect(&p, ',');
            }
            jexpect(&p, ']'); got_A = l;
        } else fail_fmt("Unknown key: %s", key);
        free(key);
        if (jpeek(&p) == ',') jexpect(&p, ',');
    }
    jexpect(&p, '}'); free(buf);
    if (!got_schema || C->dimension != 4) fail("Invalid schema/dimension");
    if (got_m != C->L + 1 || got_c != C->D2 + 1 || got_A != C->L + 1) fail("Length mismatch");
    C->max_m = 0;
    for (int l = 0; l <= C->L; l++) if (C->m_rad[l] > C->max_m) C->max_m = C->m_rad[l];
}

/* ------------------------------------------------------------------------- */
/* Layers 0 & 1: Exact GMP Geometry, Bound, and LDL^T PSD                    */
/* ------------------------------------------------------------------------- */

static void check_layer0_and_layer1(cert_t *C) {
    mpq_t tmp, tmp2, P0, Q0, vol, live;
    mpq_init(tmp); mpq_init(tmp2); mpq_init(P0); mpq_init(Q0); mpq_init(vol); mpq_init(live);

    if (mpq_sgn(C->rho0) <= 0 || mpq_sgn(C->r_s) <= 0) fail("rho0/r_s <= 0");
    mpq_mul(tmp, C->r_s, C->r_s); if (!mpq_equal(tmp, C->rho0)) fail("r_s^2 != rho0");
    mpq_set_si(tmp, 1, 1); mpq_set_si(tmp2, 2, 1);
    if (mpq_cmp(C->R_ratio, tmp) <= 0 || mpq_cmp(C->R_ratio, tmp2) >= 0) fail("R_ratio not in (1,2)");
    mpq_mul(tmp, C->r_s, C->R_ratio); if (!mpq_equal(tmp, C->R_s)) fail("r_s*R_ratio != R_s");
    mpq_mul(tmp, C->R_s, C->R_s); if (!mpq_equal(tmp, C->rho1)) fail("R_s^2 != rho1");
    if (mpq_sgn(C->beta) < 0) fail("beta < 0");

    mpq_set_si(P0, 0, 1); mpq_set_si(Q0, 0, 1);
    for (int k = 0; k <= C->D2; k++) {
        mpq_add(P0, P0, C->c_lag[k]);
        if (k % 2 == 0) mpq_add(Q0, Q0, C->c_lag[k]);
        else mpq_sub(Q0, Q0, C->c_lag[k]);
    }
    if (mpq_sgn(Q0) <= 0) fail("Q(0) <= 0");

    mpq_mul(vol, C->rho0, C->rho0); mpq_set_si(tmp, 1, 128); mpq_mul(vol, vol, tmp);
    mpq_add(tmp, P0, C->A[0][0][0]);
    mpq_mul(C->exact_bound, vol, tmp); mpq_div(C->exact_bound, C->exact_bound, Q0);
    if (mpq_cmp(C->claimed, C->exact_bound) < 0) fail("Overclaimed bound: claimed < exact_bound");
    mpq_set_si(live, 636108, 1000000);
    if (mpq_cmp(C->claimed, live) >= 0) fail("Claimed bound does not beat [CdLS2022] = 0.636108");

    double min_piv = 1e300;
    for (int l = 0; l <= C->L; l++) {
        int n = (l == 0) ? (C->m_rad[0] + 1) : C->m_rad[l];
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if (!mpq_equal(C->A[l][i][j], C->A[l][j][i])) fail("A block not symmetric");
        mpq_t Lmat[MAX_M + 1][MAX_M + 1], Dvec[MAX_M + 1];
        for (int i = 0; i < n; i++) { mpq_init(Dvec[i]); for (int j = 0; j < n; j++) mpq_init(Lmat[i][j]); }
        for (int j = 0; j < n; j++) {
            mpq_set(tmp, C->A[l][j][j]);
            for (int k = 0; k < j; k++) {
                mpq_mul(tmp2, Lmat[j][k], Lmat[j][k]); mpq_mul(tmp2, tmp2, Dvec[k]); mpq_sub(tmp, tmp, tmp2);
            }
            if (mpq_sgn(tmp) <= 0) fail("Exact rational LDL^T failed: non-positive pivot");
            mpq_set(Dvec[j], tmp);
            double dv = mpq_get_d(tmp); if (dv < min_piv) min_piv = dv;
            mpq_set_si(Lmat[j][j], 1, 1);
            for (int i = j + 1; i < n; i++) {
                mpq_set(tmp, C->A[l][i][j]);
                for (int k = 0; k < j; k++) {
                    mpq_mul(tmp2, Lmat[i][k], Lmat[j][k]); mpq_mul(tmp2, tmp2, Dvec[k]); mpq_sub(tmp, tmp, tmp2);
                }
                mpq_div(Lmat[i][j], tmp, Dvec[j]);
            }
        }
        for (int i = 0; i < n; i++) { mpq_clear(Dvec[i]); for (int j = 0; j < n; j++) mpq_clear(Lmat[i][j]); }
    }
    printf("[Layer 0 GMP]    PASS | exact=%.12f <= claimed=%.9f (< 0.636108)\n",
           mpq_get_d(C->exact_bound), mpq_get_d(C->claimed));
    printf("[Layer 1 LDL^T]  PASS | %d exact GMP blocks strictly PD | min_pivot=%.3e\n",
           C->L + 1, min_piv);
    fflush(stdout);
    mpq_clear(tmp); mpq_clear(tmp2); mpq_clear(P0); mpq_clear(Q0); mpq_clear(vol); mpq_clear(live);
}

static void build_exact_monomials_and_intervals(cert_t *C) {
    mpz_t comb, fact; mpq_t term, coeff, neg_c, inv_q;
    mpz_init(comb); mpz_init(fact); mpq_init(term); mpq_init(coeff); mpq_init(neg_c); mpq_init(inv_q);

    for (int j = 0; j <= C->D2; j++) { mpq_set_si(C->P_mono[j], 0, 1); mpq_set_si(C->Q_mono[j], 0, 1); }
    for (int k = 0; k <= C->D2; k++) {
        mpz_set_ui(fact, 1);
        for (int j = 0; j <= k; j++) {
            mpz_mul_ui(fact, fact, (unsigned long)(j + 1));
            mpz_bin_uiui(comb, (unsigned long)k, (unsigned long)j);
            if (j % 2 == 1) mpz_neg(comb, comb);
            mpq_set_num(coeff, comb); mpq_set_den(coeff, fact); mpq_canonicalize(coeff);
            mpq_mul(term, C->c_lag[k], coeff);
            mpq_add(C->P_mono[j], C->P_mono[j], term);
            if (k % 2 == 0) mpq_add(C->Q_mono[j], C->Q_mono[j], term);
            else mpq_sub(C->Q_mono[j], C->Q_mono[j], term);
        }
        iv_set_q(&C->c_lag_iv[k], C->c_lag[k]);
        mpq_neg(neg_c, C->c_lag[k]);
        iv_set_q(&C->negp_lag_iv[k], neg_c);
        iv_set_q(&C->q_lag_iv[k], (k % 2 == 0) ? C->c_lag[k] : neg_c);
    }
    for (int k = 0; k <= C->D2 + 1; k++) {
        mpq_set_si(inv_q, 1, k + 2);
        iv_set_q(&C->inv_kp2_iv[k], inv_q);
    }
    iv_set_q(&C->rho0_iv, C->rho0); iv_set_q(&C->rho1_iv, C->rho1); iv_set_q(&C->beta_iv, C->beta);

    mpq_t span, inv_span, mid_rho, two;
    mpq_init(span); mpq_init(inv_span); mpq_init(mid_rho); mpq_init(two);
    mpq_set_si(two, 2, 1);
    mpq_sub(span, C->rho1, C->rho0); mpq_div(inv_span, two, span);
    mpq_add(mid_rho, C->rho0, C->rho1); mpq_div(mid_rho, mid_rho, two);
    iv_set_q(&C->inv_span_iv, inv_span); iv_set_q(&C->mid_rho_iv, mid_rho);
    mpq_clear(span); mpq_clear(inv_span); mpq_clear(mid_rho); mpq_clear(two);

    for (int k = 0; k < C->m_rad[0]; k++) iv_set_q(&C->b_vec_iv[k], C->A[0][0][k + 1]);
    for (int i = 0; i < C->m_rad[0]; i++)
        for (int j = 0; j < C->m_rad[0]; j++) iv_set_q(&C->A_sub_iv[0][i][j], C->A[0][i + 1][j + 1]);
    for (int l = 1; l <= C->L; l++)
        for (int i = 0; i < C->m_rad[l]; i++)
            for (int j = 0; j < C->m_rad[l]; j++) iv_set_q(&C->A_sub_iv[l][i][j], C->A[l][i][j]);
    for (int l = 0; l <= C->L; l++) { mpq_set_si(inv_q, 1, l + 1); iv_set_q(&C->inv_lp1_iv[l], inv_q); }
    mpz_clear(comb); mpz_clear(fact); mpq_clear(term); mpq_clear(coeff); mpq_clear(neg_c); mpq_clear(inv_q);
}

/* ------------------------------------------------------------------------- */
/* Layer 2: Positive-Taylor-Shift Tail + Laguerre MPFR Bisection             */
/* ------------------------------------------------------------------------- */

static void eval_laguerre_combo_012(iv_t *v0, iv_t *v1, iv_t *v2, const iv_t *c_iv, const cert_t *C, const iv_t *x) {
    static int inited = 0;
    static iv_t p0, p1, p2, c0, c1, c2, n0, n1, n2, a0, a1, a2, half, lin0, t1, t2, ck_val;
    if (!inited) {
        iv_init(&p0); iv_init(&p1); iv_init(&p2); iv_init(&c0); iv_init(&c1); iv_init(&c2);
        iv_init(&n0); iv_init(&n1); iv_init(&n2); iv_init(&a0); iv_init(&a1); iv_init(&a2);
        iv_init(&half); iv_init(&lin0); iv_init(&t1); iv_init(&t2); iv_init(&ck_val);
        iv_set_d(&half, 0.5);
        inited = 1;
    }
    iv_set_si(&p0, 1); iv_set_si(&p1, 0); iv_set_si(&p2, 0);
    iv_set(&a0, &c_iv[0]); iv_set_si(&a1, 0); iv_set_si(&a2, 0);
    if (C->D2 >= 1) {
        iv_mul(&t1, &half, x); iv_set_si(&t2, 1); iv_sub(&c0, &t2, &t1);
        iv_set_d(&c1, -0.5); iv_set_si(&c2, 0);
        iv_fma(&a0, &c_iv[1], &c0); iv_fma(&a1, &c_iv[1], &c1);
    }
    for (int k = 1; k < C->D2; k++) {
        iv_set_si(&t1, 2 * (k + 1)); iv_sub(&lin0, &t1, x);
        iv_set_si(&ck_val, k);
        iv_mul(&t1, &lin0, &c0); iv_mul(&t2, &ck_val, &p0); iv_sub(&n0, &t1, &t2); iv_mul(&n0, &n0, &C->inv_kp2_iv[k]);
        iv_mul(&t1, &lin0, &c1); iv_sub(&t1, &t1, &c0); iv_mul(&t2, &ck_val, &p1); iv_sub(&n1, &t1, &t2); iv_mul(&n1, &n1, &C->inv_kp2_iv[k]);
        iv_mul(&t1, &lin0, &c2); iv_mul_2si(&t2, &c1, 1); iv_sub(&t1, &t1, &t2); iv_mul(&t2, &ck_val, &p2); iv_sub(&n2, &t1, &t2); iv_mul(&n2, &n2, &C->inv_kp2_iv[k]);
        iv_fma(&a0, &c_iv[k + 1], &n0);
        iv_fma(&a1, &c_iv[k + 1], &n1);
        iv_fma(&a2, &c_iv[k + 1], &n2);
        iv_set(&p0, &c0); iv_set(&p1, &c1); iv_set(&p2, &c2);
        iv_set(&c0, &n0); iv_set(&c1, &n1); iv_set(&c2, &n2);
    }
    iv_set(v0, &a0); iv_set(v1, &a1); iv_set(v2, &a2);
}

static int verify_poly_positive_on_ray(const mpq_t *poly_q, const iv_t *lag_c_iv, const mpfr_t x_shift_lo, const mpfr_t x_shift_hi, const cert_t *C, const char *name, double *min_lb_out) {
    int deg = C->D2;
    if (mpq_sgn(poly_q[0]) <= 0) fail_fmt("%s <= 0 at left endpoint 0", name);
    if (mpq_sgn(poly_q[deg]) <= 0) fail_fmt("%s leading coeff <= 0", name);

    mpq_t shifted[MAX_D2 + 1], t0_q, apow, term; mpz_t comb;
    mpq_init(t0_q); mpq_init(apow); mpq_init(term); mpz_init(comb);
    for (int j = 0; j <= deg; j++) mpq_init(shifted[j]);

    long t0_int = 120; int found_t0 = 0;
    for (int tries = 0; tries < 40; tries++) {
        mpq_set_si(t0_q, t0_int, 1);
        for (int j = 0; j <= deg; j++) mpq_set_si(shifted[j], 0, 1);
        for (int k = 0; k <= deg; k++) {
            mpq_set_si(apow, 1, 1);
            for (int j = k; j >= 0; j--) {
                mpz_bin_uiui(comb, (unsigned long)k, (unsigned long)j);
                mpq_set_z(term, comb); mpq_mul(term, term, poly_q[k]); mpq_mul(term, term, apow);
                mpq_add(shifted[j], shifted[j], term); mpq_mul(apow, apow, t0_q);
            }
        }
        int all_pos = 1;
        for (int j = 0; j <= deg; j++) if (mpq_sgn(shifted[j]) <= 0) { all_pos = 0; break; }
        if (all_pos) { found_t0 = 1; break; }
        t0_int = (t0_int < 400) ? (t0_int + 20) : (t0_int * 2);
    }
    if (!found_t0) fail_fmt("Layer 2: failed positive Taylor shift for %s", name);
    for (int j = 0; j <= deg; j++) mpq_clear(shifted[j]);
    mpq_clear(t0_q); mpq_clear(apow); mpq_clear(term); mpz_clear(comb);

    mpfr_t M_fr, stp; mpfr_init2(M_fr, PREC); mpfr_init2(stp, PREC);
    mpfr_set_si(M_fr, t0_int, MPFR_RNDU);

    typedef struct { mpfr_t a, b; int depth; } seg_t;
    int cap = 65536, top = 0, init_k = 32;
    seg_t *stk = (seg_t *)malloc((size_t)cap * sizeof(seg_t));
    mpfr_div_ui(stp, M_fr, (unsigned long)init_k, MPFR_RNDU);
    for (int i = 0; i < init_k; i++) {
        mpfr_init2(stk[top].a, PREC); mpfr_init2(stk[top].b, PREC);
        mpfr_mul_ui(stk[top].a, stp, (unsigned long)i, MPFR_RNDD);
        if (i == init_k - 1) mpfr_set(stk[top].b, M_fr, MPFR_RNDU);
        else mpfr_mul_ui(stk[top].b, stp, (unsigned long)(i + 1), MPFR_RNDU);
        stk[top].depth = 0; top++;
    }
    mpfr_clear(stp);

    mpfr_t mid, rad, absd, err, lb, r2, h2n, xlo, xhi;
    iv_t xmid, xbox, fm, dm, d2m, fb, db, d2b;
    mpfr_init2(mid, PREC); mpfr_init2(rad, PREC); mpfr_init2(absd, PREC);
    mpfr_init2(err, PREC); mpfr_init2(lb, PREC); mpfr_init2(r2, PREC); mpfr_init2(h2n, PREC);
    mpfr_init2(xlo, PREC); mpfr_init2(xhi, PREC);
    iv_init(&xmid); iv_init(&xbox); iv_init(&fm); iv_init(&dm); iv_init(&d2m);
    iv_init(&fb); iv_init(&db); iv_init(&d2b);

    int cells = 0; double min_lb = 1e300;
    while (top > 0) {
        top--;
        mpfr_t a, b; mpfr_init2(a, PREC); mpfr_init2(b, PREC);
        mpfr_set(a, stk[top].a, MPFR_RNDD); mpfr_set(b, stk[top].b, MPFR_RNDU);
        int depth = stk[top].depth; mpfr_clear(stk[top].a); mpfr_clear(stk[top].b);
        if (depth > 60) fail_fmt("Layer 2 max depth exceeded for %s", name);
        cells++;

        mpfr_add(mid, a, b, MPFR_RNDN); mpfr_mul_2si(mid, mid, -1, MPFR_RNDN);
        mpfr_sub(rad, b, mid, MPFR_RNDU); mpfr_sub(err, mid, a, MPFR_RNDU);
        if (mpfr_cmp(err, rad) > 0) mpfr_set(rad, err, MPFR_RNDU);

        mpfr_add(xlo, x_shift_lo, mid, MPFR_RNDD); mpfr_add(xhi, x_shift_hi, mid, MPFR_RNDU);
        iv_set_mpfr(&xmid, xlo, xhi);
        mpfr_add(xlo, x_shift_lo, a, MPFR_RNDD); mpfr_add(xhi, x_shift_hi, b, MPFR_RNDU);
        iv_set_mpfr(&xbox, xlo, xhi);

        eval_laguerre_combo_012(&fm, &dm, &d2m, lag_c_iv, C, &xmid);
        if (mpfr_sgn(fm.hi) <= 0) fail_fmt("Layer 2 provably non-positive point for %s", name);
        eval_laguerre_combo_012(&fb, &db, &d2b, lag_c_iv, C, &xbox);
        if (mpfr_sgn(fb.lo) > 0) {
            double v = mpfr_get_d(fb.lo, MPFR_RNDD); if (v < min_lb) min_lb = v;
        } else {
            iv_abs_upper(absd, &dm); mpfr_mul(err, absd, rad, MPFR_RNDU); mpfr_sub(lb, fm.lo, err, MPFR_RNDD);
            if (mpfr_sgn(d2b.lo) < 0) {
                mpfr_mul(r2, rad, rad, MPFR_RNDU); mpfr_neg(h2n, d2b.lo, MPFR_RNDU);
                mpfr_mul(h2n, h2n, r2, MPFR_RNDU); mpfr_mul_2si(h2n, h2n, -1, MPFR_RNDU);
                mpfr_sub(lb, lb, h2n, MPFR_RNDD);
            }
            if (mpfr_sgn(lb) > 0) {
                double v = mpfr_get_d(lb, MPFR_RNDD); if (v < min_lb) min_lb = v;
            } else {
                if (top + 2 >= cap) { cap *= 2; stk = (seg_t *)realloc(stk, (size_t)cap * sizeof(seg_t)); }
                mpfr_init2(stk[top].a, PREC); mpfr_init2(stk[top].b, PREC);
                mpfr_set(stk[top].a, mid, MPFR_RNDD); mpfr_set(stk[top].b, b, MPFR_RNDU);
                stk[top].depth = depth + 1; top++;
                mpfr_init2(stk[top].a, PREC); mpfr_init2(stk[top].b, PREC);
                mpfr_set(stk[top].a, a, MPFR_RNDD); mpfr_set(stk[top].b, mid, MPFR_RNDU);
                stk[top].depth = depth + 1; top++;
            }
        }
        mpfr_clear(a); mpfr_clear(b);
    }
    mpfr_clear(M_fr); mpfr_clear(mid); mpfr_clear(rad); mpfr_clear(absd);
    mpfr_clear(err); mpfr_clear(lb); mpfr_clear(r2); mpfr_clear(h2n); mpfr_clear(xlo); mpfr_clear(xhi);
    iv_clear(&xmid); iv_clear(&xbox); iv_clear(&fm); iv_clear(&dm); iv_clear(&d2m);
    iv_clear(&fb); iv_clear(&db); iv_clear(&d2b);
    free(stk);
    *min_lb_out = min_lb;
    return cells;
}

static void check_layer2(const cert_t *C) {
    mpfr_t zero_fr; mpfr_init2(zero_fr, PREC); mpfr_set_si(zero_fr, 0, MPFR_RNDN);
    double min_q = 0.0, min_p = 0.0;
    int cq = verify_poly_positive_on_ray(C->Q_mono, C->q_lag_iv, zero_fr, zero_fr, C, "Q(w)", &min_q);
    mpfr_clear(zero_fr);

    mpq_t negP_shift[MAX_D2 + 1], a_pow, term; mpz_t comb;
    mpq_init(a_pow); mpq_init(term); mpz_init(comb);
    for (int j = 0; j <= C->D2; j++) { mpq_init(negP_shift[j]); mpq_set_si(negP_shift[j], 0, 1); }
    for (int k = 0; k <= C->D2; k++) {
        mpq_set_si(a_pow, 1, 1);
        for (int j = k; j >= 0; j--) {
            mpz_bin_uiui(comb, (unsigned long)k, (unsigned long)j);
            mpq_set_z(term, comb); mpq_mul(term, term, C->P_mono[k]); mpq_mul(term, term, a_pow);
            mpq_sub(negP_shift[j], negP_shift[j], term); mpq_mul(a_pow, a_pow, C->rho1);
        }
    }
    int cp = verify_poly_positive_on_ray(negP_shift, C->negp_lag_iv, C->rho1_iv.lo, C->rho1_iv.hi, C, "-P(rho1+t)", &min_p);
    for (int j = 0; j <= C->D2; j++) mpq_clear(negP_shift[j]);
    mpq_clear(a_pow); mpq_clear(term); mpz_clear(comb);
    printf("[Layer 2 Taylor] PASS | Q(w) > 0 (cells=%d, min_lb=%.3e) | -P(rho1+t) > 0 (cells=%d, min_lb=%.3e)\n",
           cq, min_q, cp, min_p);
    fflush(stdout);
}

/* ------------------------------------------------------------------------- */
/* Fast Zero-Malloc Chebyshev (0, 1, 2) for Layer 3                          */
/* ------------------------------------------------------------------------- */

static void eval_cheb_012(iv_t *T0, iv_t *T1, iv_t *T2, const iv_t *x, const cert_t *C) {
    static int inited = 0;
    static iv_t tx, t1, t2;
    if (!inited) { iv_init(&tx); iv_init(&t1); iv_init(&t2); inited = 1; }
    iv_sub(&t1, x, &C->mid_rho_iv); iv_mul(&tx, &t1, &C->inv_span_iv);
    iv_set_si(&T0[0], 1); iv_set_si(&T1[0], 0); iv_set_si(&T2[0], 0);
    if (C->max_m >= 2) { iv_set(&T0[1], &tx); iv_set(&T1[1], &C->inv_span_iv); iv_set_si(&T2[1], 0); }
    for (int k = 1; k < C->max_m - 1; k++) {
        iv_mul(&t1, &tx, &T0[k]); iv_mul_2si(&t1, &t1, 1); iv_sub(&T0[k + 1], &t1, &T0[k - 1]);
        iv_mul(&t1, &C->inv_span_iv, &T0[k]); iv_mul(&t2, &tx, &T1[k]); iv_add(&t1, &t1, &t2);
        iv_mul_2si(&t1, &t1, 1); iv_sub(&T1[k + 1], &t1, &T1[k - 1]);
        iv_mul(&t1, &C->inv_span_iv, &T1[k]); iv_mul_2si(&t1, &t1, 1); iv_mul(&t2, &tx, &T2[k]);
        iv_add(&t1, &t1, &t2); iv_mul_2si(&t1, &t1, 1); iv_sub(&T2[k + 1], &t1, &T2[k - 1]);
    }
}

/* ------------------------------------------------------------------------- */
/* Layer 3: 1D Pair Constraint on [rho0, rho1]                               */
/* ------------------------------------------------------------------------- */

static void eval_pair_012(iv_t *v0, iv_t *v1, iv_t *v2, const iv_t *u, const cert_t *C) {
    static int inited = 0;
    static iv_t p0, p1, p2, e0, e1, e2, coeff, half, t1, t2, T0[MAX_M], T1[MAX_M], T2[MAX_M];
    static iv_t b0, b1, b2, eb0, eb1, eb2, k0, k1, k2, r0, r1, r2;
    if (!inited) {
        iv_init(&p0); iv_init(&p1); iv_init(&p2); iv_init(&e0); iv_init(&e1); iv_init(&e2);
        iv_init(&coeff); iv_init(&half); iv_init(&t1); iv_init(&t2);
        iv_init(&b0); iv_init(&b1); iv_init(&b2); iv_init(&eb0); iv_init(&eb1); iv_init(&eb2);
        iv_init(&k0); iv_init(&k1); iv_init(&k2); iv_init(&r0); iv_init(&r1); iv_init(&r2);
        for (int k = 0; k < MAX_M; k++) { iv_init(&T0[k]); iv_init(&T1[k]); iv_init(&T2[k]); }
        iv_set_d(&half, 0.5);
        inited = 1;
    }
    eval_laguerre_combo_012(&p0, &p1, &p2, C->c_lag_iv, C, u);
    /* exp((2*beta - 0.5)*u - 2*beta*rho0) */
    iv_mul_2si(&t1, &C->beta_iv, 1); iv_sub(&coeff, &t1, &half);
    iv_mul(&t2, &coeff, u); iv_mul(&t1, &t1, &C->rho0_iv); iv_sub(&t1, &t2, &t1);
    iv_exp(&e0, &t1); iv_mul(&e1, &e0, &coeff); iv_mul(&e2, &e1, &coeff);
    /* product p * e */
    iv_mul(v0, &p0, &e0);
    iv_mul(v1, &p0, &e1); iv_fma(v1, &p1, &e0);
    iv_mul(v2, &p0, &e2); iv_mul(&t1, &p1, &e1); iv_mul_2si(&t1, &t1, 1); iv_add(v2, v2, &t1); iv_fma(v2, &p2, &e0);

    eval_cheb_012(T0, T1, T2, u, C);
    iv_set_si(&b0, 0); iv_set_si(&b1, 0); iv_set_si(&b2, 0);
    for (int k = 0; k < C->m_rad[0]; k++) {
        iv_fma(&b0, &C->b_vec_iv[k], &T0[k]);
        iv_fma(&b1, &C->b_vec_iv[k], &T1[k]);
        iv_fma(&b2, &C->b_vec_iv[k], &T2[k]);
    }
    iv_sub(&t1, u, &C->rho0_iv); iv_mul(&t1, &t1, &C->beta_iv);
    iv_exp(&eb0, &t1); iv_mul(&eb1, &eb0, &C->beta_iv); iv_mul(&eb2, &eb1, &C->beta_iv);
    /* += 2 * b * eb */
    iv_mul(&t1, &b0, &eb0); iv_mul_2si(&t1, &t1, 1); iv_add(v0, v0, &t1);
    iv_mul(&t1, &b0, &eb1); iv_fma(&t1, &b1, &eb0); iv_mul_2si(&t1, &t1, 1); iv_add(v1, v1, &t1);
    iv_mul(&t1, &b0, &eb2); iv_mul(&t2, &b1, &eb1); iv_mul_2si(&t2, &t2, 1); iv_add(&t1, &t1, &t2);
    iv_fma(&t1, &b2, &eb0); iv_mul_2si(&t1, &t1, 1); iv_add(v2, v2, &t1);

    /* += sum_l T^T A_sub[l] T */
    iv_set_si(&k0, 0); iv_set_si(&k1, 0); iv_set_si(&k2, 0);
    for (int l = 0; l <= C->L; l++) {
        int ml = C->m_rad[l];
        for (int i = 0; i < ml; i++) {
            iv_set_si(&r0, 0); iv_set_si(&r1, 0); iv_set_si(&r2, 0);
            for (int j = 0; j < ml; j++) {
                iv_fma(&r0, &C->A_sub_iv[l][i][j], &T0[j]);
                iv_fma(&r1, &C->A_sub_iv[l][i][j], &T1[j]);
                iv_fma(&r2, &C->A_sub_iv[l][i][j], &T2[j]);
            }
            iv_fma(&k0, &T0[i], &r0);
            iv_mul(&t1, &T0[i], &r1); iv_fma(&t1, &T1[i], &r0); iv_add(&k1, &k1, &t1);
            iv_mul(&t1, &T0[i], &r2); iv_mul(&t2, &T1[i], &r1); iv_mul_2si(&t2, &t2, 1);
            iv_add(&t1, &t1, &t2); iv_fma(&t1, &T2[i], &r0); iv_add(&k2, &k2, &t1);
        }
    }
    iv_add(v0, v0, &k0); iv_add(v1, v1, &k1); iv_add(v2, v2, &k2);
}

static void check_layer3_pair(const cert_t *C) {
    typedef struct { mpfr_t a, b; int depth; } seg_t;
    int cap = 32768, top = 0;
    seg_t *stk = (seg_t *)malloc((size_t)cap * sizeof(seg_t));
    mpfr_init2(stk[0].a, PREC); mpfr_init2(stk[0].b, PREC);
    mpfr_set(stk[0].a, C->rho0_iv.lo, MPFR_RNDD); mpfr_set(stk[0].b, C->rho1_iv.hi, MPFR_RNDU);
    stk[0].depth = 0; top = 1;

    mpfr_t mid, rad, err, abs_g, h2p, ub, r2;
    iv_t um_iv, ub_iv, fm, gm, d2m, fb, gb, d2b;
    mpfr_init2(mid, PREC); mpfr_init2(rad, PREC); mpfr_init2(err, PREC);
    mpfr_init2(abs_g, PREC); mpfr_init2(h2p, PREC); mpfr_init2(ub, PREC); mpfr_init2(r2, PREC);
    iv_init(&um_iv); iv_init(&ub_iv); iv_init(&fm); iv_init(&gm); iv_init(&d2m);
    iv_init(&fb); iv_init(&gb); iv_init(&d2b);

    int cells = 0, max_depth = 0; double max_ub = -1e300;
    while (top > 0) {
        top--;
        mpfr_t a, b; mpfr_init2(a, PREC); mpfr_init2(b, PREC);
        mpfr_set(a, stk[top].a, MPFR_RNDD); mpfr_set(b, stk[top].b, MPFR_RNDU);
        int depth = stk[top].depth; mpfr_clear(stk[top].a); mpfr_clear(stk[top].b);
        if (depth > max_depth) max_depth = depth;
        if (depth > 48) fail("Layer 3 Pair max depth exceeded");
        cells++;

        mpfr_add(mid, a, b, MPFR_RNDN); mpfr_mul_2si(mid, mid, -1, MPFR_RNDN);
        mpfr_sub(rad, b, mid, MPFR_RNDU); mpfr_sub(err, mid, a, MPFR_RNDU);
        if (mpfr_cmp(err, rad) > 0) mpfr_set(rad, err, MPFR_RNDU);
        iv_set_mpfr(&um_iv, mid, mid); iv_set_mpfr(&ub_iv, a, b);

        eval_pair_012(&fm, &gm, &d2m, &um_iv, C);
        if (mpfr_sgn(fm.lo) > 0) fail("Layer 3 Pair: provably positive point");
        eval_pair_012(&fb, &gb, &d2b, &ub_iv, C);
        iv_abs_upper(abs_g, &gm); mpfr_mul(err, abs_g, rad, MPFR_RNDU);
        mpfr_add(ub, fm.hi, err, MPFR_RNDU);
        if (mpfr_sgn(d2b.hi) > 0) {
            mpfr_mul(r2, rad, rad, MPFR_RNDU); mpfr_mul(h2p, d2b.hi, r2, MPFR_RNDU);
            mpfr_mul_2si(h2p, h2p, -1, MPFR_RNDU); mpfr_add(ub, ub, h2p, MPFR_RNDU);
        }
        if (mpfr_sgn(ub) < 0) {
            double v = mpfr_get_d(ub, MPFR_RNDU); if (v > max_ub) max_ub = v;
        } else {
            if (top + 2 >= cap) { cap *= 2; stk = (seg_t *)realloc(stk, (size_t)cap * sizeof(seg_t)); }
            mpfr_init2(stk[top].a, PREC); mpfr_init2(stk[top].b, PREC);
            mpfr_set(stk[top].a, mid, MPFR_RNDD); mpfr_set(stk[top].b, b, MPFR_RNDU);
            stk[top].depth = depth + 1; top++;
            mpfr_init2(stk[top].a, PREC); mpfr_init2(stk[top].b, PREC);
            mpfr_set(stk[top].a, a, MPFR_RNDD); mpfr_set(stk[top].b, mid, MPFR_RNDU);
            stk[top].depth = depth + 1; top++;
        }
        mpfr_clear(a); mpfr_clear(b);
    }
    printf("[Layer 3 Pair]   PASS | MPFR-256 cells=%d, max_depth=%d, max_ub=%.3e (< 0)\n",
           cells, max_depth, max_ub);
    fflush(stdout);
    mpfr_clear(mid); mpfr_clear(rad); mpfr_clear(err); mpfr_clear(abs_g);
    mpfr_clear(h2p); mpfr_clear(ub); mpfr_clear(r2);
    iv_clear(&um_iv); iv_clear(&ub_iv); iv_clear(&fm); iv_clear(&gm); iv_clear(&d2m);
    iv_clear(&fb); iv_clear(&gb); iv_clear(&d2b);
    free(stk);
}

/* ------------------------------------------------------------------------- */
/* 256-bit Directed-Rounding MPFR Degree-3 Taylor Model (TM3) Engine         */
/* ------------------------------------------------------------------------- */

static const int TM3_P[20] = {0, 1,0,0, 2,1,1,0,0,0, 3,2,2,1,1,1,0,0,0,0};
static const int TM3_Q[20] = {0, 0,1,0, 0,1,0,2,1,0, 0,1,0,2,1,0,3,2,1,0};
static const int TM3_R[20] = {0, 0,0,1, 0,0,1,0,1,2, 0,0,1,0,1,2,0,1,2,3};

static int TM3_KEEP_LEN[20];
static int TM3_KEEP_I[20][20];
static int TM3_KEEP_J[20][20];
static int TM3_TAIL_LEN = 0;
static int TM3_TAIL_I[400];
static int TM3_TAIL_J[400];
static int TM3_PERM_UWV[20];
static int TM3_PERM_VWU[20];
static int TM3_PQ_P[10], TM3_PQ_Q[10], TM3_PQ_IDX[10];
static int TM3_TABLES_READY = 0;

static int tm3_find_idx(int p, int q, int r) {
    for (int k = 0; k < 20; k++) {
        if (TM3_P[k] == p && TM3_Q[k] == q && TM3_R[k] == r) return k;
    }
    return -1;
}

static void tm3_init_tables(void) {
    if (TM3_TABLES_READY) return;
    for (int k = 0; k < 20; k++) TM3_KEEP_LEN[k] = 0;
    TM3_TAIL_LEN = 0;
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
            int p = TM3_P[i] + TM3_P[j];
            int q = TM3_Q[i] + TM3_Q[j];
            int r = TM3_R[i] + TM3_R[j];
            if (p + q + r <= 3) {
                int k = tm3_find_idx(p, q, r);
                int idx = TM3_KEEP_LEN[k]++;
                TM3_KEEP_I[k][idx] = i;
                TM3_KEEP_J[k][idx] = j;
            } else {
                TM3_TAIL_I[TM3_TAIL_LEN] = i;
                TM3_TAIL_J[TM3_TAIL_LEN] = j;
                TM3_TAIL_LEN++;
            }
        }
        TM3_PERM_UWV[i] = tm3_find_idx(TM3_P[i], TM3_R[i], TM3_Q[i]);
        TM3_PERM_VWU[i] = tm3_find_idx(TM3_Q[i], TM3_R[i], TM3_P[i]);
    }
    int cnt = 0;
    for (int p = 0; p < 4; p++) {
        for (int q = 0; q < 4 - p; q++) {
            TM3_PQ_P[cnt] = p;
            TM3_PQ_Q[cnt] = q;
            TM3_PQ_IDX[cnt] = tm3_find_idx(p, q, 0);
            cnt++;
        }
    }
    TM3_TABLES_READY = 1;
}

typedef struct {
    iv_t c[20];
    mpfr_t rem;
} tm3_t;

static void tm3_init(tm3_t *a) {
    for (int i = 0; i < 20; i++) iv_init(&a->c[i]);
    mpfr_init2(a->rem, PREC);
    mpfr_set_si(a->rem, 0, MPFR_RNDU);
}

static void tm3_clear(tm3_t *a) {
    for (int i = 0; i < 20; i++) iv_clear(&a->c[i]);
    mpfr_clear(a->rem);
}

static inline void tm3_zero(tm3_t *a) {
    for (int i = 0; i < 20; i++) iv_set_si(&a->c[i], 0);
    mpfr_set_si(a->rem, 0, MPFR_RNDU);
}

static inline void tm3_set(tm3_t *dst, const tm3_t *src) {
    for (int i = 0; i < 20; i++) iv_set(&dst->c[i], &src->c[i]);
    mpfr_set(dst->rem, src->rem, MPFR_RNDU);
}

static inline void tm3_set_const(tm3_t *dst, const iv_t *val) {
    tm3_zero(dst);
    iv_set(&dst->c[0], val);
}

static inline void tm3_set_var(tm3_t *dst, const iv_t *mid, const iv_t *rad, int axis) {
    tm3_zero(dst);
    iv_set(&dst->c[0], mid);
    iv_set(&dst->c[1 + axis], rad);
}

static inline void tm3_add(tm3_t *dst, const tm3_t *a, const tm3_t *b) {
    for (int i = 0; i < 20; i++) iv_add(&dst->c[i], &a->c[i], &b->c[i]);
    mpfr_add(dst->rem, a->rem, b->rem, MPFR_RNDU);
}

static inline void tm3_sub(tm3_t *dst, const tm3_t *a, const tm3_t *b) {
    for (int i = 0; i < 20; i++) iv_sub(&dst->c[i], &a->c[i], &b->c[i]);
    mpfr_add(dst->rem, a->rem, b->rem, MPFR_RNDU);
}

static inline void tm3_scale(tm3_t *dst, const tm3_t *a, const iv_t *s) {
    static int inited = 0;
    static mpfr_t abs_s;
    if (!inited) { mpfr_init2(abs_s, PREC); inited = 1; }
    iv_abs_upper(abs_s, s);
    for (int i = 0; i < 20; i++) iv_mul(&dst->c[i], &a->c[i], s);
    mpfr_mul(dst->rem, a->rem, abs_s, MPFR_RNDU);
}

static inline int iv_is_exact_zero(const iv_t *a) {
    return (mpfr_zero_p(a->lo) && mpfr_zero_p(a->hi));
}

static void tm3_mul(tm3_t *dst, const tm3_t *a, const tm3_t *b) {
    static int inited = 0;
    static tm3_t out;
    static mpfr_t aa[20], bb[20], ba, bsum, tail, prod, tmp;
    if (!inited) {
        tm3_init(&out);
        for (int i = 0; i < 20; i++) { mpfr_init2(aa[i], PREC); mpfr_init2(bb[i], PREC); }
        mpfr_init2(ba, PREC); mpfr_init2(bsum, PREC);
        mpfr_init2(tail, PREC); mpfr_init2(prod, PREC); mpfr_init2(tmp, PREC);
        inited = 1;
    }
    int nza[20], nzb[20];
    mpfr_set_si(ba, 0, MPFR_RNDU);
    mpfr_set_si(bsum, 0, MPFR_RNDU);
    for (int i = 0; i < 20; i++) {
        nza[i] = !iv_is_exact_zero(&a->c[i]);
        nzb[i] = !iv_is_exact_zero(&b->c[i]);
        if (nza[i]) { iv_abs_upper(aa[i], &a->c[i]); mpfr_add(ba, ba, aa[i], MPFR_RNDU); }
        else mpfr_set_si(aa[i], 0, MPFR_RNDU);
        if (nzb[i]) { iv_abs_upper(bb[i], &b->c[i]); mpfr_add(bsum, bsum, bb[i], MPFR_RNDU); }
        else mpfr_set_si(bb[i], 0, MPFR_RNDU);
    }
    for (int k = 0; k < 20; k++) {
        iv_set_si(&out.c[k], 0);
        int len = TM3_KEEP_LEN[k];
        for (int t = 0; t < len; t++) {
            int i = TM3_KEEP_I[k][t];
            int j = TM3_KEEP_J[k][t];
            if (nza[i] && nzb[j]) iv_fma(&out.c[k], &a->c[i], &b->c[j]);
        }
    }
    mpfr_set_si(tail, 0, MPFR_RNDU);
    for (int t = 0; t < TM3_TAIL_LEN; t++) {
        int i = TM3_TAIL_I[t];
        int j = TM3_TAIL_J[t];
        if (nza[i] && nzb[j]) {
            mpfr_mul(prod, aa[i], bb[j], MPFR_RNDU);
            mpfr_add(tail, tail, prod, MPFR_RNDU);
        }
    }
    mpfr_mul(tmp, ba, b->rem, MPFR_RNDU); mpfr_add(tail, tail, tmp, MPFR_RNDU);
    mpfr_mul(tmp, bsum, a->rem, MPFR_RNDU); mpfr_add(tail, tail, tmp, MPFR_RNDU);
    mpfr_mul(tmp, a->rem, b->rem, MPFR_RNDU); mpfr_add(tail, tail, tmp, MPFR_RNDU);
    mpfr_set(out.rem, tail, MPFR_RNDU);
    tm3_set(dst, &out);
}

static void tm3_exp(tm3_t *dst, const tm3_t *a) {
    static int inited = 0;
    static tm3_t y, y2, y3, inner;
    static iv_t half_iv, sixth_iv, e0, t1;
    static mpfr_t delta, abs_c, d2, d4, ed, tail, tmp, sixth_u;
    if (!inited) {
        tm3_init(&y); tm3_init(&y2); tm3_init(&y3); tm3_init(&inner);
        iv_init(&half_iv); iv_init(&sixth_iv); iv_init(&e0); iv_init(&t1);
        iv_set_d(&half_iv, 0.5);
        mpq_t q6; mpq_init(q6); mpq_set_si(q6, 1, 6); iv_set_q(&sixth_iv, q6); mpq_clear(q6);
        mpfr_init2(delta, PREC); mpfr_init2(abs_c, PREC); mpfr_init2(d2, PREC);
        mpfr_init2(d4, PREC); mpfr_init2(ed, PREC); mpfr_init2(tail, PREC);
        mpfr_init2(tmp, PREC); mpfr_init2(sixth_u, PREC);
        mpfr_set(sixth_u, sixth_iv.hi, MPFR_RNDU);
        inited = 1;
    }
    iv_set_si(&y.c[0], 0);
    mpfr_set(delta, a->rem, MPFR_RNDU);
    for (int i = 1; i < 20; i++) {
        iv_set(&y.c[i], &a->c[i]);
        iv_abs_upper(abs_c, &a->c[i]);
        mpfr_add(delta, delta, abs_c, MPFR_RNDU);
    }
    mpfr_set(y.rem, a->rem, MPFR_RNDU);

    tm3_mul(&y2, &y, &y);
    tm3_mul(&y3, &y2, &y);

    iv_set_si(&inner.c[0], 1);
    for (int i = 1; i < 20; i++) {
        iv_set(&inner.c[i], &y.c[i]);
        iv_fma(&inner.c[i], &half_iv, &y2.c[i]);
        iv_fma(&inner.c[i], &sixth_iv, &y3.c[i]);
    }
    mpfr_set(inner.rem, y.rem, MPFR_RNDU);
    mpfr_mul_2si(tmp, y2.rem, -1, MPFR_RNDU); mpfr_add(inner.rem, inner.rem, tmp, MPFR_RNDU);
    mpfr_mul(tmp, y3.rem, sixth_u, MPFR_RNDU); mpfr_add(inner.rem, inner.rem, tmp, MPFR_RNDU);

    mpfr_exp(ed, delta, MPFR_RNDU);
    mpfr_mul(d2, delta, delta, MPFR_RNDU);
    mpfr_mul(d4, d2, d2, MPFR_RNDU);
    mpfr_mul(tail, ed, d4, MPFR_RNDU);
    mpfr_div_ui(tail, tail, 24, MPFR_RNDU);
    mpfr_add(inner.rem, inner.rem, tail, MPFR_RNDU);

    iv_exp(&e0, &a->c[0]);
    tm3_scale(dst, &inner, &e0);
}

static int tm3_rsqrt(tm3_t *dst, const tm3_t *a) {
    static int inited = 0;
    static tm3_t z, z2, z3, inner;
    static iv_t inv_a0, rsq_a0, c1, c2, c3;
    static mpfr_t rho, abs_c, omr_lo, omr2, omr4, sq_omr, denom, r2, r4, tail, tmp, c35_128;
    if (!inited) {
        tm3_init(&z); tm3_init(&z2); tm3_init(&z3); tm3_init(&inner);
        iv_init(&inv_a0); iv_init(&rsq_a0); iv_init(&c1); iv_init(&c2); iv_init(&c3);
        iv_set_d(&c1, -0.5); iv_set_d(&c2, 0.375); iv_set_d(&c3, -0.3125);
        mpfr_init2(rho, PREC); mpfr_init2(abs_c, PREC); mpfr_init2(omr_lo, PREC);
        mpfr_init2(omr2, PREC); mpfr_init2(omr4, PREC); mpfr_init2(sq_omr, PREC);
        mpfr_init2(denom, PREC); mpfr_init2(r2, PREC); mpfr_init2(r4, PREC);
        mpfr_init2(tail, PREC); mpfr_init2(tmp, PREC); mpfr_init2(c35_128, PREC);
        mpfr_set_d(c35_128, 35.0 / 128.0, MPFR_RNDU);
        inited = 1;
    }
    if (mpfr_sgn(a->c[0].lo) <= 0) return 0;
    iv_inv_pos(&inv_a0, &a->c[0]);

    iv_set_si(&z.c[0], 0);
    for (int i = 1; i < 20; i++) iv_mul(&z.c[i], &a->c[i], &inv_a0);
    iv_abs_upper(abs_c, &inv_a0);
    mpfr_mul(z.rem, a->rem, abs_c, MPFR_RNDU);

    mpfr_set(rho, z.rem, MPFR_RNDU);
    for (int i = 1; i < 20; i++) {
        iv_abs_upper(abs_c, &z.c[i]);
        mpfr_add(rho, rho, abs_c, MPFR_RNDU);
    }
    if (mpfr_cmp_d(rho, 0.99) >= 0) return 0;

    tm3_mul(&z2, &z, &z);
    tm3_mul(&z3, &z2, &z);

    iv_set_si(&inner.c[0], 1);
    for (int i = 1; i < 20; i++) {
        iv_mul(&inner.c[i], &c1, &z.c[i]);
        iv_fma(&inner.c[i], &c2, &z2.c[i]);
        iv_fma(&inner.c[i], &c3, &z3.c[i]);
    }
    mpfr_mul_2si(inner.rem, z.rem, -1, MPFR_RNDU);
    mpfr_mul_d(tmp, z2.rem, 0.375, MPFR_RNDU); mpfr_add(inner.rem, inner.rem, tmp, MPFR_RNDU);
    mpfr_mul_d(tmp, z3.rem, 0.3125, MPFR_RNDU); mpfr_add(inner.rem, inner.rem, tmp, MPFR_RNDU);

    mpfr_ui_sub(omr_lo, 1, rho, MPFR_RNDD);
    if (mpfr_sgn(omr_lo) <= 0) return 0;
    mpfr_mul(omr2, omr_lo, omr_lo, MPFR_RNDD);
    mpfr_mul(omr4, omr2, omr2, MPFR_RNDD);
    mpfr_sqrt(sq_omr, omr_lo, MPFR_RNDD);
    mpfr_mul(denom, omr4, sq_omr, MPFR_RNDD);
    if (mpfr_sgn(denom) <= 0) return 0;

    mpfr_mul(r2, rho, rho, MPFR_RNDU);
    mpfr_mul(r4, r2, r2, MPFR_RNDU);
    mpfr_mul(tail, c35_128, r4, MPFR_RNDU);
    mpfr_div(tail, tail, denom, MPFR_RNDU);
    mpfr_add(inner.rem, inner.rem, tail, MPFR_RNDU);

    iv_rsqrt_pos(&rsq_a0, &a->c[0]);
    tm3_scale(dst, &inner, &rsq_a0);
    return 1;
}

static void tm3_upper_and_splits(mpfr_t ub_out, double *s0, double *s1, double *s2, const tm3_t *tm) {
    static int inited = 0;
    static mpfr_t abs_c;
    if (!inited) { mpfr_init2(abs_c, PREC); inited = 1; }
    mpfr_add(ub_out, tm->c[0].hi, tm->rem, MPFR_RNDU);
    double sp0 = 0.0, sp1 = 0.0, sp2 = 0.0;
    for (int i = 1; i < 20; i++) {
        int p = TM3_P[i], q = TM3_Q[i], r = TM3_R[i];
        int deg = p + q + r;
        if ((p & 1) == 0 && (q & 1) == 0 && (r & 1) == 0) {
            if (mpfr_sgn(tm->c[i].hi) > 0) {
                mpfr_add(ub_out, ub_out, tm->c[i].hi, MPFR_RNDU);
                double v = mpfr_get_d(tm->c[i].hi, MPFR_RNDU) / (double)deg;
                sp0 += v * p; sp1 += v * q; sp2 += v * r;
            }
        } else {
            iv_abs_upper(abs_c, &tm->c[i]);
            mpfr_add(ub_out, ub_out, abs_c, MPFR_RNDU);
            double v = mpfr_get_d(abs_c, MPFR_RNDU) / (double)deg;
            sp0 += v * p; sp1 += v * q; sp2 += v * r;
        }
    }
    *s0 = sp0; *s1 = sp1; *s2 = sp2;
}

/* Exact interval Taylor table alpha[k][p] for T_k(t_mid + h_t * xi) = sum_{p=0}^k alpha[k][p] * xi^p */
static void cheb_scaled_table_mpfr(iv_t alpha[MAX_M][MAX_M], const iv_t *t_mid, const iv_t *h_t, int max_m) {
    static int inited = 0;
    static iv_t two_tm, two_ht;
    if (!inited) { iv_init(&two_tm); iv_init(&two_ht); inited = 1; }
    for (int k = 0; k < max_m; k++)
        for (int p = 0; p < max_m; p++)
            iv_set_si(&alpha[k][p], 0);
    iv_set_si(&alpha[0][0], 1);
    if (max_m >= 2) {
        iv_set(&alpha[1][0], t_mid);
        iv_set(&alpha[1][1], h_t);
    }
    iv_mul_2si(&two_tm, t_mid, 1);
    iv_mul_2si(&two_ht, h_t, 1);
    for (int k = 1; k < max_m - 1; k++) {
        for (int p = 0; p <= k + 1; p++) {
            iv_set_si(&alpha[k + 1][p], 0);
            if (p <= k) iv_fma(&alpha[k + 1][p], &two_tm, &alpha[k][p]);
            if (p >= 1) iv_fma(&alpha[k + 1][p], &two_ht, &alpha[k][p - 1]);
            if (p <= k - 1) iv_sub(&alpha[k + 1][p], &alpha[k + 1][p], &alpha[k - 1][p]);
        }
    }
}

/* Exact interval Taylor table gamma[l][r] for P_l^{(4)}(tau0 + dt) = U_l(tau0 + dt)/(l+1) = sum_r gamma[l][r] * dt^r */
static void P_taylor_table_mpfr(iv_t gamma[MAX_L + 1][MAX_L + 1], const iv_t *tau0, int L, const cert_t *C) {
    static int inited = 0;
    static iv_t U[MAX_L + 1][MAX_L + 1], two_t0, two_iv;
    if (!inited) {
        for (int l = 0; l <= MAX_L; l++)
            for (int r = 0; r <= MAX_L; r++)
                iv_init(&U[l][r]);
        iv_init(&two_t0); iv_init(&two_iv);
        iv_set_si(&two_iv, 2);
        inited = 1;
    }
    for (int l = 0; l <= L; l++)
        for (int r = 0; r <= L; r++)
            iv_set_si(&U[l][r], 0);
    iv_set_si(&U[0][0], 1);
    iv_mul_2si(&two_t0, tau0, 1);
    if (L >= 1) {
        iv_set(&U[1][0], &two_t0);
        iv_set_si(&U[1][1], 2);
    }
    for (int l = 1; l < L; l++) {
        for (int r = 0; r <= l + 1; r++) {
            iv_set_si(&U[l + 1][r], 0);
            if (r <= l) iv_fma(&U[l + 1][r], &two_t0, &U[l][r]);
            if (r >= 1) iv_fma(&U[l + 1][r], &two_iv, &U[l][r - 1]);
            if (r <= l - 1) iv_sub(&U[l + 1][r], &U[l + 1][r], &U[l - 1][r]);
        }
    }
    for (int l = 0; l <= L; l++) {
        for (int r = 0; r <= l; r++) iv_mul(&gamma[l][r], &U[l][r], &C->inv_lp1_iv[l]);
        for (int r = l + 1; r <= L; r++) iv_set_si(&gamma[l][r], 0);
    }
}

/* Degree-3 Taylor Model evaluation of k_tilde(u, v, tau) in local (xi_0, xi_1, xi_2) */
static void eval_ktilde_tm3(
    tm3_t *out,
    const tm3_t *tau_tm,
    iv_t alpha[MAX_M][MAX_M],
    iv_t beta_t[MAX_M][MAX_M],
    const cert_t *C
) {
    static int inited = 0;
    static tm3_t dt, dt2, dt3, M[4], prod;
    static iv_t gamma[MAX_L + 1][MAX_L + 1];
    static iv_t B[MAX_M][MAX_M], S[MAX_M][MAX_M];
    static mpfr_t dt_bound, dt_pows[MAX_L + 1], abs_c, s_rem, s_abs, pr_tail, rem_tail_r, tmp;
    if (!inited) {
        tm3_init(&dt); tm3_init(&dt2); tm3_init(&dt3); tm3_init(&prod);
        for (int r = 0; r < 4; r++) tm3_init(&M[r]);
        for (int l = 0; l <= MAX_L; l++) {
            mpfr_init2(dt_pows[l], PREC);
            for (int r = 0; r <= MAX_L; r++) iv_init(&gamma[l][r]);
        }
        for (int i = 0; i < MAX_M; i++)
            for (int j = 0; j < MAX_M; j++) { iv_init(&B[i][j]); iv_init(&S[i][j]); }
        mpfr_init2(dt_bound, PREC); mpfr_init2(abs_c, PREC); mpfr_init2(s_rem, PREC);
        mpfr_init2(s_abs, PREC); mpfr_init2(pr_tail, PREC); mpfr_init2(rem_tail_r, PREC);
        mpfr_init2(tmp, PREC);
        inited = 1;
    }

    iv_set_si(&dt.c[0], 0);
    mpfr_set(dt_bound, tau_tm->rem, MPFR_RNDU);
    for (int i = 1; i < 20; i++) {
        iv_set(&dt.c[i], &tau_tm->c[i]);
        iv_abs_upper(abs_c, &tau_tm->c[i]);
        mpfr_add(dt_bound, dt_bound, abs_c, MPFR_RNDU);
    }
    mpfr_set(dt.rem, tau_tm->rem, MPFR_RNDU);

    tm3_mul(&dt2, &dt, &dt);
    tm3_mul(&dt3, &dt2, &dt);

    P_taylor_table_mpfr(gamma, &tau_tm->c[0], C->L, C);
    mpfr_set_si(dt_pows[0], 1, MPFR_RNDU);
    for (int r = 1; r <= C->L; r++) mpfr_mul(dt_pows[r], dt_pows[r - 1], dt_bound, MPFR_RNDU);

    for (int r = 0; r < 4; r++) tm3_zero(&M[r]);
    mpfr_set_si(rem_tail_r, 0, MPFR_RNDU);

    int r_max = (C->L < 3) ? C->L : 3;
    for (int l = 0; l <= C->L; l++) {
        int ml = C->m_rad[l];
        /* B[p][j] = sum_{i=p}^{ml-1} alpha[i][p] * A_sub[l][i][j] (alpha is lower-triangular!) */
        for (int p = 0; p < ml; p++) {
            for (int j = 0; j < ml; j++) {
                iv_set_si(&B[p][j], 0);
                for (int i = p; i < ml; i++) iv_fma(&B[p][j], &alpha[i][p], &C->A_sub_iv[l][i][j]);
            }
        }
        /* S[p][q] = sum_{j=q}^{ml-1} B[p][j] * beta_t[j][q] (beta_t is lower-triangular!) */
        mpfr_set_si(s_rem, 0, MPFR_RNDU);
        mpfr_set_si(s_abs, 0, MPFR_RNDU);
        for (int p = 0; p < ml; p++) {
            for (int q = 0; q < ml; q++) {
                iv_set_si(&S[p][q], 0);
                for (int j = q; j < ml; j++) iv_fma(&S[p][q], &B[p][j], &beta_t[j][q]);
                iv_abs_upper(abs_c, &S[p][q]);
                mpfr_add(s_abs, s_abs, abs_c, MPFR_RNDU);
                if (p + q >= 4) mpfr_add(s_rem, s_rem, abs_c, MPFR_RNDU);
            }
        }
        for (int r = 0; r <= r_max; r++) {
            const iv_t *glr = &gamma[l][r];
            if (iv_is_exact_zero(glr)) continue;
            for (int idx = 0; idx < 10; idx++) {
                int p = TM3_PQ_P[idx], q = TM3_PQ_Q[idx];
                if (p < ml && q < ml) iv_fma(&M[r].c[TM3_PQ_IDX[idx]], &S[p][q], glr);
            }
            iv_abs_upper(abs_c, glr);
            mpfr_mul(tmp, s_rem, abs_c, MPFR_RNDU);
            mpfr_add(M[r].rem, M[r].rem, tmp, MPFR_RNDU);
        }
        if (C->L >= 4 && l >= 4) {
            mpfr_set_si(pr_tail, 0, MPFR_RNDU);
            for (int r = 4; r <= l; r++) {
                iv_abs_upper(abs_c, &gamma[l][r]);
                mpfr_mul(tmp, abs_c, dt_pows[r], MPFR_RNDU);
                mpfr_add(pr_tail, pr_tail, tmp, MPFR_RNDU);
            }
            mpfr_mul(tmp, s_abs, pr_tail, MPFR_RNDU);
            mpfr_add(rem_tail_r, rem_tail_r, tmp, MPFR_RNDU);
        }
    }

    tm3_set(out, &M[0]);
    mpfr_add(out->rem, out->rem, rem_tail_r, MPFR_RNDU);
    tm3_mul(&prod, &M[1], &dt);  tm3_add(out, out, &prod);
    tm3_mul(&prod, &M[2], &dt2); tm3_add(out, out, &prod);
    tm3_mul(&prod, &M[3], &dt3); tm3_add(out, out, &prod);
}

static int eval_cyclic_term_tm3(
    tm3_t *out,
    const iv_t *am, const iv_t *ha,
    const iv_t *bm, const iv_t *hb,
    const iv_t *cm, const iv_t *hc,
    iv_t ta[MAX_M][MAX_M],
    iv_t tb[MAX_M][MAX_M],
    const cert_t *C
) {
    static int inited = 0;
    static tm3_t a_tm, b_tm, c_tm, ab_tm, rsq, sum_ab, num, tau, kt, ec_arg, ec;
    static iv_t half_iv, cm_m_r0;
    if (!inited) {
        tm3_init(&a_tm); tm3_init(&b_tm); tm3_init(&c_tm); tm3_init(&ab_tm);
        tm3_init(&rsq); tm3_init(&sum_ab); tm3_init(&num); tm3_init(&tau);
        tm3_init(&kt); tm3_init(&ec_arg); tm3_init(&ec);
        iv_init(&half_iv); iv_init(&cm_m_r0);
        iv_set_d(&half_iv, 0.5);
        inited = 1;
    }
    tm3_set_var(&a_tm, am, ha, 0);
    tm3_set_var(&b_tm, bm, hb, 1);
    tm3_set_var(&c_tm, cm, hc, 2);
    tm3_mul(&ab_tm, &a_tm, &b_tm);
    if (!tm3_rsqrt(&rsq, &ab_tm)) return 0;
    tm3_add(&sum_ab, &a_tm, &b_tm);
    tm3_sub(&num, &sum_ab, &c_tm);
    tm3_mul(&tau, &num, &rsq);
    tm3_scale(&tau, &tau, &half_iv);

    eval_ktilde_tm3(&kt, &tau, ta, tb, C);

    iv_sub(&cm_m_r0, cm, &C->rho0_iv);
    tm3_set_var(&ec_arg, &cm_m_r0, hc, 2);
    tm3_scale(&ec_arg, &ec_arg, &C->beta_iv);
    tm3_exp(&ec, &ec_arg);
    tm3_mul(out, &ec, &kt);
    return 1;
}

static int eval_short_tm3(
    tm3_t *out,
    const mpfr_t u0, const mpfr_t u1,
    const mpfr_t v0, const mpfr_t v1,
    const mpfr_t w0, const mpfr_t w1,
    mpfr_t um_out, mpfr_t vm_out, mpfr_t wm_out,
    const cert_t *C
) {
    static int inited = 0;
    static mpfr_t hu, hv, hw, tmp;
    static iv_t um_iv, hu_iv, vm_iv, hv_iv, wm_iv, hw_iv, tmid, ht;
    static iv_t alpha_u[MAX_M][MAX_M], alpha_v[MAX_M][MAX_M], alpha_w[MAX_M][MAX_M];
    static tm3_t t1, t2, t3;
    if (!inited) {
        mpfr_init2(hu, PREC); mpfr_init2(hv, PREC); mpfr_init2(hw, PREC); mpfr_init2(tmp, PREC);
        iv_init(&um_iv); iv_init(&hu_iv); iv_init(&vm_iv); iv_init(&hv_iv);
        iv_init(&wm_iv); iv_init(&hw_iv); iv_init(&tmid); iv_init(&ht);
        for (int k = 0; k < MAX_M; k++)
            for (int p = 0; p < MAX_M; p++) {
                iv_init(&alpha_u[k][p]); iv_init(&alpha_v[k][p]); iv_init(&alpha_w[k][p]);
            }
        tm3_init(&t1); tm3_init(&t2); tm3_init(&t3);
        inited = 1;
    }

    mpfr_add(um_out, u0, u1, MPFR_RNDN); mpfr_mul_2si(um_out, um_out, -1, MPFR_RNDN);
    mpfr_sub(hu, u1, um_out, MPFR_RNDU); mpfr_sub(tmp, um_out, u0, MPFR_RNDU); if (mpfr_cmp(tmp, hu) > 0) mpfr_set(hu, tmp, MPFR_RNDU);
    mpfr_add(vm_out, v0, v1, MPFR_RNDN); mpfr_mul_2si(vm_out, vm_out, -1, MPFR_RNDN);
    mpfr_sub(hv, v1, vm_out, MPFR_RNDU); mpfr_sub(tmp, vm_out, v0, MPFR_RNDU); if (mpfr_cmp(tmp, hv) > 0) mpfr_set(hv, tmp, MPFR_RNDU);
    mpfr_add(wm_out, w0, w1, MPFR_RNDN); mpfr_mul_2si(wm_out, wm_out, -1, MPFR_RNDN);
    mpfr_sub(hw, w1, wm_out, MPFR_RNDU); mpfr_sub(tmp, wm_out, w0, MPFR_RNDU); if (mpfr_cmp(tmp, hw) > 0) mpfr_set(hw, tmp, MPFR_RNDU);

    iv_set_mpfr(&um_iv, um_out, um_out); iv_set_mpfr(&hu_iv, hu, hu);
    iv_set_mpfr(&vm_iv, vm_out, vm_out); iv_set_mpfr(&hv_iv, hv, hv);
    iv_set_mpfr(&wm_iv, wm_out, wm_out); iv_set_mpfr(&hw_iv, hw, hw);

    iv_sub(&tmid, &um_iv, &C->mid_rho_iv); iv_mul(&tmid, &tmid, &C->inv_span_iv);
    iv_mul(&ht, &hu_iv, &C->inv_span_iv);
    cheb_scaled_table_mpfr(alpha_u, &tmid, &ht, C->max_m);

    iv_sub(&tmid, &vm_iv, &C->mid_rho_iv); iv_mul(&tmid, &tmid, &C->inv_span_iv);
    iv_mul(&ht, &hv_iv, &C->inv_span_iv);
    cheb_scaled_table_mpfr(alpha_v, &tmid, &ht, C->max_m);

    iv_sub(&tmid, &wm_iv, &C->mid_rho_iv); iv_mul(&tmid, &tmid, &C->inv_span_iv);
    iv_mul(&ht, &hw_iv, &C->inv_span_iv);
    cheb_scaled_table_mpfr(alpha_w, &tmid, &ht, C->max_m);

    if (!eval_cyclic_term_tm3(&t1, &um_iv, &hu_iv, &vm_iv, &hv_iv, &wm_iv, &hw_iv, alpha_u, alpha_v, C)) return 0;
    if (!eval_cyclic_term_tm3(&t2, &um_iv, &hu_iv, &wm_iv, &hw_iv, &vm_iv, &hv_iv, alpha_u, alpha_w, C)) return 0;
    if (!eval_cyclic_term_tm3(&t3, &vm_iv, &hv_iv, &wm_iv, &hw_iv, &um_iv, &hu_iv, alpha_v, alpha_w, C)) return 0;

    for (int i = 0; i < 20; i++) {
        iv_add(&out->c[i], &t1.c[i], &t2.c[TM3_PERM_UWV[i]]);
        iv_add(&out->c[i], &out->c[i], &t3.c[TM3_PERM_VWU[i]]);
    }
    mpfr_add(out->rem, t1.rem, t2.rem, MPFR_RNDU);
    mpfr_add(out->rem, out->rem, t3.rem, MPFR_RNDU);
    return 1;
}

static int eval_far_tm3(
    tm3_t *out,
    const mpfr_t u0, const mpfr_t u1,
    const mpfr_t v0, const mpfr_t v1,
    const mpfr_t s0, const mpfr_t s1,
    mpfr_t um_out, mpfr_t vm_out, mpfr_t sm_out,
    const cert_t *C
) {
    static int inited = 0;
    static mpfr_t hu, hv, hs, tmp;
    static iv_t um_iv, hu_iv, vm_iv, hv_iv, sm_iv, hs_iv, tmid, ht, half_iv, one_iv, neg1_iv;
    static iv_t alpha_u[MAX_M][MAX_M], alpha_v[MAX_M][MAX_M];
    static tm3_t u_tm, v_tm, s_tm, uv_tm, rsq, sum_uv, rho1_tm, num, tau_hi, one_tm, neg1_tm, tau_hi_p1, st_tm, tau;
    if (!inited) {
        mpfr_init2(hu, PREC); mpfr_init2(hv, PREC); mpfr_init2(hs, PREC); mpfr_init2(tmp, PREC);
        iv_init(&um_iv); iv_init(&hu_iv); iv_init(&vm_iv); iv_init(&hv_iv);
        iv_init(&sm_iv); iv_init(&hs_iv); iv_init(&tmid); iv_init(&ht);
        iv_init(&half_iv); iv_init(&one_iv); iv_init(&neg1_iv);
        iv_set_d(&half_iv, 0.5); iv_set_si(&one_iv, 1); iv_set_si(&neg1_iv, -1);
        for (int k = 0; k < MAX_M; k++)
            for (int p = 0; p < MAX_M; p++) { iv_init(&alpha_u[k][p]); iv_init(&alpha_v[k][p]); }
        tm3_init(&u_tm); tm3_init(&v_tm); tm3_init(&s_tm); tm3_init(&uv_tm); tm3_init(&rsq);
        tm3_init(&sum_uv); tm3_init(&rho1_tm); tm3_init(&num); tm3_init(&tau_hi);
        tm3_init(&one_tm); tm3_init(&neg1_tm); tm3_init(&tau_hi_p1); tm3_init(&st_tm); tm3_init(&tau);
        tm3_set_const(&one_tm, &one_iv);
        tm3_set_const(&neg1_tm, &neg1_iv);
        inited = 1;
    }

    mpfr_add(um_out, u0, u1, MPFR_RNDN); mpfr_mul_2si(um_out, um_out, -1, MPFR_RNDN);
    mpfr_sub(hu, u1, um_out, MPFR_RNDU); mpfr_sub(tmp, um_out, u0, MPFR_RNDU); if (mpfr_cmp(tmp, hu) > 0) mpfr_set(hu, tmp, MPFR_RNDU);
    mpfr_add(vm_out, v0, v1, MPFR_RNDN); mpfr_mul_2si(vm_out, vm_out, -1, MPFR_RNDN);
    mpfr_sub(hv, v1, vm_out, MPFR_RNDU); mpfr_sub(tmp, vm_out, v0, MPFR_RNDU); if (mpfr_cmp(tmp, hv) > 0) mpfr_set(hv, tmp, MPFR_RNDU);
    mpfr_add(sm_out, s0, s1, MPFR_RNDN); mpfr_mul_2si(sm_out, sm_out, -1, MPFR_RNDN);
    mpfr_sub(hs, s1, sm_out, MPFR_RNDU); mpfr_sub(tmp, sm_out, s0, MPFR_RNDU); if (mpfr_cmp(tmp, hs) > 0) mpfr_set(hs, tmp, MPFR_RNDU);

    iv_set_mpfr(&um_iv, um_out, um_out); iv_set_mpfr(&hu_iv, hu, hu);
    iv_set_mpfr(&vm_iv, vm_out, vm_out); iv_set_mpfr(&hv_iv, hv, hv);
    iv_set_mpfr(&sm_iv, sm_out, sm_out); iv_set_mpfr(&hs_iv, hs, hs);

    iv_sub(&tmid, &um_iv, &C->mid_rho_iv); iv_mul(&tmid, &tmid, &C->inv_span_iv);
    iv_mul(&ht, &hu_iv, &C->inv_span_iv);
    cheb_scaled_table_mpfr(alpha_u, &tmid, &ht, C->max_m);

    iv_sub(&tmid, &vm_iv, &C->mid_rho_iv); iv_mul(&tmid, &tmid, &C->inv_span_iv);
    iv_mul(&ht, &hv_iv, &C->inv_span_iv);
    cheb_scaled_table_mpfr(alpha_v, &tmid, &ht, C->max_m);

    tm3_set_var(&u_tm, &um_iv, &hu_iv, 0);
    tm3_set_var(&v_tm, &vm_iv, &hv_iv, 1);
    tm3_set_var(&s_tm, &sm_iv, &hs_iv, 2);
    tm3_mul(&uv_tm, &u_tm, &v_tm);
    if (!tm3_rsqrt(&rsq, &uv_tm)) return 0;

    tm3_set_const(&rho1_tm, &C->rho1_iv);
    tm3_add(&sum_uv, &u_tm, &v_tm);
    tm3_sub(&num, &sum_uv, &rho1_tm);
    tm3_mul(&tau_hi, &num, &rsq);
    tm3_scale(&tau_hi, &tau_hi, &half_iv);
    tm3_add(&tau_hi_p1, &tau_hi, &one_tm);
    tm3_mul(&st_tm, &s_tm, &tau_hi_p1);
    tm3_add(&tau, &neg1_tm, &st_tm);

    eval_ktilde_tm3(out, &tau, alpha_u, alpha_v, C);
    return 1;
}

/* ------------------------------------------------------------------------- */
/* Layer 4: 3D All-Short Cyclic Branch-and-Bound (TM3)                       */
/* ------------------------------------------------------------------------- */

typedef struct { mpfr_t u0, u1, v0, v1, w0, w1; int depth; } box3_t;

static void box3_init(box3_t *b) {
    mpfr_init2(b->u0, PREC); mpfr_init2(b->u1, PREC);
    mpfr_init2(b->v0, PREC); mpfr_init2(b->v1, PREC);
    mpfr_init2(b->w0, PREC); mpfr_init2(b->w1, PREC);
}
static void box3_clear(box3_t *b) {
    mpfr_clear(b->u0); mpfr_clear(b->u1); mpfr_clear(b->v0);
    mpfr_clear(b->v1); mpfr_clear(b->w0); mpfr_clear(b->w1);
}

static void check_layer4_short(const cert_t *C) {
    tm3_init_tables();
    int init_n = 4, cap = 131072, top = 0;
    box3_t *stk = (box3_t *)malloc((size_t)cap * sizeof(box3_t));
    mpfr_t step, tlo, thi;
    mpfr_init2(step, PREC); mpfr_init2(tlo, PREC); mpfr_init2(thi, PREC);
    mpfr_sub(step, C->rho1_iv.hi, C->rho0_iv.lo, MPFR_RNDU);
    mpfr_div_ui(step, step, (unsigned long)init_n, MPFR_RNDU);

    for (int i = 0; i < init_n; i++) {
        for (int j = i; j < init_n; j++) {
            for (int k = j; k < init_n; k++) {
                box3_init(&stk[top]);
                mpfr_mul_ui(tlo, step, (unsigned long)i, MPFR_RNDD); mpfr_add(stk[top].u0, C->rho0_iv.lo, tlo, MPFR_RNDD);
                if (i == init_n - 1) mpfr_set(stk[top].u1, C->rho1_iv.hi, MPFR_RNDU);
                else { mpfr_mul_ui(thi, step, (unsigned long)(i + 1), MPFR_RNDU); mpfr_add(stk[top].u1, C->rho0_iv.lo, thi, MPFR_RNDU); }

                mpfr_mul_ui(tlo, step, (unsigned long)j, MPFR_RNDD); mpfr_add(stk[top].v0, C->rho0_iv.lo, tlo, MPFR_RNDD);
                if (j == init_n - 1) mpfr_set(stk[top].v1, C->rho1_iv.hi, MPFR_RNDU);
                else { mpfr_mul_ui(thi, step, (unsigned long)(j + 1), MPFR_RNDU); mpfr_add(stk[top].v1, C->rho0_iv.lo, thi, MPFR_RNDU); }

                mpfr_mul_ui(tlo, step, (unsigned long)k, MPFR_RNDD); mpfr_add(stk[top].w0, C->rho0_iv.lo, tlo, MPFR_RNDD);
                if (k == init_n - 1) mpfr_set(stk[top].w1, C->rho1_iv.hi, MPFR_RNDU);
                else { mpfr_mul_ui(thi, step, (unsigned long)(k + 1), MPFR_RNDU); mpfr_add(stk[top].w1, C->rho0_iv.lo, thi, MPFR_RNDU); }
                stk[top].depth = 0; top++;
            }
        }
    }
    mpfr_clear(step); mpfr_clear(tlo); mpfr_clear(thi);

    mpfr_t um, vm, wm, ub;
    mpfr_init2(um, PREC); mpfr_init2(vm, PREC); mpfr_init2(wm, PREC); mpfr_init2(ub, PREC);
    tm3_t tm; tm3_init(&tm);

    long cells = 0; int max_depth = 0; double max_ub = -1e300;
    while (top > 0) {
        top--;
        box3_t B; box3_init(&B);
        mpfr_set(B.u0, stk[top].u0, MPFR_RNDD); mpfr_set(B.u1, stk[top].u1, MPFR_RNDU);
        mpfr_set(B.v0, stk[top].v0, MPFR_RNDD); mpfr_set(B.v1, stk[top].v1, MPFR_RNDU);
        mpfr_set(B.w0, stk[top].w0, MPFR_RNDD); mpfr_set(B.w1, stk[top].w1, MPFR_RNDU);
        B.depth = stk[top].depth; box3_clear(&stk[top]);

        if (mpfr_cmp(B.u0, B.v1) > 0 || mpfr_cmp(B.v0, B.w1) > 0) { box3_clear(&B); continue; }
        if (B.depth > max_depth) max_depth = B.depth;
        if (B.depth > 48) {
            fprintf(stderr, "  L4 box=[%.10f..%.10f, %.10f..%.10f, %.10f..%.10f]\n",
                    mpfr_get_d(B.u0, MPFR_RNDN), mpfr_get_d(B.u1, MPFR_RNDN),
                    mpfr_get_d(B.v0, MPFR_RNDN), mpfr_get_d(B.v1, MPFR_RNDN),
                    mpfr_get_d(B.w0, MPFR_RNDN), mpfr_get_d(B.w1, MPFR_RNDN));
            fail("Layer 4 Short: max depth 48 exceeded");
        }
        cells++;

        int ok = eval_short_tm3(&tm, B.u0, B.u1, B.v0, B.v1, B.w0, B.w1, um, vm, wm, C);
        if (!ok) {
            if (top + 2 >= cap) { cap *= 2; stk = (box3_t *)realloc(stk, (size_t)cap * sizeof(box3_t)); }
            box3_init(&stk[top]); box3_init(&stk[top + 1]);
            mpfr_set(stk[top].u0, um, MPFR_RNDD); mpfr_set(stk[top].u1, B.u1, MPFR_RNDU);
            mpfr_set(stk[top].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top].v1, B.v1, MPFR_RNDU);
            mpfr_set(stk[top].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top].w1, B.w1, MPFR_RNDU);
            stk[top].depth = B.depth + 1;
            mpfr_set(stk[top + 1].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top + 1].u1, um, MPFR_RNDU);
            mpfr_set(stk[top + 1].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top + 1].v1, B.v1, MPFR_RNDU);
            mpfr_set(stk[top + 1].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top + 1].w1, B.w1, MPFR_RNDU);
            stk[top + 1].depth = B.depth + 1;
            top += 2; box3_clear(&B); continue;
        }
        if (mpfr_cmp(um, vm) <= 0 && mpfr_cmp(vm, wm) <= 0 && mpfr_sgn(tm.c[0].lo) > 0)
            fail("Layer 4 Short: provably positive cyclic triangle detected");

        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        tm3_upper_and_splits(ub, &s0, &s1, &s2, &tm);
        if (mpfr_sgn(ub) < 0) {
            double v = mpfr_get_d(ub, MPFR_RNDU); if (v > max_ub) max_ub = v;
            box3_clear(&B); continue;
        }
        /* Attribute degree-4 remainder to wide axes (prevents splitting narrow axes at stationary points) */
        double du = mpfr_get_d(B.u1, MPFR_RNDU) - mpfr_get_d(B.u0, MPFR_RNDD);
        double dv = mpfr_get_d(B.v1, MPFR_RNDU) - mpfr_get_d(B.v0, MPFR_RNDD);
        double dw = mpfr_get_d(B.w1, MPFR_RNDU) - mpfr_get_d(B.w0, MPFR_RNDD);
        double u4 = du * du * du * du, v4 = dv * dv * dv * dv, w4 = dw * dw * dw * dw;
        double sum4 = u4 + v4 + w4;
        if (sum4 > 0.0) {
            double rem_d = mpfr_get_d(tm.rem, MPFR_RNDU);
            s0 += rem_d * (u4 / sum4);
            s1 += rem_d * (v4 / sum4);
            s2 += rem_d * (w4 / sum4);
        }

        if (top + 2 >= cap) { cap *= 2; stk = (box3_t *)realloc(stk, (size_t)cap * sizeof(box3_t)); }
        box3_init(&stk[top]); box3_init(&stk[top + 1]);
        mpfr_set(stk[top].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top].u1, B.u1, MPFR_RNDU);
        mpfr_set(stk[top].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top].v1, B.v1, MPFR_RNDU);
        mpfr_set(stk[top].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top].w1, B.w1, MPFR_RNDU);
        stk[top].depth = B.depth + 1;
        mpfr_set(stk[top + 1].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top + 1].u1, B.u1, MPFR_RNDU);
        mpfr_set(stk[top + 1].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top + 1].v1, B.v1, MPFR_RNDU);
        mpfr_set(stk[top + 1].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top + 1].w1, B.w1, MPFR_RNDU);
        stk[top + 1].depth = B.depth + 1;

        if (s0 >= s1 && s0 >= s2) { mpfr_set(stk[top].u0, um, MPFR_RNDD); mpfr_set(stk[top + 1].u1, um, MPFR_RNDU); }
        else if (s1 >= s2) { mpfr_set(stk[top].v0, vm, MPFR_RNDD); mpfr_set(stk[top + 1].v1, vm, MPFR_RNDU); }
        else { mpfr_set(stk[top].w0, wm, MPFR_RNDD); mpfr_set(stk[top + 1].w1, wm, MPFR_RNDU); }
        top += 2; box3_clear(&B);
    }
    printf("[Layer 4 Short]  PASS | MPFR-256 TM3 cells=%ld, max_depth=%d, max_ub=%.3e (< 0)\n",
           cells, max_depth, max_ub);
    fflush(stdout);
    mpfr_clear(um); mpfr_clear(vm); mpfr_clear(wm); mpfr_clear(ub);
    tm3_clear(&tm); free(stk);
}

/* ------------------------------------------------------------------------- */
/* Layer 5: 3D Far-Opposite Verification in Boundary-Conforming (u, v, s)    */
/* ------------------------------------------------------------------------- */

static void check_layer5_far(const cert_t *C) {
    tm3_init_tables();
    int init_ab = 4, init_s = 8, cap = 131072, top = 0;
    box3_t *stk = (box3_t *)malloc((size_t)cap * sizeof(box3_t));

    mpfr_t step_uv, step_s, one, tlo, thi;
    mpfr_init2(step_uv, PREC); mpfr_init2(step_s, PREC);
    mpfr_init2(one, PREC); mpfr_init2(tlo, PREC); mpfr_init2(thi, PREC);
    mpfr_set_si(one, 1, MPFR_RNDU);
    mpfr_sub(step_uv, C->rho1_iv.hi, C->rho0_iv.lo, MPFR_RNDU);
    mpfr_div_ui(step_uv, step_uv, (unsigned long)init_ab, MPFR_RNDU);
    mpfr_div_ui(step_s, one, (unsigned long)init_s, MPFR_RNDU);

    for (int i = 0; i < init_ab; i++) {
        for (int j = i; j < init_ab; j++) {
            mpfr_t u0, u1, v0, v1;
            mpfr_init2(u0, PREC); mpfr_init2(u1, PREC); mpfr_init2(v0, PREC); mpfr_init2(v1, PREC);
            mpfr_mul_ui(tlo, step_uv, (unsigned long)i, MPFR_RNDD); mpfr_add(u0, C->rho0_iv.lo, tlo, MPFR_RNDD);
            if (i == init_ab - 1) mpfr_set(u1, C->rho1_iv.hi, MPFR_RNDU);
            else { mpfr_mul_ui(thi, step_uv, (unsigned long)(i + 1), MPFR_RNDU); mpfr_add(u1, C->rho0_iv.lo, thi, MPFR_RNDU); }
            mpfr_mul_ui(tlo, step_uv, (unsigned long)j, MPFR_RNDD); mpfr_add(v0, C->rho0_iv.lo, tlo, MPFR_RNDD);
            if (j == init_ab - 1) mpfr_set(v1, C->rho1_iv.hi, MPFR_RNDU);
            else { mpfr_mul_ui(thi, step_uv, (unsigned long)(j + 1), MPFR_RNDU); mpfr_add(v1, C->rho0_iv.lo, thi, MPFR_RNDU); }

            for (int k = 0; k < init_s; k++) {
                mpfr_mul_ui(tlo, step_s, (unsigned long)k, MPFR_RNDD);
                if (k == init_s - 1) mpfr_set(thi, one, MPFR_RNDU);
                else mpfr_mul_ui(thi, step_s, (unsigned long)(k + 1), MPFR_RNDU);
                box3_init(&stk[top]);
                mpfr_set(stk[top].u0, u0, MPFR_RNDD); mpfr_set(stk[top].u1, u1, MPFR_RNDU);
                mpfr_set(stk[top].v0, v0, MPFR_RNDD); mpfr_set(stk[top].v1, v1, MPFR_RNDU);
                mpfr_set(stk[top].w0, tlo, MPFR_RNDD); mpfr_set(stk[top].w1, thi, MPFR_RNDU);
                stk[top].depth = 0; top++;
            }
            mpfr_clear(u0); mpfr_clear(u1); mpfr_clear(v0); mpfr_clear(v1);
        }
    }
    mpfr_clear(step_uv); mpfr_clear(step_s); mpfr_clear(one); mpfr_clear(tlo); mpfr_clear(thi);

    mpfr_t um, vm, sm, ub;
    mpfr_init2(um, PREC); mpfr_init2(vm, PREC); mpfr_init2(sm, PREC); mpfr_init2(ub, PREC);
    tm3_t tm; tm3_init(&tm);

    long cells = 0; int max_depth = 0; double max_ub = -1e300;
    while (top > 0) {
        top--;
        box3_t B; box3_init(&B);
        mpfr_set(B.u0, stk[top].u0, MPFR_RNDD); mpfr_set(B.u1, stk[top].u1, MPFR_RNDU);
        mpfr_set(B.v0, stk[top].v0, MPFR_RNDD); mpfr_set(B.v1, stk[top].v1, MPFR_RNDU);
        mpfr_set(B.w0, stk[top].w0, MPFR_RNDD); mpfr_set(B.w1, stk[top].w1, MPFR_RNDU);
        B.depth = stk[top].depth; box3_clear(&stk[top]);

        if (mpfr_cmp(B.u0, B.v1) > 0) { box3_clear(&B); continue; }
        if (B.depth > max_depth) max_depth = B.depth;
        if (B.depth > 48) {
            fprintf(stderr, "  L5 box=[%.10f..%.10f, %.10f..%.10f, %.10f..%.10f]\n",
                    mpfr_get_d(B.u0, MPFR_RNDN), mpfr_get_d(B.u1, MPFR_RNDN),
                    mpfr_get_d(B.v0, MPFR_RNDN), mpfr_get_d(B.v1, MPFR_RNDN),
                    mpfr_get_d(B.w0, MPFR_RNDN), mpfr_get_d(B.w1, MPFR_RNDN));
            fail("Layer 5 Far: max depth 48 exceeded");
        }
        cells++;

        int ok = eval_far_tm3(&tm, B.u0, B.u1, B.v0, B.v1, B.w0, B.w1, um, vm, sm, C);
        if (!ok) {
            if (top + 2 >= cap) { cap *= 2; stk = (box3_t *)realloc(stk, (size_t)cap * sizeof(box3_t)); }
            box3_init(&stk[top]); box3_init(&stk[top + 1]);
            mpfr_set(stk[top].u0, um, MPFR_RNDD); mpfr_set(stk[top].u1, B.u1, MPFR_RNDU);
            mpfr_set(stk[top].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top].v1, B.v1, MPFR_RNDU);
            mpfr_set(stk[top].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top].w1, B.w1, MPFR_RNDU);
            stk[top].depth = B.depth + 1;
            mpfr_set(stk[top + 1].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top + 1].u1, um, MPFR_RNDU);
            mpfr_set(stk[top + 1].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top + 1].v1, B.v1, MPFR_RNDU);
            mpfr_set(stk[top + 1].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top + 1].w1, B.w1, MPFR_RNDU);
            stk[top + 1].depth = B.depth + 1;
            top += 2; box3_clear(&B); continue;
        }
        if (mpfr_cmp(um, vm) <= 0 && mpfr_sgn(tm.c[0].lo) > 0)
            fail("Layer 5 Far: provably positive far-opposite triangle detected");

        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
        tm3_upper_and_splits(ub, &s0, &s1, &s2, &tm);
        if (mpfr_sgn(ub) < 0) {
            double v = mpfr_get_d(ub, MPFR_RNDU); if (v > max_ub) max_ub = v;
            box3_clear(&B); continue;
        }
        /* Attribute degree-4 remainder to wide normalized axes (span_uv vs span_s=1) */
        double span_uv = mpfr_get_d(C->rho1_iv.hi, MPFR_RNDU) - mpfr_get_d(C->rho0_iv.lo, MPFR_RNDD);
        double du = (mpfr_get_d(B.u1, MPFR_RNDU) - mpfr_get_d(B.u0, MPFR_RNDD)) / span_uv;
        double dv = (mpfr_get_d(B.v1, MPFR_RNDU) - mpfr_get_d(B.v0, MPFR_RNDD)) / span_uv;
        double ds = (mpfr_get_d(B.w1, MPFR_RNDU) - mpfr_get_d(B.w0, MPFR_RNDD));
        double u4 = du * du * du * du, v4 = dv * dv * dv * dv, s4 = ds * ds * ds * ds;
        double sum4 = u4 + v4 + s4;
        if (sum4 > 0.0) {
            double rem_d = mpfr_get_d(tm.rem, MPFR_RNDU);
            s0 += rem_d * (u4 / sum4);
            s1 += rem_d * (v4 / sum4);
            s2 += rem_d * (s4 / sum4);
        }

        if (top + 2 >= cap) { cap *= 2; stk = (box3_t *)realloc(stk, (size_t)cap * sizeof(box3_t)); }
        box3_init(&stk[top]); box3_init(&stk[top + 1]);
        mpfr_set(stk[top].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top].u1, B.u1, MPFR_RNDU);
        mpfr_set(stk[top].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top].v1, B.v1, MPFR_RNDU);
        mpfr_set(stk[top].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top].w1, B.w1, MPFR_RNDU);
        stk[top].depth = B.depth + 1;
        mpfr_set(stk[top + 1].u0, B.u0, MPFR_RNDD); mpfr_set(stk[top + 1].u1, B.u1, MPFR_RNDU);
        mpfr_set(stk[top + 1].v0, B.v0, MPFR_RNDD); mpfr_set(stk[top + 1].v1, B.v1, MPFR_RNDU);
        mpfr_set(stk[top + 1].w0, B.w0, MPFR_RNDD); mpfr_set(stk[top + 1].w1, B.w1, MPFR_RNDU);
        stk[top + 1].depth = B.depth + 1;

        if (s0 >= s1 && s0 >= s2) { mpfr_set(stk[top].u0, um, MPFR_RNDD); mpfr_set(stk[top + 1].u1, um, MPFR_RNDU); }
        else if (s1 >= s2) { mpfr_set(stk[top].v0, vm, MPFR_RNDD); mpfr_set(stk[top + 1].v1, vm, MPFR_RNDU); }
        else { mpfr_set(stk[top].w0, sm, MPFR_RNDD); mpfr_set(stk[top + 1].w1, sm, MPFR_RNDU); }
        top += 2; box3_clear(&B);
    }
    printf("[Layer 5 Far]    PASS | MPFR-256 TM3 cells=%ld, max_depth=%d, max_ub=%.3e (< 0)\n",
           cells, max_depth, max_ub);
    fflush(stdout);
    mpfr_clear(um); mpfr_clear(vm); mpfr_clear(sm); mpfr_clear(ub);
    tm3_clear(&tm); free(stk);
}

int main(int argc, char **argv) {
    const char *path = (argc >= 2) ? argv[1] : "cert_36a.json";
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    init_scratch();

    printf("=== Tao Row 36a Independent C99 + GMP + 256-bit MPFR Verifier ===\n");
    printf("Certificate: %s\n", path);
    fflush(stdout);

    cert_t C;
    load_cert(path, &C);
    check_layer0_and_layer1(&C);
    build_exact_monomials_and_intervals(&C);
    check_layer2(&C);
    check_layer3_pair(&C);
    check_layer4_short(&C);
    check_layer5_far(&C);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    printf("[Total Time]     %.2fs\n", elapsed);
    printf("RESULT: PASS => UNCONDITIONAL Delta_4 <= %.9f\n", mpq_get_d(C.claimed));
    return 0;
}
