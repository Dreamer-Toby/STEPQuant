// KDA state kernels for one column-scale vector per bit-width (column_groups=4).
//
// Rows of a head are stored sorted by bit-width (8,4,2,6,16). A lane owns four adjacent value columns, so a warp covers
// all 128, and the NW warps of a block (one block per head) share the rows in runs of whole units of four.
// Codes of a column form one tight bit stream along the key axis: word w of column j is at code+4*(128*w+j).
//
// KERNEL 0 kda_read      : gates, normalisation, readout. Writes output, column innovations and row factors.
//        1 kda_writeback : in-place update, row/column fit (absmax start, one weighted least-squares fit), code stores.
//        2 kda_encode    : the same fit from a dense [H,K,V] FP32 state.
//        3 kda_decode    : dense reconstruction (one warp).
//
// Compile-time: KERNEL, NW, Q_T V_T G_T B_T A_T D_T S_T (input types), NORMALIZE, RAW_GATES, and EAGER for kda_read with
// NW = 4: with few blocks per SM latency is all that counts, so a block requests everything it reads up front.
typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
#define INL __device__ __forceinline__
#define K 128
#define T (32 * NW)
#define C 4
#define FC for (int c = 0; c < C; ++c)
#define UNROLL _Pragma("unroll")

struct bf16 { u16 x; };
struct fp16 { u16 x; };
INL float f32(float v) { return v; }
INL float f32(bf16 v) { return __uint_as_float((u32)v.x << 16); }
INL float f32(fp16 v) { float r; asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v.x)); return r; }
INL u16 to_half(float v) { u16 r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
INL void put(float *p, float v) { *p = v; }
INL void put(bf16 *p, float v) { u32 b = __float_as_uint(v); p->x = (u16)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16); }
INL void put(fp16 *p, float v) { p->x = to_half(v); }
INL float fast_rcp(float v) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
INL float fp16_scale(float v) { fp16 h; h.x = to_half(fminf(fmaxf(v, 5.9604644775390625e-8f), 65504.f)); return f32(h); }

struct Meta { int code, tail, n[4], np, rows, col[4], piv, bits, zero, unused; };

// ---- C adjacent columns -------------------------------------------------------------------------------------------
INL void ld_words(const u32 *p, u32 *o) { const uint4 v = *(const uint4 *)p; o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }
INL void st_words(u32 *p, const u32 *o) { *(uint4 *)p = make_uint4(o[0], o[1], o[2], o[3]); }
INL void ld_float(const float *p, float *o) { const float4 v = *(const float4 *)p; o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }
INL void st_float(float *p, const float *o) { *(float4 *)p = make_float4(o[0], o[1], o[2], o[3]); }
INL void halves(ushort4 v, float *o) {
    fp16 h;
    h.x = v.x; o[0] = f32(h); h.x = v.y; o[1] = f32(h); h.x = v.z; o[2] = f32(h); h.x = v.w; o[3] = f32(h);
}
INL void ld_half(const u8 *p, float *o) { halves(*(const ushort4 *)p, o); }
INL void st_half(u8 *p, const float *o) { *(ushort4 *)p = make_ushort4(to_half(o[0]), to_half(o[1]), to_half(o[2]), to_half(o[3])); }

// ---- code stream --------------------------------------------------------------------------------------------------
struct Stream {  // full words, then the last 0-31 bits of a column as bytes; the latter stay in registers
    u32 *w; u8 *tail; int full, nb; u32 last[C], one;
#if EAGER
    const u32 *copy;  // the words in shared memory
#endif
    INL Stream(u8 *page, const Meta &m, int j, bool read = true) : w((u32 *)(page + m.code) + j), tail(page + m.tail + j), full(m.bits >> 5), nb(((m.bits & 31) + 7) >> 3) {
        one = 0x3f800000u + (m.zero & 1);
        UNROLL FC last[c] = 0;
        if (read) UNROLL for (int b = 0; b < 4; ++b) if (b < nb) UNROLL FC last[c] |= (u32)tail[128 * b + c] << (8 * b);
    }
    INL void load(int i, u32 *o) const {
#if EAGER
        if (i < full) ld_words(copy + 128 * i, o);
#else
        if (i < full) ld_words(w + 128 * i, o);
#endif
        else UNROLL FC o[c] = last[c];  // words past the end are never used
    }
};
struct Reader {  // 32-bit windows at any bit position; prefetches at most one word past the window
    const Stream &s; int i; u32 sh; u32 cur[C], nxt[C];
    INL Reader(const Stream &s_, int pos) : s(s_), i(pos >> 5), sh(pos & 31) { UNROLL FC cur[c] = 0; if (i >= 0) s.load(i, cur); s.load(++i, nxt); }
    INL void next(u32 *o, int bits) {
        UNROLL FC o[c] = __funnelshift_r(cur[c], nxt[c], sh);
        sh += bits;
        if (sh >= 32) { sh -= 32; UNROLL FC cur[c] = nxt[c]; s.load(++i, nxt); }
    }
};
struct Writer {  // appends codes from bit `pos`; a first word shared with the previous warp and the last partial word are kept back
    const Stream &s; int i, fill, shared; u32 acc[C], head[C];
    INL Writer(const Stream &s_, int pos) : s(s_), i(pos >> 5), fill(pos & 31), shared(pos & 31 ? pos >> 5 : -1) { UNROLL FC acc[c] = head[c] = 0; }
    INL void push(const u32 *v, int bits) {  // bits above `bits` are zero
        u32 o[C]; UNROLL FC o[c] = acc[c] | (v[c] << fill);
        const int f = fill + bits;
        if (f >= 32) {
            if (i == shared) UNROLL FC head[c] = o[c]; else st_words(s.w + 128 * i, o);
            ++i; UNROLL FC acc[c] = __funnelshift_l(v[c], 0u, (u32)fill); fill = f - 32;
        } else { UNROLL FC acc[c] = o[c]; fill = f; }
    }
};

// value = (code - OFF) * STEP with STEP = 2 for 2 bit and 1 otherwise; levels are integers up to LIM
template <int W> struct Width { enum { LIM = W == 2 ? 3 : (1 << (W - 1)) - 1, LEAD = W == 8 ? 0 : W == 6 ? 5 : 15 }; };
template <int W> INL float code_off() { return W == 2 ? 1.5f : (float)Width<W>::LIM; }

// Kernels work on units of four rows (small loop bodies: instruction fetch dominates otherwise) and C columns.
#define ROWS UNROLL for (int i = 0; i < 4; ++i)
INL float amp(int W, int i) { return W == 6 ? 64.f : (float)(1 << (8 - ((W * i) & 7))); }
template <int W> struct Unit {
    u32 w[C], one;  // the window starts LEAD bits before the first code; one = bits of 1.f, opaque so that mask and exponent share a LOP3
    // 1 + code / amp(i), built from the bits: integer-to-float conversions run at a quarter of the arithmetic rate.
    INL float get(int i, int c) const {
        const int at = Width<W>::LEAD + W * i, to = W == 6 ? 17 : 15 + ((W * i) & 7);
        const u32 v = at > to ? w[c] >> (at - to) : w[c] << (to - at);
        return __uint_as_float((v & (((1u << W) - 1u) << to)) | one);
    }
};
struct Dense { const float *st; const u32 *rows; int j; };  // [K,V] FP32 state of one head and its row table
template <int W> struct DenseUnit { float v[4][C]; INL float get(int i, int c) const { return v[i][c]; } };

// Coefficients of a group start at a multiple of 4 and are zero past its rows, so a partly filled unit runs through the
// same code: absent rows contribute nothing.
#define SLOTS 144  // 128 rows, five groups
INL int pad(int n) { return (n + 3) & ~3; }
// A warp visits rows lo..hi-1 of a group (lo a multiple of 4): f.unit(codes, first slot, rows left), f.flush(rows) after each word.
template <int W, class F> INL void scan(const Stream &s, int p0, int slot, int lo, int hi, int pos, F &f) {
    Reader r(s, pos + W * lo - (W == 6 ? Width<W>::LEAD : 0));
    Unit<W> u; u.one = s.one;
    if (W == 6) { _Pragma("unroll 1") for (int p = lo; p < hi; p += 4) { r.next(u.w, 24); f.unit(u, slot + p, hi - p); f.flush(min(hi - p, 4)); } return; }
    _Pragma("unroll 1") for (int p = lo; p < hi; p += 32 / W) {
        u32 word[C]; r.next(word, 32);
        const int n = min(hi - p, 32 / W);
        _Pragma("unroll 1") for (int q = 0; q < n; q += 4) {
            UNROLL FC u.w[c] = W == 8 ? word[c] : __funnelshift_r(word[c], word[c], W * q - Width<W>::LEAD);
            f.unit(u, slot + p + q, n - q);
        }
        f.flush(n);
    }
}
template <int W, class F> INL void scan(const Dense &s, int p0, int slot, int lo, int hi, int pos, F &f) {
    DenseUnit<W> u;
    _Pragma("unroll 1") for (int p = lo; p < hi; p += 4) {
        ROWS { if (p + i < hi) ld_float(s.st + 128 * (s.rows[p0 + p + i] & 255) + s.j, u.v[i]); else UNROLL FC u.v[i][c] = 0.f; }
        f.unit(u, slot + p, hi - p); f.flush(min(hi - p, 4));
    }
}
INL int integer_rows(const Meta &m) { return m.n[0] + m.n[1] + m.n[2] + m.n[3]; }
INL int integer_slots(const Meta &m) { return pad(m.n[0]) + pad(m.n[1]) + pad(m.n[2]) + pad(m.n[3]); }
INL int first_slot(int r, int slots) { return r * (slots / 4) / NW * 4; }  // rows are shared out by coefficient slot
INL bool visits(const Meta &m, int slots, int r, int g) {
    int slot = 0; UNROLL for (int i = 0; i < 4; ++i) if (i < g) slot += pad(m.n[i]);
    return m.n[g] && first_slot(r, slots) < slot + pad(m.n[g]) && first_slot(r + 1, slots) > slot;
}
INL int bit_position(const Meta &m, int slot) {  // of the first code at or after a coefficient slot
    int bits = 0;
    UNROLL for (int g = 0; g < 4; ++g) { const int n = m.n[g], w = g == 0 ? 8 : g == 1 ? 4 : g == 2 ? 2 : 6; bits += w * (slot < 0 ? 0 : slot < n ? slot : n); slot -= pad(n); }
    return bits;
}
#define GROUP(W_, G_, ...)                                                                                              \
    { enum { W = W_, G = G_ }; const int n = m.n[G], lo = max(first_ - slot, 0), hi = min(last_ - slot, n);                  \
      if (lo < hi) { __VA_ARGS__ } p0 += n; slot += pad(n); pos += W * n; }
// Runs the body for every group in coefficient slots from..to-1.
#define EACH_GROUP(m, FROM, TO, ...)                                                                                    \
    { const int first_ = FROM, last_ = TO; int p0 = 0, slot = 0, pos = 0; GROUP(8, 0, __VA_ARGS__) GROUP(4, 1, __VA_ARGS__) GROUP(2, 2, __VA_ARGS__) GROUP(6, 3, __VA_ARGS__) }
// Table entry of a stored row: key row, coefficient slot, width (16 for pivots) and position within its unit.
struct Row { int key, slot, W, i; INL Row(u32 x) : key(x & 255), slot(x >> 8 & 255), W(x >> 16 & 255), i(x >> 24) {} };
INL float step_of(const Row &r) { return r.W == 2 ? 2.f : 1.f; }

// ---- foreground ---------------------------------------------------------------------------------------------------
template <int W> struct ReadRows {
    const float2 *kq; float k[C], q[C];
    INL void flush(int rows) {}
    template <class U> INL void unit(const U &u, int p, int m) {
        float bk = 0.f, bq = 0.f;  // get() = 1 + code/amp and the coefficients carry amp, so each row adds (amp + OFF) * x too much
        ROWS { const float o = 1.f + code_off<W>() / amp(W, i); bk = fmaf(kq[p + i].x, o, bk); bq = fmaf(kq[p + i].y, o, bq); }
        UNROLL FC { k[c] -= bk; q[c] -= bq; }
        ROWS { const float2 a = kq[p + i]; UNROLL FC { const float v = u.get(i, c); k[c] = fmaf(v, a.x, k[c]); q[c] = fmaf(v, a.y, q[c]); } }
    }
};

#if KERNEL == 0
extern "C" __global__ void kda_read(u8 *__restrict__ pages, i64 page_bytes, int H, const Meta *__restrict__ metas, const u32 *__restrict__ table,
        const S_T *__restrict__ slots, const Q_T *__restrict__ Q, const Q_T *__restrict__ Key, const V_T *__restrict__ Val,
        const G_T *__restrict__ Gate, const B_T *__restrict__ Beta, const A_T *__restrict__ alog, const D_T *__restrict__ bias,
        int qs, int ks, int vs, int gs, int bs, int hr, float scale, Q_T *__restrict__ Out, float2 *__restrict__ rowin, float *__restrict__ Delta, i64 *__restrict__ stable) {
    __shared__ float2 kq[SLOTS];
    __shared__ float red[NW][3];
    __shared__ __align__(16) float acc[NW][2][128];
#if EAGER
    __shared__ __align__(16) u32 words[33 * 128];  // at most 128 rows of 8 bits, and one word of read-ahead
#endif
    enum { P = K / T };  // rows prepared by each thread
#define FP UNROLL for (int i = 0; i < P; ++i)
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, h = blockIdx.x % H, b = blockIdx.x / H, j = lane * C;
    const u32 *rows = table + h * 128;
    const Meta m = metas[h];
    u32 entry[P]; FP entry[i] = rows[t + T * i];
    const i64 slot_ = slots[b];
    if (h == 0 && t == 0) stable[b] = slot_;
    const i64 at = ((i64)b * H + h) * 128;
    if (slot_ <= 0) { if (warp == 0) UNROLL FC { put(Out + at + j + c, 0.f); Delta[at + j + c] = 0.f; } return; }
    u8 *page = pages + slot_ * page_bytes;
    const V_T *vp = Val + (i64)b * vs + h * 128 + j;
    const int total = integer_slots(m), from = first_slot(warp, total), to = first_slot(warp + 1, total);
#if EAGER
    Stream s(page, m, j); s.copy = words + j;
    enum { WORDS = SLOTS / NW / 4 + 2 };
    const int w0 = max(bit_position(m, from) - 5, 0) >> 5, w1 = min((bit_position(m, to) + 31) >> 5, s.full);
    uint4 code[WORDS]; UNROLL for (int i = 0; i < WORDS; ++i) if (w0 + i < w1) code[i] = *(const uint4 *)(s.w + 128 * (w0 + i));
    ushort4 scales[4]; UNROLL for (int g = 0; g < 4; ++g) if (m.n[g]) scales[g] = *(const ushort4 *)(page + m.col[g] + 2 * j);
    ushort4 pivot; if (warp < m.np) pivot = *(const ushort4 *)(page + m.piv + 256 * warp + 2 * j);
    V_T value[C]; UNROLL FC value[c] = vp[c];
#endif
    const Q_T *qp = Q + (i64)b * qs + (h / hr) * K, *kp = Key + (i64)b * ks + (h / hr) * K;
    const G_T *gp = Gate + (i64)b * gs + h * K;
    Q_T qr[P], kr[P]; G_T gr[P]; fp16 factor[P];
    FP { const Row w(entry[i]); qr[i] = qp[w.key]; kr[i] = kp[w.key]; gr[i] = gp[w.key]; factor[i] = ((const fp16 *)(page + m.rows))[w.W != 16 ? t + T * i : 0]; }
    const B_T br = Beta[(i64)b * bs + h];
#if RAW_GATES
    const A_T ar = alog[h]; D_T shift[P]; FP shift[i] = bias[h * K + Row(entry[i]).key];
    const float ea = -expf(f32(ar)), beta = 1.f / (1.f + expf(-f32(br)));
#else
    const float beta = f32(br);
#endif
    for (int i = t; i < SLOTS; i += T) kq[i] = make_float2(0.f, 0.f);
    __syncthreads();
    // The readout is linear in Q and K, so their norms are applied to its result and the rows need not wait for them.
    float kv[P], decay[P], qq = 0, kk = 0, qk = 0;
    FP {
        const Row w(entry[i]); const float qv = f32(qr[i]); kv[i] = f32(kr[i]);
        qq = fmaf(qv, qv, qq); kk = fmaf(kv[i], kv[i], kk); qk = fmaf(qv, kv[i], qk);
        float g = f32(gr[i]);
#if RAW_GATES
        const float u = g + f32(shift[i]);
        g = ea * (u > 20.f ? u : log1pf(expf(fminf(u, 20.f))));
#endif
        float a = expf(g);
        if (w.W != 16) a *= f32(factor[i]);
        decay[i] = a;
        if (w.W != 16) a *= amp(w.W, w.i) * step_of(w);
        kq[w.slot] = make_float2(kv[i] * a, qv * a);
    }
    UNROLL for (int d = 16; d; d >>= 1) { qq += __shfl_xor_sync(~0u, qq, d); kk += __shfl_xor_sync(~0u, kk, d); qk += __shfl_xor_sync(~0u, qk, d); }
    if (lane == 0) { red[warp][0] = qq; red[warp][1] = kk; red[warp][2] = qk; }
#if EAGER
    UNROLL for (int i = 0; i < WORDS; ++i) if (w0 + i < w1) *(uint4 *)(words + 128 * (w0 + i) + j) = code[i];
    __syncthreads();
#else
    __syncthreads();
    const Stream s(page, m, j);
#endif
    if (NW > 1) { qq = kk = qk = 0; UNROLL for (int w = 0; w < NW; ++w) { qq += red[w][0]; kk += red[w][1]; qk += red[w][2]; } }
    float nq = scale, nk = 1.f;
#if NORMALIZE
    nq *= rsqrtf(qq + 1e-6f); nk = rsqrtf(kk + 1e-6f);
#endif
    const float dot = qk * nq * nk;
    FP rowin[at + t + T * i] = make_float2(kv[i] * nk, decay[i]);
    float ak[C], aq[C]; UNROLL FC ak[c] = aq[c] = 0.f;
    EACH_GROUP(m, from, to,
        ReadRows<W> f; f.kq = kq; UNROLL FC f.k[c] = f.q[c] = 0.f;
        scan<W>(s, p0, slot, lo, hi, pos, f);
        float col[C];
#if EAGER
        halves(scales[G], col);
#else
        ld_half(page + m.col[G] + 2 * j, col);
#endif
        UNROLL FC { ak[c] = fmaf(col[c], f.k[c], ak[c]); aq[c] = fmaf(col[c], f.q[c], aq[c]); }
    )
    for (int p = warp; p < m.np; p += NW) {
        float x[C];
#if EAGER
        if (p == warp) halves(pivot, x); else
#endif
        ld_half(page + m.piv + 256 * p + 2 * j, x);
        const float2 a = kq[total + p];
        UNROLL FC { ak[c] = fmaf(x[c], a.x, ak[c]); aq[c] = fmaf(x[c], a.y, aq[c]); }
    }
    if (NW > 1) {
        st_float(acc[warp][0] + j, ak); st_float(acc[warp][1] + j, aq);
        __syncthreads();
        if (warp) return;
        UNROLL for (int w = 1; w < NW; ++w) { float x[C], y[C]; ld_float(acc[w][0] + j, x); ld_float(acc[w][1] + j, y); UNROLL FC { ak[c] += x[c]; aq[c] += y[c]; } }
    }
#if !EAGER
    V_T value[C]; UNROLL FC value[c] = vp[c];
#endif
    UNROLL FC {
        const float d = beta * (f32(value[c]) - nk * ak[c]);
        Delta[at + j + c] = d; put(Out + at + j + c, fmaf(dot, d, nq * aq[c]));
    }
}
#endif

// ---- background ---------------------------------------------------------------------------------------------------
// Working value of row p, column j, in units of the old column scale: y = get()*x + (z*e_j + y); w holds the fit weight.
template <int W> struct Values {
    const float4 *co; float e[C];
    INL void flush(int rows) {}
    template <class U> INL float at(const U &u, const float4 &a, int i, int c) const { return fmaf(u.get(i, c), a.x, fmaf(a.z, e[c], a.y)); }
};
template <int W> struct RowSums : Values<W> {
    float *part; float col[C];
    template <class U> INL void unit(const U &u, int p, int m) {
        float v[4];
        ROWS { v[i] = 0.f; const float4 a = this->co[p + i]; UNROLL FC v[i] = fmaf(fabsf(this->at(u, a, i, c)), col[c], v[i]); }
        // Reduce-scatter: halve the rows held per lane at each exchange, then finish the eight lanes that share a row.
        const int lane = threadIdx.x & 31; const bool hi = lane & 16, up = lane & 8;
        v[0] = (hi ? v[2] : v[0]) + __shfl_xor_sync(~0u, hi ? v[0] : v[2], 16);
        v[1] = (hi ? v[3] : v[1]) + __shfl_xor_sync(~0u, hi ? v[1] : v[3], 16);
        v[0] = (up ? v[1] : v[0]) + __shfl_xor_sync(~0u, up ? v[0] : v[1], 8);
        UNROLL for (int d = 4; d; d >>= 1) v[0] += __shfl_xor_sync(~0u, v[0], d);
        if ((lane & 7) == 0) part[p + (lane >> 4) * 2 + ((lane >> 3) & 1)] = v[0];
    }
};
template <int W> struct AbsMax : Values<W> {
    float mx[C];
    template <class U> INL void unit(const U &u, int p, int m) {
        ROWS { const float4 a = this->co[p + i]; UNROLL FC mx[c] = fmaxf(mx[c], fabsf(this->at(u, a, i, c))); }
    }
};
#define MAGIC 12582912.f
// round(y*s) for s = old/start column scale, clamped to +-LIM; s2 = s/(2*LIM). The low mantissa bits hold level + LIM.
template <int W> INL float level(float y, float s2) { return fmaf(__saturatef(fmaf(y, s2, .5f)), 2.f * Width<W>::LIM, MAGIC); }
// Arithmetic replaces compares, selects and masks where it can: those share the integer lanes, half as many as the FMA lanes.
template <int W> struct Fit : Values<W> {
    float s[C], num[C], den[C], sum;  // s: s2 above; for 2 bit 2^22 * old/start, so that the clamped FMA is 1 for |y| >= 2 start and 0 below
    template <class U> INL void unit(const U &u, int p, int m) {
        ROWS {
            const float4 a = this->co[p + i];
            const float w2 = 2.f * a.w;
            sum += a.w;
            UNROLL FC {
                const float y = this->at(u, a, i, c);
                if (W == 2) { const float g = __saturatef(fmaf(fabsf(y), s[c], -8388607.f)); num[c] = fmaf(fmaf(g, w2, a.w), fabsf(y), num[c]); den[c] = fmaf(g, a.w, den[c]); }
                else { const float z = level<W>(y, s[c]) - (MAGIC + Width<W>::LIM), mz = a.w * z; num[c] = fmaf(mz, y, num[c]); den[c] = fmaf(mz, z, den[c]); }
            }
        }
    }
    INL float denominator(int c) const { return W == 2 ? fmaf(8.f, den[c], sum) : den[c]; }
};
template <int W> struct Store : Values<W> {
    float s[C]; Writer &out; u32 o[C];  // s: s2 above; for 2 bit old/now
    INL Store(Writer &w) : out(w) { UNROLL FC o[c] = clean(); }
    // Low bits of level() carry the code; the sum of its constant high bits is taken off in advance.
    INL static u32 clean() { return W == 2 ? 0u : 0u - 0x4b400000u * (1u + (1u << W) + (1u << (2 * W)) + (1u << (3 * W))); }
    template <class U> INL void unit(const U &u, int p, int m) {
        ROWS {
            const float4 a = this->co[p + i];
            UNROLL FC {
                const float y = this->at(u, a, i, c);
                // The two top bits of a float are its sign and |y| >= 2. The first row ends on top.
                if (W == 2) o[c] = __funnelshift_l(__float_as_uint(y * s[c]), o[c], 2);
                else o[c] += __float_as_uint(level<W>(y, s[c])) << (W * i);
            }
        }
        if (W != 2) emit(min(m, 4));
    }
    INL void flush(int rows) { if (W == 2) emit(rows); }
    INL void emit(int rows) {
        if (W == 2) UNROLL FC {  // fields (large, sign) in row order -> code (z+3)/2
            const u32 r = __brev(o[c]) >> (32 - 8 * ((rows + 3) >> 2));
            o[c] = ((~r & 0x55555555u) << 1) | ((r ^ (r >> 1)) & 0x55555555u);
        }
        const int bits = W * rows;
        if (bits < 32) UNROLL FC o[c] &= (1u << bits) - 1u;
        out.push(o, bits);
        UNROLL FC o[c] = clean();
    }
};

INL void old_columns(const u8 *page, int at, const float *d, bool dense, float *old, float *e) {
    if (dense) { UNROLL FC { old[c] = 1.f; e[c] = 0.f; } return; }
    ld_half(page + at, old);
    UNROLL FC { if (old[c] == 0.f) old[c] = 1.f; e[c] = d[c] * fast_rcp(old[c]); }
}
// Statistics of (warp r, group g) go to slot r+g: runs of rows are contiguous and groups are ordered, so no two pairs met
// in one head share a slot.
#if NW == 1
struct Shared { float4 co[SLOTS]; float a[2][128]; };  // a: row sums
#else
struct Shared {
    float4 co[SLOTS];
    float a[NW + 3][128], b[NW + 3][128];  // a: row sums, then column maxima, numerators and finally trailing words
    float col[4][128];                      // start scale, then fitted scale
};
#endif
template <int W> INL float ratio(float old, float now, float two) { return old * fast_rcp(now) * (W == 2 ? two : .5f / Width<W>::LIM); }

// Row scales, column fit and code stores of one head. `sh.co` holds the coefficients of the updated state in units of the old scales.
template <bool DENSE, class Src> INL void fit_head(const Src &src, const Stream &s, u8 *page, const Meta &m, const u32 *rows, const float *impact, Shared &sh, const float *d, int j) {
    const int t = threadIdx.x, warp = t >> 5, total = integer_slots(m), from = first_slot(warp, total), to = first_slot(warp + 1, total);
    EACH_GROUP(m, from, to,
        RowSums<W> f; f.co = sh.co; f.part = (float *)sh.a;
        old_columns(page, m.col[G] + 2 * j, d, DENSE, f.col, f.e);
        scan<W>(src, p0, slot, lo, hi, pos, f);
    )
    __syncthreads();
    for (int p = t; p < integer_rows(m); p += T) {
        const Row at(rows[p]);
        const float w = impact[p], mean = fmaxf(((float *)sh.a)[at.slot] * (1.f / 128.f), 1e-20f);
        const float r = fp16_scale(at.W == 2 ? mean : sqrtf(mean / w)), ri = fast_rcp(r), wr = w * r;
        ((fp16 *)(page + m.rows))[p].x = to_half(r);
        const float4 o = sh.co[at.slot];
        sh.co[at.slot] = make_float4(o.x * ri, o.y * ri, o.z * ri, wr * wr);
    }
    __syncthreads();
#if NW == 1  // the lanes already hold whole columns: finish one group after the other in registers
    Writer out(s, 0);
    EACH_GROUP(m, from, to,
        float old[C]; float e[C]; float now[C];
        old_columns(page, m.col[G] + 2 * j, d, DENSE, old, e);
        { AbsMax<W> f; f.co = sh.co; UNROLL FC { f.e[c] = e[c]; f.mx[c] = 0.f; }
          scan<W>(src, p0, slot, lo, hi, pos, f);
          UNROLL FC now[c] = fp16_scale(f.mx[c] * old[c] * (1.f / Width<W>::LIM)); }
        { Fit<W> f; f.co = sh.co; f.sum = 0.f; UNROLL FC { f.e[c] = e[c]; f.num[c] = f.den[c] = 0.f; f.s[c] = ratio<W>(old[c], now[c], 4194304.f); }
          scan<W>(src, p0, slot, lo, hi, pos, f);
          UNROLL FC { const float den = f.denominator(c); if (den > 0.f) now[c] = fp16_scale(old[c] * f.num[c] * fast_rcp(den)); } }
        { Store<W> f(out); f.co = sh.co; UNROLL FC { f.e[c] = e[c]; f.s[c] = ratio<W>(old[c], now[c], 1.f); }
          scan<W>(src, p0, slot, lo, hi, pos, f); }
        st_half(page + m.col[G] + 2 * j, now);
    )
    UNROLL for (int b = 0; b < 4; ++b) if (b < s.nb) UNROLL FC s.tail[128 * b + c] = (u8)(out.acc[c] >> (8 * b));
#else
    EACH_GROUP(m, from, to,
        AbsMax<W> f; float old[C]; f.co = sh.co; UNROLL FC f.mx[c] = 0.f;
        old_columns(page, m.col[G] + 2 * j, d, DENSE, old, f.e);
        scan<W>(src, p0, slot, lo, hi, pos, f);
        UNROLL FC f.mx[c] *= old[c] * (1.f / Width<W>::LIM);
        st_float(sh.a[warp + G] + j, f.mx);
    )
    __syncthreads();
    UNROLL for (int g = 0; g < 4; ++g) if (g % NW == warp && m.n[g]) {
        float x[C]; UNROLL FC x[c] = 0.f;
        UNROLL for (int r = 0; r < NW; ++r) if (visits(m, total, r, g)) { float y[C]; ld_float(sh.a[r + g] + j, y); UNROLL FC x[c] = fmaxf(x[c], y[c]); }
        UNROLL FC x[c] = fp16_scale(x[c]);
        st_float(sh.col[g] + j, x);
    }
    __syncthreads();
    EACH_GROUP(m, from, to,
        Fit<W> f; float old[C]; float start[C]; f.co = sh.co; f.sum = 0.f;
        old_columns(page, m.col[G] + 2 * j, d, DENSE, old, f.e); ld_float(sh.col[G] + j, start);
        UNROLL FC { f.num[c] = f.den[c] = 0.f; f.s[c] = ratio<W>(old[c], start[c], 4194304.f); }
        scan<W>(src, p0, slot, lo, hi, pos, f);
        UNROLL FC { f.num[c] *= old[c]; f.den[c] = f.denominator(c); }
        st_float(sh.a[warp + G] + j, f.num); st_float(sh.b[warp + G] + j, f.den);
    )
    __syncthreads();
    UNROLL for (int g = 0; g < 4; ++g) if (g % NW == warp && m.n[g]) {
        float x[C], y[C], z[C]; UNROLL FC x[c] = y[c] = 0.f;
        UNROLL for (int r = 0; r < NW; ++r) if (visits(m, total, r, g)) { ld_float(sh.a[r + g] + j, z); UNROLL FC x[c] += z[c]; ld_float(sh.b[r + g] + j, z); UNROLL FC y[c] += z[c]; }
        ld_float(sh.col[g] + j, z);
        UNROLL FC if (y[c] > 0.f) z[c] = fp16_scale(x[c] * fast_rcp(y[c]));
        st_float(sh.col[g] + j, z);
    }
    __syncthreads();
    Writer out(s, bit_position(m, from));
    EACH_GROUP(m, from, to,
        Store<W> f(out); float old[C]; float now[C]; f.co = sh.co;
        old_columns(page, m.col[G] + 2 * j, d, DENSE, old, f.e); ld_float(sh.col[G] + j, now);
        UNROLL FC f.s[c] = ratio<W>(old[c], now[c], 1.f);
        scan<W>(src, p0, slot, lo, hi, pos, f);
    )
    // Join the words that straddle two or more warps.
    u32 *trail = (u32 *)sh.a;
    st_words(trail + 128 * warp + j, out.acc);
    __syncthreads();
    UNROLL for (int g = 0; g < 4; ++g) if (g % NW == warp && m.n[g]) { float x[C]; ld_float(sh.col[g] + j, x); st_half(page + m.col[g] + 2 * j, x); }
    const bool joins = out.shared >= 0 && out.i > out.shared;
    if (joins || warp == NW - 1) {
        u32 tail[C]; UNROLL FC tail[c] = 0;
        UNROLL for (int r = 0; r < NW; ++r) {
            const int end = bit_position(m, first_slot(r + 1, total));
            u32 x[C]; ld_words(trail + 128 * r + j, x);
            if (joins && r < warp && end >> 5 == out.shared) UNROLL FC out.head[c] |= x[c];
            if (end >> 5 == s.full) UNROLL FC tail[c] |= x[c];
        }
        if (joins) st_words(s.w + 128 * out.shared, out.head);
        if (warp == NW - 1) UNROLL for (int b = 0; b < 4; ++b) if (b < s.nb) UNROLL FC s.tail[128 * b + c] = (u8)(tail[c] >> (8 * b));
    }
#endif
}

#if KERNEL == 1
extern "C" __global__ void kda_writeback(u8 *__restrict__ pages, i64 page_bytes, int H, const Meta *__restrict__ metas, const float *__restrict__ impact,
        const u32 *__restrict__ table, const i64 *__restrict__ slots, const float2 *__restrict__ rowin, const float *__restrict__ Delta) {
    __shared__ Shared sh;
    const int t = threadIdx.x, warp = t >> 5, h = blockIdx.x % H, b = blockIdx.x / H, j = (t & 31) * C;
    const i64 slot = slots[b];
    if (slot <= 0) return;
    const Meta m = metas[h];
    u8 *page = pages + slot * page_bytes;
    const i64 at = ((i64)b * H + h) * 128;
    for (int i = t; i < SLOTS; i += T) sh.co[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    for (int p = t; p < K; p += T) {
        const Row r(table[h * 128 + p]);
        const float2 a = rowin[at + p];
        const float x = a.y * step_of(r), off = r.W == 2 ? 1.5f : (float)((1 << (r.W - 1)) - 1), k = amp(r.W, r.i);
        sh.co[r.slot] = r.W != 16 ? make_float4(k * x, -(k + off) * x, a.x, 0.f) : make_float4(a.y, 0.f, a.x, 0.f);
    }
    __syncthreads();
    float d[C]; ld_float(Delta + at + j, d);
    for (int p = warp; p < m.np; p += NW) {
        float x[C]; u8 *q = page + m.piv + 256 * p + 2 * j; ld_half(q, x);
        const float4 a = sh.co[integer_slots(m) + p];
        UNROLL FC x[c] = fmaf(x[c], a.x, a.z * d[c]);
        st_half(q, x);
    }
    if (m.bits == 0) return;
    const Stream s(page, m, j);
    fit_head<false>(s, s, page, m, table + h * K, impact + h * K, sh, d, j);
}
#endif

// ---- dense state ---------------------------------------------------------------------------------------------------
#if KERNEL == 2
extern "C" __global__ void kda_encode(u8 *__restrict__ pages, i64 page_bytes, int H, const Meta *__restrict__ metas, const float *__restrict__ impact,
        const u32 *__restrict__ table, const S_T *__restrict__ slots, const float *__restrict__ State) {
    __shared__ Shared sh;
    const int t = threadIdx.x, warp = t >> 5, h = blockIdx.x % H, b = blockIdx.x / H, j = (t & 31) * C;
    const i64 slot = slots[b];
    if (slot <= 0) return;
    const Meta m = metas[h];
    u8 *page = pages + slot * page_bytes;
    const Dense src = {State + ((i64)b * H + h) * (K * 128), table + h * 128, j};
    for (int i = t; i < SLOTS; i += T) sh.co[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    for (int p = t; p < K; p += T) sh.co[Row(src.rows[p]).slot] = make_float4(1.f, 0.f, 0.f, 0.f);
    __syncthreads();
    for (int p = warp; p < m.np; p += NW) {
        float x[C]; ld_float(src.st + 128 * Row(src.rows[integer_rows(m) + p]).key + j, x);
        st_half(page + m.piv + 256 * p + 2 * j, x);
    }
    if (m.bits == 0) return;
    float d[C]; UNROLL FC d[c] = 0.f;
    fit_head<true>(src, Stream(page, m, j, false), page, m, table + h * K, impact + h * K, sh, d, j);
}
#endif

template <int W> struct Expand {
    float *st; const u32 *table; const fp16 *rows; float col[C]; int j, shift;  // shift: slot -> stored row
    INL void flush(int rows) {}
    template <class U> INL void unit(const U &u, int slot, int m) {
        ROWS if (i < m) {
            const int p = slot + shift + i;
            const float r = f32(rows[p]) * (W == 2 ? 2.f : 1.f);
            float *o = st + 128 * Row(table[p]).key + j;
            UNROLL FC o[c] = ((u.get(i, c) - 1.f) * amp(W, i) - code_off<W>()) * r * col[c];
        }
    }
};
#if KERNEL == 3
extern "C" __global__ void kda_decode(const u8 *__restrict__ pages, i64 page_bytes, int H, const Meta *__restrict__ metas,
        const u32 *__restrict__ table, const S_T *__restrict__ slots, float *__restrict__ State) {
    const int t = threadIdx.x, h = blockIdx.x % H, b = blockIdx.x / H, j = t * C;
    const i64 slot = slots[b];
    float *st = State + ((i64)b * H + h) * (K * 128);
    if (slot <= 0) { for (int i = 0; i < K; ++i) UNROLL FC st[128 * i + j + c] = 0.f; return; }
    const Meta m = metas[h];
    u8 *page = (u8 *)pages + slot * page_bytes;
    const u32 *rows = table + h * 128;
    const Stream s(page, m, j);
    EACH_GROUP(m, 0, integer_slots(m),
        Expand<W> f; f.st = st; f.table = rows; f.rows = (const fp16 *)(page + m.rows); f.j = j; f.shift = p0 - slot;
        ld_half(page + m.col[G] + 2 * j, f.col);
        scan<W>(s, p0, slot, lo, hi, pos, f);
    )
    for (int p = 0; p < m.np; ++p) {
        float x[C]; ld_half(page + m.piv + 256 * p + 2 * j, x);
        UNROLL FC st[128 * Row(rows[integer_rows(m) + p]).key + j + c] = x[c];
    }
}
#endif
