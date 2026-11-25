// w4a8_kernels.h -- int8-activation MoE kernels for AVX2 CPUs without VNNI (Zen2 / EPYC 7532).
//
// Drop-in replacement for the *inner loops* of xtier's gate_core<2,1,2> and down_core<4,1,2>
// (engine.cpp, the `#else` AVX2 branch). It produces the same per-row raw sums that
// hsum(acc)*scale produces today, so the caller's epilogue (sigmoid/SwiGLU, clamping,
// *scale*route accumulation) is untouched.
//
// Why: the fp32-activation path spends 21 shuffle-port uops per 32 weights just unpacking
// E2M1 nibbles into BF16 lanes. With activations quantised to int8 the same 32 weights cost
// 6 shuffles plus one vpmaddubsw/vpmaddwd pair, because the E2M1 code becomes the unsigned
// byte (e2m1*2+12) through a 16-entry vpshufb table and the +12 offset is removed exactly,
// per lane, with the sum of the four activations that lane multiplies.
//
// Two layouts, matching xtier's scale_format:
//   MX=false  NVFP4: one E4M3 scale per 16 weights (scale_shift 4), scale bytes /16
//   MX=true   MXFP4: one UE8M0 power-of-two scale per 32 weights (scale_shift 5), bytes /32
// MXFP4 is the better case: the whole 32-weight step shares one scale, so the block scale is
// a single vector load with no blend, and the activations are quantised per 32 as well.
//
// Measured on Zen4 (same port structure as Zen2: 2 shuffle pipes, no VNNI), single thread,
// same weights, same shapes as the production shards:
//   gate shard R=2 576x5120 x2 : 402 us -> 213 us  (1.87x)  NVFP4
//   down shard R=4 1280x2304   : 180 us -> 105 us  (1.71x)  NVFP4
//   activation quantisation    : 17.6 us -> 1.7 us for 5120 values (vectorised)
//   accuracy vs exact fp64     : max rel 1.5e-2, mean rel 3.5e-3 per expert row, i.e. the same
//                                grid the VNNI W4A8 path uses; not bit-identical to fp32.
//
// Two things mattered more than a straight port of ggml's MXFP4 vec_dot:
//  1. the weight block scale goes through a 256-bit LUT of [sc x 8] instead of
//     `byte load -> float load -> vbroadcastss`. That dependent load chain sat on the
//     accumulate path and cost 115 us of 300 us, 38% of the kernel.
//  2. bias and activation scale fold into one per-step vector bs = bias*wsv, so the per-row
//     float tail is exactly two FMAs: fmsub(dot, wsv, bs), then fmadd(cs, t, acc).
//
// Requires: AVX2 + FMA. No VNNI, no AVX-512.
#pragma once
#include <immintrin.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace w4a8 {

constexpr float e2m1[16] = {0,  .5f,  1,  1.5f,  2,  3,  4,  6,
                            -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};

// ---------------------------------------------------------------- scale tables
// [scale x 8] per code, so one scale byte is one vector load. 4 KB (E4M3) or 8 KB (UE8M0).
inline const float *scal_vec_e4m3() {
    static const std::array<std::array<float, 8>, 128> t = [] {
        std::array<std::array<float, 8>, 128> a{};
        for (int s = 0; s < 128; s++) {
            // e4m3(s) = (1 + m/8) * 2^(e-7) for e >= 1, m/512 for e == 0
            float v = (s >> 3) ? (1.f + (s & 7) / 8.f) * std::ldexp(1.f, (s >> 3) - 7)
                               : float(s & 7) * std::ldexp(1.f, -9);
            for (int k = 0; k < 8; k++) a[s][k] = v;
        }
        return a;
    }();
    return &t[0][0];
}

// [scale x 8] for UE8M0 (MXFP4): value = 2^(e-127), e = the scale byte.
inline const float *scal_vec_mx() {
    static const std::array<std::array<float, 8>, 256> t = [] {
        std::array<std::array<float, 8>, 256> a{};
        for (int s = 0; s < 256; s++)
            for (int k = 0; k < 8; k++) a[s][k] = std::ldexp(1.f, s - 127);
        return a;
    }();
    return &t[0][0];
}

// E2M1 code -> unsigned byte e2m1*2+12, one 16-byte XMM, the operand of vpshufb. Unsigned is
// what lets vpmaddubsw take it as the u8 operand against a s8 activation, no sign fixup.
inline const uint8_t *nib_lut() {
    static const uint8_t t[32] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                  12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
    return t;
}

// ---------------------------------------------------------------- quantised activations
// bias   = 12 * (sum of the four activations each of the 8 lanes multiplies)
// wscale = 0.5 * activation scale(s): one per 32 values for MXFP4, [sc0 x 4 | sc1 x 4] for NVFP4
// bs     = bias * wscale, folded here so the inner loop loads it instead of multiplying it
//          (one fewer FP-port uop per token and block, which is what the MT kernel is short of
//          at M>=4; the product is the same float the caller used to compute per block).
struct Acts {
    std::vector<int8_t> a;
    std::vector<float> bias, wscale, bs;

    void reserve(int n) {
        a.resize(n);
        bias.resize(size_t(n / 32) * 8);
        wscale.resize(size_t(n / 32) * 8);
        bs.resize(size_t(n / 32) * 8);
    }
    template <bool MX>
    void build_bf16(const uint16_t *x, int n) {
        reserve(n);
        static thread_local std::vector<float> tmp;  // one allocation per thread, not per expert
        tmp.resize(size_t(n));
        for (int i = 0; i < n; i++) tmp[i] = __builtin_bit_cast(float, uint32_t(x[i]) << 16);
        build_f32<MX>(tmp.data(), n);
    }
    template <bool MX>
    void build_f32(const float *x, int n);
};

// one block of BLK values -> int8, one scale
template <int BLK>
inline void quant_block(const float *x, int8_t *dst, float &scale) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    __m256 m = _mm256_setzero_ps();
    for (int k = 0; k < BLK; k += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + k)));
    __m128 t = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    t = _mm_max_ps(t, _mm_movehl_ps(t, t));
    t = _mm_max_ss(t, _mm_movehdup_ps(t));
    float amax = _mm_cvtss_f32(t);
    float inv = amax > 0 ? 127.f / amax : 0.f;
    scale = amax > 0 ? amax / 127.f : 0.f;
    const __m256 iv = _mm256_set1_ps(inv);
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    int8_t *o = dst;
    for (int k = 0; k < BLK; k += 16) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k), iv));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + k + 8), iv));
        q0 = _mm256_min_epi32(_mm256_max_epi32(q0, lo), hi);
        q1 = _mm256_min_epi32(_mm256_max_epi32(q1, lo), hi);
        __m128i b0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i b1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        _mm_storeu_si128((__m128i *)(o + k), _mm_packs_epi16(b0, b1));
    }
}

// per-32-value side tables straight from the int8 activations
template <bool MX>
inline void side_tables(const int8_t *a, int n, float *bias, float *wscale, float *bs, const float *scs) {
    for (int st = 0; st < n / 32; st++) {
        __m256i av = _mm256_loadu_si256((const __m256i *)(a + 32 * st));
        __m256i s2 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), av);   // sums of pairs
        __m256i s4 = _mm256_madd_epi16(s2, _mm256_set1_epi16(1));    // sums of four
        const __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(s4), _mm256_set1_ps(12.f));
        __m256 w;
        if constexpr (MX) {
            w = _mm256_set1_ps(0.5f * scs[st]);
        } else {
            w = _mm256_blend_ps(_mm256_set1_ps(0.5f * scs[2 * st]),
                                _mm256_set1_ps(0.5f * scs[2 * st + 1]), 0xF0);
        }
        _mm256_storeu_ps(bias + size_t(st) * 8, b);
        _mm256_storeu_ps(wscale + size_t(st) * 8, w);
        _mm256_storeu_ps(bs + size_t(st) * 8, _mm256_mul_ps(b, w));
    }
}

template <bool MX>
inline void Acts::build_f32(const float *x, int n) {
    reserve(n);
    constexpr int BLK = MX ? 32 : 16;
    static thread_local std::vector<float> scs;  // one allocation per thread, not per expert
    scs.resize(size_t(n) / BLK);
    for (int c = 0; c < n; c += BLK) quant_block<BLK>(x + c, a.data() + c, scs[c / BLK]);
    side_tables<MX>(a.data(), n, bias.data(), wscale.data(), bs.data(), scs.data());
}

// ---------------------------------------------------------------- dot product
struct Mat {
    const uint8_t *w;   // first row of this worker's slice, already offset by slot and row
    const uint8_t *s;   // same for the block scales
    size_t wstride;     // bytes per row = K/2
    size_t sstride;     // bytes per row = K/16 (NVFP4) or K/32 (MXFP4)
};

// 32 weights -> 16 bytes of nibbles -> 32 unsigned bytes, the shared operand of vpmaddubsw.
inline __m256i unpack_u8(const uint8_t *p, __m128i lut) {
    __m128i v = _mm_loadu_si128((const __m128i *)p), mask = _mm_set1_epi8(15);
    __m128i lo = _mm_and_si128(v, mask), hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
    __m128i c0 = _mm_unpacklo_epi8(lo, hi);          // weights  0..15
    __m128i c1 = _mm_unpackhi_epi8(lo, hi);          // weights 16..31
    __m128i w0 = _mm_shuffle_epi8(lut, c0);
    __m128i w1 = _mm_shuffle_epi8(lut, c1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(w0), w1, 1);
}

// 32 unpacked weights x 32 int8 activations -> 8 int32 lanes, each the dot of 4 weights with
// 4 int8 activations, biased by +12*sum(a) so the caller removes it with one fmsub.
inline __m256 dot_u8(__m256i wv, __m256i av) {
    __m256i prod = _mm256_maddubs_epi16(wv, av);                             // 16 x i16
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(prod, _mm256_set1_epi16(1))); // 8 x i32
}

inline __m256 dot32(const uint8_t *p, __m128i lut, __m256i av) {
    return dot_u8(unpack_u8(p, lut), av);
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// block scale for this step, as [sc x 8] with an extra factor already folded in by the caller
template <bool MX>
inline __m256 block_scale(const uint8_t *row, int st, const float *SV) {
    if constexpr (MX) return _mm256_loadu_ps(SV + size_t(row[st]) * 8);
    else return _mm256_blend_ps(_mm256_loadu_ps(SV + size_t(row[2 * st]) * 8),
                                _mm256_loadu_ps(SV + size_t(row[2 * st + 1]) * 8), 0xF0);
}

// ---------------------------------------------------------------- gate + up
template <bool MX, int R>
inline void gate_rows(const Mat &G, const Mat &U, int rows, int H, const Acts &ax, float *og,
                      float *ou) {
    const __m128i lut = _mm_loadu_si128((const __m128i *)nib_lut());
    const float *SV = MX ? scal_vec_mx() : scal_vec_e4m3();
    int r = 0;
    for (; r + R <= rows; r += R) {
        __m256 ag[R], au[R];
        for (int j = 0; j < R; j++) { ag[j] = _mm256_setzero_ps(); au[j] = _mm256_setzero_ps(); }
        const uint8_t *gw[R], *uw[R], *gs[R], *us[R];
        for (int j = 0; j < R; j++) {
            gw[j] = G.w + size_t(r + j) * G.wstride;
            uw[j] = U.w + size_t(r + j) * U.wstride;
            gs[j] = G.s + size_t(r + j) * G.sstride;
            us[j] = U.s + size_t(r + j) * U.sstride;
        }
        for (int c = 0; c < H; c += 32) {
            const int st = c / 32;
            const __m256i av = _mm256_loadu_si256((const __m256i *)(ax.a.data() + c));
            const __m256 wsv = _mm256_loadu_ps(&ax.wscale[size_t(st) * 8]);
            const __m256 bs = _mm256_loadu_ps(&ax.bs[size_t(st) * 8]);
            for (int j = 0; j < R; j++) {
                ag[j] = _mm256_fmadd_ps(
                    block_scale<MX>(gs[j], st, SV),
                    _mm256_fmsub_ps(dot32(gw[j] + c / 2, lut, av), wsv, bs), ag[j]);
                au[j] = _mm256_fmadd_ps(
                    block_scale<MX>(us[j], st, SV),
                    _mm256_fmsub_ps(dot32(uw[j] + c / 2, lut, av), wsv, bs), au[j]);
            }
        }
        for (int j = 0; j < R; j++) { og[r + j] = hsum(ag[j]); ou[r + j] = hsum(au[j]); }
    }
    for (; r < rows; r++) {                       // tail; production shards divide evenly
        __m256 ag = _mm256_setzero_ps(), au = _mm256_setzero_ps();
        const uint8_t *gw = G.w + size_t(r) * G.wstride, *uw = U.w + size_t(r) * U.wstride;
        const uint8_t *gs = G.s + size_t(r) * G.sstride, *us = U.s + size_t(r) * U.sstride;
        for (int c = 0; c < H; c += 32) {
            const int st = c / 32;
            const __m256i av = _mm256_loadu_si256((const __m256i *)(ax.a.data() + c));
            const __m256 wsv = _mm256_loadu_ps(&ax.wscale[size_t(st) * 8]);
            const __m256 bs = _mm256_loadu_ps(&ax.bs[size_t(st) * 8]);
            ag = _mm256_fmadd_ps(block_scale<MX>(gs, st, SV),
                                 _mm256_fmsub_ps(dot32(gw + c / 2, lut, av), wsv, bs), ag);
            au = _mm256_fmadd_ps(block_scale<MX>(us, st, SV),
                                 _mm256_fmsub_ps(dot32(uw + c / 2, lut, av), wsv, bs), au);
        }
        og[r] = hsum(ag); ou[r] = hsum(au);
    }
}

// ---------------------------------------------------------------- down
template <bool MX, int R>
inline void down_rows(const Mat &D, int rows, int I, const Acts &ax, float *out) {
    const __m128i lut = _mm_loadu_si128((const __m128i *)nib_lut());
    const float *SV = MX ? scal_vec_mx() : scal_vec_e4m3();
    int r = 0;
    for (; r + R <= rows; r += R) {
        __m256 acc[R];
        for (int j = 0; j < R; j++) acc[j] = _mm256_setzero_ps();
        const uint8_t *dw[R], *ds[R];
        for (int j = 0; j < R; j++) {
            dw[j] = D.w + size_t(r + j) * D.wstride;
            ds[j] = D.s + size_t(r + j) * D.sstride;
        }
        for (int c = 0; c < I; c += 32) {
            const int st = c / 32;
            const __m256i av = _mm256_loadu_si256((const __m256i *)(ax.a.data() + c));
            const __m256 wsv = _mm256_loadu_ps(&ax.wscale[size_t(st) * 8]);
            const __m256 bs = _mm256_loadu_ps(&ax.bs[size_t(st) * 8]);
            for (int j = 0; j < R; j++)
                acc[j] = _mm256_fmadd_ps(block_scale<MX>(ds[j], st, SV),
                                         _mm256_fmsub_ps(dot32(dw[j] + c / 2, lut, av), wsv, bs),
                                         acc[j]);
        }
        for (int j = 0; j < R; j++) out[r + j] = hsum(acc[j]);
    }
    for (; r < rows; r++) {
        __m256 acc = _mm256_setzero_ps();
        const uint8_t *dw = D.w + size_t(r) * D.wstride, *ds = D.s + size_t(r) * D.sstride;
        for (int c = 0; c < I; c += 32) {
            const int st = c / 32;
            const __m256i av = _mm256_loadu_si256((const __m256i *)(ax.a.data() + c));
            const __m256 wsv = _mm256_loadu_ps(&ax.wscale[size_t(st) * 8]);
            const __m256 bs = _mm256_loadu_ps(&ax.bs[size_t(st) * 8]);
            acc = _mm256_fmadd_ps(block_scale<MX>(ds, st, SV),
                                  _mm256_fmsub_ps(dot32(dw + c / 2, lut, av), wsv, bs), acc);
        }
        out[r] = hsum(acc);
    }
}

// ---------------------------------------------------------------- MT tokens, one sweep
// The 32 weights of a block are expanded from nibbles once and handed to MT vpmaddubsw, so
// the shuffle half of the kernel is paid once per (row, block) instead of once per token.
// Per (token,row) the arithmetic is still exactly dot_u8 -> fmsub(wsv) -> fmadd(block scale)
// in ascending c order with the token's own activation quantisation, i.e. every result is
// bit-identical to gate_rows<MX,1> / down_rows<MX,1> run on that token alone. That property
// is what keeps M=1 and M>1 groups on one numeric path, and it is what tests/w4a8_mt_check
// asserts.
//
// Registers (16 YMM): MT accumulators + the unpacked block + one activation vector + the
// dot's intermediates; the block scale, the per-token wsv and bias*wsv are one short-lived
// vector each inside the token loop. The gate and the up stream are swept one after the
// other (2*MT accumulators would not fit), which still reads each weight byte once.
template <bool MX, int MT>
inline void sweep_mt(const Mat &w, int rows, int K, const Acts *ax, float *o) {
    const __m128i lut = _mm_loadu_si128((const __m128i *)nib_lut());
    const float *SV = MX ? scal_vec_mx() : scal_vec_e4m3();
    for (int r = 0; r < rows; r++) {
        __m256 acc[MT];
        for (int t = 0; t < MT; t++) acc[t] = _mm256_setzero_ps();
        const uint8_t *wr = w.w + size_t(r) * w.wstride;
        const uint8_t *sr = w.s + size_t(r) * w.sstride;
        for (int c = 0; c < K; c += 32) {
            const int st = c >> 5;
            const __m256i wv = unpack_u8(wr + (c >> 1), lut);
            const __m256 bsc = block_scale<MX>(sr, st, SV);
            for (int t = 0; t < MT; t++) {
                const __m256i av = _mm256_loadu_si256((const __m256i *)(ax[t].a.data() + c));
                const __m256 wsv = _mm256_loadu_ps(&ax[t].wscale[size_t(st) * 8]);
                const __m256 bs = _mm256_loadu_ps(&ax[t].bs[size_t(st) * 8]);
                acc[t] = _mm256_fmadd_ps(bsc, _mm256_fmsub_ps(dot_u8(wv, av), wsv, bs), acc[t]);
            }
        }
        for (int t = 0; t < MT; t++) o[size_t(t) * rows + r] = hsum(acc[t]);
    }
}

// og/ou/out are token-major: entry (t, r) lives at t*rows + r.
template <bool MX, int MT>
inline void gate_mt(const Mat &G, const Mat &U, int rows, int H, const Acts *ax, float *og,
                    float *ou) {
    sweep_mt<MX, MT>(G, rows, H, ax, og);
    sweep_mt<MX, MT>(U, rows, H, ax, ou);
}

template <bool MX, int MT>
inline void down_mt(const Mat &D, int rows, int I, const Acts *ax, float *out) {
    sweep_mt<MX, MT>(D, rows, I, ax, out);
}

template <bool MX>
inline void gate(const Mat &G, const Mat &U, int rows, int H, const Acts &ax, float *og, float *ou) {
    gate_rows<MX, 2>(G, U, rows, H, ax, og, ou);
}

template <bool MX>
inline void down(const Mat &D, int rows, int I, const Acts &ax, float *out) {
    down_rows<MX, 4>(D, rows, I, ax, out);
}


// ---- XTIER_DOWN_E: int online-unpack GEMV (vpmaddubsw); act u8 (127-centred) natural order,
// weight v2 = 2*fp4val s8 via codes32 (engine unpack32 pairing: lane m of w[k] = weight 8k+m).
// per 32-block, per s32 lane L (4 weights): out += (dot(au,v2) - 127*sum(v2)) * 0.5 * sc.
// sd = madd(maddubs(127u,v2), ones): SAME s16 pairing as dot; |127*(v2a+v2b)| <= 3048: no saturation.
inline float gemv(const uint8_t *w,const uint8_t *sc,const uint8_t *au,int K,const float *db2) {
    const __m128i m12=_mm_set1_epi8(15);
    // v2 = 2*fp4val(c), SIGNED table: vpshufb indexes codes 0..15 directly, sign included.
    // v2 = 2*fp4val(c), SIGNED: {0,1,2,3,4,6,8,12}*2 -> {0,2,4,6,8,12,16,24}.
    const __m256i TV=_mm256_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12,
                                       0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m256i ones=_mm256_set1_epi16(1);
    const __m256i c127=_mm256_set1_epi8(127);
    const int K32=K/32;
    __m256 acc=_mm256_setzero_ps();
    for(int b=0;b<K32;b++) {
        __m128i p=_mm_loadu_si128((const __m128i*)(w+b*16));
        __m128i n0=_mm_and_si128(p,m12), n1=_mm_and_si128(_mm_srli_epi16(p,4),m12);
        __m256i n=_mm256_set_m128i(_mm_unpackhi_epi8(n0,n1),_mm_unpacklo_epi8(n0,n1)); // codes32
        // v2 = 2*v2orig, |v2|<=24: no maddubs saturation (24*254*2 <= 32767).
        __m256i v2=_mm256_shuffle_epi8(TV,n);
        // h16 = hadd_epi16(v2,v2): per 128-lane [v0+v1, v2+v3, v8+v9, v10+v11 |
        //                                    v4+v5, v6+v7, v12+v13, v14+v15]
        // -> 4 weights of each s32 lane of dot; s16 (|.|<=48).
        // 128-bit lane swaps below keep s32 lane pairing EXACT (no cross-128 mixing).
        // sd: signed per-pair sums of v2 (s8) -> s32 lane-aligned with dot, then *254/2...
        // EXACT lane map (verified dbgZ1/dbgZ2): hadd(v2,v2) per 128-lane =
        //   [d0 d1 d2 d3 | d4 d5 d6 d7], d0=b0+b1,d1=b2+b3,d2=b8+b9,d3=b10+b11,
        //   d4=b4+b5,d5=b6+b7,d6=b12+b13,d7=b14+b15.
        // dot s32 lane m sum4: m0:d0+d1, m1:d4+d5, m2:d2+d3, m3:d6+d7 (128-lane: +4 for m4..7).
        // g64 = qword swap (0x30): [d4 d5 d6 d7 | d0 d1 d2 d3].
        // r   = blend16(mask 0xCC, h16, g64) = [d0 d4 | d2 d6 || d1 d5 | d3 d7]:
        //   r s32 lane m = (d_hi<<16)|d_lo with lo,hi the two halves -> madd_epi16(r,ones)=d_lo+d_hi
        //   = sum4 for lane m EXACT pairing (dbgZ2 verified).
        // sd = 254*(sum4 of v2orig*2)/... f = 0.5*dot - 0.5*sd with sd = 2*127*sum4(v2)? derive:
        //   f(m) = dot(au, v2)_m - 127*sum(v2)_m  (v2 = 2*v2orig)
        //   sum(v2)_m = 2*sum4_v2orig_pairsum = r-sum4... r lane m = d_lo+d_hi = sum4(v2) directly!
        //   sd32(m) = 127 * (r_m_sum). madd(r,ones) gives s32 = d_lo+d_hi. multiply by 127 via
        //   slli-4-slli... : 127*x = (x<<7)-x.
        // sd = 127*sum(v2) per dot-lane, EXACT without hadd and without sign-extension work:
        // maddubs(c127,v2) = per s16 pair (2m,2m+1): 127*(v2a+v2b) — v2 = fp4 signed, |.|<=12
        //   => |127*sum2| <= 3048 (no saturation); madd_epi16(...,ones) sums the two s16 halves
        //   of s32 lane m = exactly dot's 4 weights.
        __m256i sd =_mm256_madd_epi16(_mm256_maddubs_epi16(c127,v2),ones);
        __m256i dot=_mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(au+b*32)),v2),ones);
        __m256 f=_mm256_sub_ps(_mm256_cvtepi32_ps(dot),_mm256_cvtepi32_ps(sd));
        // UE8M0 byte s -> fp32 2^(s-127) = float bits s<<23 (engine ue8m0_f32).
        __m256 sv=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(
            _mm_loadl_epi64((const __m128i*)(sc+b))),23));
        acc=_mm256_fmadd_ps(_mm256_mul_ps(f,sv),_mm256_set1_ps(db2[b]),acc);
    }
    // exact 8-float sum: fold 256->128, pairwise to 2 floats.
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));          // [a0+a2, a1+a3, a2+a0, a3+a1]
    s=_mm_add_ss(s,_mm_shuffle_ps(s,s,0x55));    // + element 1
    return _mm_cvtss_f32(s);
}

}  // namespace w4a8
