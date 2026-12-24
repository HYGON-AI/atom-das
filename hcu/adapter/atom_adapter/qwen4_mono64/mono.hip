// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// One TP1 verification window. All waves join every grid barrier.
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <cstdint>
#include <cstring>

namespace {
using B = uint16_t;
using I = int8_t;
using Grid = cooperative_groups::grid_group;
constexpr int N = 64, T = 1024, H = 2048, CAP = 16;
#define DEVICE __device__ __forceinline__
DEVICE int tid() { return threadIdx.x; }
DEVICE int bid() { return blockIdx.x; }
DEVICE int lane() { return tid() % 64; }
DEVICE int wave() { return bid() * (T / 64) + tid() / 64; }
DEVICE float fp(B b) { return __uint_as_float(unsigned(b) << 16); }
DEVICE B bf(float x) {
    unsigned u = __float_as_uint(x);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
DEVICE float round_b(float x) { return fp(bf(x)); }
DEVICE float sig(float x) { return 1.f / (1.f + expf(-x)); }
// The permutation order matches the original XOR butterfly.
template <int D, class V> DEVICE V exchange(V v) {
    int b = __builtin_bit_cast(int, v);
    if constexpr (D == 32)
        b = __shfl_xor(b, 32);
    else if constexpr (D == 16 || D == 4)
        b = __builtin_amdgcn_ds_swizzle(b, (D << 10) | 31);
    else
        b = __builtin_amdgcn_mov_dpp(b, D == 8 ? 0x128 : D == 2 ? 0x4e : 0xb1, 15, 15, false);
    return __builtin_bit_cast(V, b);
}
template <int W = 64, class V> DEVICE V sum(V x) {
    static_assert(W == 16 || W == 64);
    if constexpr (W == 64) {
        x += exchange<32>(x);
        x += exchange<16>(x);
    }
    x += exchange<8>(x);
    x += exchange<4>(x);
    x += exchange<2>(x);
    return x + exchange<1>(x);
}
DEVICE float maxwave(float x) {
    x = fmaxf(x, exchange<32>(x));
    x = fmaxf(x, exchange<16>(x));
    x = fmaxf(x, exchange<8>(x));
    x = fmaxf(x, exchange<4>(x));
    x = fmaxf(x, exchange<2>(x));
    return fmaxf(x, exchange<1>(x));
}
struct HC {
    const B *norm, *down, *up;
};
struct Weights {
    HC attn, mlp;
    const I *proj;
    const float *ps;
    const B *out, *router;
    const I *gu;
    const float *gs;
    const I *down;
    const float *ds;
};
struct Delta {
    const B *ba, *taps, *alog, *bias, *norm;
    B *conv;
    float *state;
    B *rk, *ru;
    float *rg;
    const int *slot, *accepted, *pos;
    int64_t slots;
};
struct alignas(16) Work {
    B norm[4][8192], low[4][256], mix[4][H], raw[4][4], h1[4][8192];
    I xq[4][H];
    float xs[4];
    B proj[4][12288], ba[4][64], cv[4][8192], core[4][4096], attn[4][H];
    B logits[4][257];
    int ids[36];
    float prob[36];
    B mid[36][512];
    I mq[36][512];
    float ms[36];
};
static_assert(sizeof(Weights) == 14 * 8 && sizeof(Delta) == 14 * 8);
struct IO {
    const B *input;
    B *output;
    Work *s;
};

// gfx938 MMAC maps lane l to weight row l % 16 and token l / 16.
// Each wave computes 16 x 16. The four result registers are spaced four
// tokens apart. HC down uses them to keep four residual streams separate.
using Acc = float __attribute__((ext_vector_type(4)));
template <int K> DEVICE Acc mmac(const B *w, const B *x) {
    using Vec = short __attribute__((ext_vector_type(4)));
    Acc a = {};
#pragma unroll 4
    for (int i = 0; i < K; i += 32) {
        Vec w2[2], x2[2];
        int off = i + lane() / 16 * 8;
        __builtin_memcpy(w2, w + off, 16);
        __builtin_memcpy(x2, x + off, 16);
        a = __builtin_hcu_mmac_f32_16x16x16_bf16(w2[0], x2[0], a);
        a = __builtin_hcu_mmac_f32_16x16x16_bf16(w2[1], x2[1], a);
    }
    return a;
}
DEVICE I quantize(float x, float scale) {
    return int(fminf(127.f, fmaxf(-127.f, rintf(x / scale))));
}
template <int K, int L = 64> DEVICE int dot(const I *x, const I *w) {
    int a = 0;
#pragma unroll
    for (int block = 0; block < K / (16 * L); block++) {
        int j = (block * L + lane() % L) * 16;
        int v[4], t[4];
        __builtin_memcpy(v, x + j, 16);
        __builtin_memcpy(t, w + j, 16);
#pragma unroll
        for (int k = 0; k < 4; k++)
            a = __builtin_amdgcn_sdot4(v[k], t[k], a, false);
    }
    return sum<L>(a);
}
// One CTA owns 16 columns of a four-row BF16 projection.
DEVICE void rows4(const B *x, const B *wt, B *dst, int n) {
    __shared__ float partials[16][64];
    if (bid() * 16 >= n)
        return;
    int slice = tid() / 64, row = lane() / 16, col = bid() * 16 + lane() % 16;
    // Pad the last router tile by replicating its only live column.
    Acc a = mmac<128>(wt + min(n - 1, col) * H + slice * 128, x + lane() % 4 * H + slice * 128);
    partials[slice][lane()] = a[0];
    __syncthreads();
    if (!slice && col < n) {
        float y = 0;
#pragma unroll
        for (int i = 0; i < 16; i++)
            y += partials[i][lane()];
        dst[row * n + col] = bf(y);
    }
}
DEVICE void mix(Grid g, HC w, const B *h, Work &s) {
    // RMSNorm and activation quantization share the wave partials.
    __shared__ float part[16];
    if (bid() < 16) {
        // One CTA per (token, residual stream), two elements per lane.
        int off = bid() * H + tid();
        float x = fp(h[off]), y = fp(h[off + T]);
        float a = sum(x * x + y * y);
        if (!lane())
            part[tid() / 64] = a;
        __syncthreads();
        float inv = rsqrtf(sum(lane() < 16 ? part[lane()] : 0.f) / H + 1.e-6f);
        int i = off % 8192;
        s.norm[bid() / 4][i] = bf(x * inv * (1 + fp(w.norm[i])));
        s.norm[bid() / 4][i + T] = bf(y * inv * (1 + fp(w.norm[i + T])));
    }
    g.sync();
    // Each wave forms four HC streams by four outputs, and each
    // lane keeps the matching stream from a 16x16 matrix product.
    __shared__ float partial[8][128];
    if (bid() < 33) {
        int slice = tid() / 128, t = tid() % 128, row = lane() / 16;
        int col = bid() * 8 + (t / 64) * 4 + lane() % 4;
        int stream = lane() / 4 % 4;
        int off = stream * H + slice * 256;
        Acc a = Acc{};
        if (col < 260)
            a = mmac<256>(w.down + col * 8192 + off, s.norm[lane() % 4] + off);
        partial[slice][t] = a[stream];
        __syncthreads();
        if (slice == 0) {
            float y = 0;
#pragma unroll
            for (int j = 0; j < 8; j++)
                y += partial[j][t];
            float v = y + exchange<4>(y);
            v += exchange<8>(v);
            if (!stream) {
                if (col < 256) {
                    v = round_b(v) * .25f;
                    s.low[row][col] = bf(v * sig(v));
                } else if (col < 260)
                    s.raw[row][col - 256] = bf(v);
            }
        }
    }
    g.sync();
    if (wave() < H / 4) {
        int c = wave() * 4 + lane() % 4;
        int r = lane() / 16;
        int col = c + (lane() / 4 % 4) * H;
        Acc a = mmac<256>(w.up + col * 256, s.low[lane() % 4]);
        float y = sig(round_b(a[0])) * fp(s.norm[r][col]);
        float m = y + exchange<4>(y);
        m += exchange<8>(m);
        if (lane() % 16 < 4)
            s.mix[r][c] = bf(m * .25f);
    }
    g.sync();
    if (bid() < 4) {
        // Row maximum across 16 waves. Keep the two values live for conversion.
        int r = bid(), i = tid();
        float x = fp(s.mix[r][i]), y = fp(s.mix[r][i + T]);
        float m = maxwave(fmaxf(fabsf(x), fabsf(y)));
        if (!lane())
            part[i / 64] = m;
        __syncthreads();
        m = maxwave(lane() < 16 ? part[lane()] : 0.f);
        float sc = m > 0 ? m / 127.f : 1.f;
        if (!i)
            s.xs[r] = sc;
        s.xq[r][i] = quantize(x, sc);
        s.xq[r][i + T] = quantize(y, sc);
    }
    g.sync();
    return;
}
DEVICE void inject(const B *h, B *dst, Work &s, int i, float x) {
    int r = i / H;
    for (int b = 0; b < 4; b++) {
        int k = r * 8192 + b * H + i % H;
        dst[k] = bf(fp(h[k]) + round_b(x) * (2.f * sig(fp(s.raw[r][b]) * .25f)));
    }
    return;
}
template <int COLS> DEVICE void project(Weights w, Work &s) {
    // Stage the four activation rows once per CTA.
    __shared__ I x[4][H];
    for (int r = 0; r < 4; r++) {
        x[r][tid()] = s.xq[r][tid()];
        x[r][tid() + 1024] = s.xq[r][tid() + 1024];
    }
    __syncthreads();
    // Consume one weight tile for all four rows before writing any output.
    for (int c = wave(); c < COLS; c += N * (T / 64)) {
        int a[4] = {};
        float scale = w.ps[c];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            int off = (b * 64 + lane()) * 16;
            int w4[4];
            __builtin_memcpy(w4, w.proj + c * H + off, 16);
#pragma unroll
            for (int r = 0; r < 4; r++) {
                int x4[4];
                __builtin_memcpy(x4, x[r] + off, 16);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    a[r] = __builtin_amdgcn_sdot4(w4[j], x4[j], a[r], false);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
            a[r] = sum(a[r]);
        if (!lane())
            for (int r = 0; r < 4; r++)
                s.proj[r][c] = bf(float(a[r]) * s.xs[r] * scale);
    }
    return;
}
DEVICE void conv(Delta d, Work &s, int slot, int accepted) {
    // One writer per channel consumes the old history before rollback.
    if (tid() >= 128)
        return;
    int c = bid() * 128 + tid();
    B *hist = d.conv + int64_t(slot) * 6 * 8192 + c;
    B v[7];
    for (int j = 0; j < 3; j++)
        v[j] = hist[(accepted - 1 + j) * 8192];
    for (int j = 0; j < 4; j++)
        v[3 + j] = s.proj[j][c];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float x = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            x += round_b(fp(v[r + j]) * fp(d.taps[c * 4 + j]));
        s.cv[r][c] = bf(x * sig(x));
    }
    for (int j = 0; j < 6; j++)
        hist[j * 8192] = v[j + 1];
}

// Two CTAs per value head. A group of 16 lanes owns a state
// [K,V] column and each lane carries 8 FP32 elements through the four steps.
struct Tile {
    float q[4][128], k[4][128], old[16][128];
};
DEVICE void delta(Grid g, Delta d, Work &s, Tile &tile) {
    int slot = *d.slot, accepted = *d.accepted;
    bool valid = slot >= 0 && slot < d.slots && accepted >= 1 && accepted <= 4;
    int h = valid ? d.pos[slot] : 0;
    if (h < 0)
        h = 0;
    valid = valid && h <= CAP - 4;
    if (!valid) {
        slot = 0;
        h = 0;
    }
    if (valid)
        conv(d, s, slot, accepted);
    g.sync();
    int head = bid() / 2, half = bid() % 2, kh = head / 2;
    constexpr int P = T / 64;
    int v = 64 * half + tid() / P, p = tid() % P;
    int64_t sh = int64_t(slot) * 32 + head;
    float *state = d.state + sh * 128 * 128 + v;
    B *rk = d.rk + sh * CAP * 128, *ru = d.ru + sh * CAP * 128;
    float *rg = d.rg + sh * CAP;
    if (valid)
        for (int i = tid(); i < h * 128; i += T)
            tile.old[i / 128][i % 128] = fp(rk[i]);
    if (valid && tid() < 256) {
        // Each wave normalizes both halves of a Q/K vector.
        int r = tid() / 64;
        for (int b = 0; b < 2; b++) {
            const B *a = s.cv[r] + b * 2048 + kh * 128;
            float x = fp(a[lane()]), y = fp(a[lane() + 64]);
            float inv = rsqrtf(sum(x * x + y * y) + 1e-6f) * (b ? 1.f : 0.08838834764831845f);
            float *vec = b ? tile.k[r] : tile.q[r];
            vec[lane()] = x * inv;
            vec[lane() + 64] = y * inv;
        }
    }
    __syncthreads();
    float st[128 / P] = {};
    bool flush = h + 8 > CAP;
    int base = flush ? 0 : h;
    if (valid) {
#pragma unroll
        for (int i = 0; i < 128 / P; i++)
            st[i] = state[(P * i + p) * 128];
        for (int j = 0; j < h; j++) {
            float decay = expf(rg[j]), u = fp(ru[j * 128 + v]);
#pragma unroll
            for (int i = 0; i < 128 / P; i++)
                st[i] = st[i] * decay + tile.old[j][P * i + p] * u;
        }
        if (flush) {
#pragma unroll
            for (int i = 0; i < 128 / P; i++)
                state[(P * i + p) * 128] = st[i];
        }
    }
    // Both slices have consumed the old K/g records before either can
    // overwrite them. Only slice zero publishes the new shared records.
    g.sync();
    if (valid) {
#pragma unroll 1
        for (int r = 0; r < 4; r++) {
            float a = fp(s.ba[r][32 + head]) + fp(d.bias[head]);
            float gate = -expf(fp(d.alog[head])) * (a > 20 ? a : log1pf(expf(a)));
            float decay = expf(gate), beta = round_b(sig(fp(s.ba[r][head])));
            float sk = 0;
#pragma unroll
            for (int i = 0; i < 128 / P; i++) {
                st[i] *= decay;
                sk += st[i] * tile.k[r][P * i + p];
            }
            float u = beta * (fp(s.cv[r][4096 + head * 128 + v]) - sum<P>(sk));
            float y = 0;
#pragma unroll
            for (int i = 0; i < 128 / P; i++) {
                st[i] += tile.k[r][P * i + p] * u;
                y += st[i] * tile.q[r][P * i + p];
            }
            y = sum<P>(y);
            int j = base + r;
            if (!p) {
                ru[j * 128 + v] = bf(u);
                s.core[r][head * 128 + v] = bf(y);
            }
            if (!half && tid() < 128)
                rk[j * 128 + tid()] = bf(tile.k[r][tid()]);
            if (!half && !tid())
                rg[j] = gate;
        }
    }
    g.sync();
    // One wave reads both 64-column slices. No sibling polling.
    if (wave() < 128) {
        int r = wave() / 32, c = (wave() % 32) * 128 + lane();
        float x = valid ? fp(s.core[r][c]) : 0.f, y = valid ? fp(s.core[r][c + 64]) : 0.f;
        float inv = rsqrtf(sum(x * x + y * y) / 128.f + 1e-6f);
        for (int i = 0; i < 2; i++) {
            int j = c + i * 64;
            float a = round_b(round_b((i ? y : x) * inv) * fp(d.norm[j % 128]));
            s.core[r][j] = bf(a * sig(fp(s.proj[r][8192 + j])));
        }
    }
    g.sync();
    return;
}

DEVICE void experts(Grid g, Weights w, IO io) {
    Work &s = *io.s;
    rows4(&s.mix[0][0], w.router, &s.logits[0][0], 257);
    g.sync();
    if (bid() < 4 && tid() < 64) {
        int r = bid(), off = r * 9;
        // Order BF16 logits by value, then by ascending expert ID.
        // Canonicalize signed zero before creating the integer key.
        unsigned keys[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int id = i * 64 + lane();
            unsigned bits = s.logits[r][id];
            if (bits == 0x8000u)
                bits = 0;
            unsigned order = (bits & 0x8000u) ? (bits ^ 0xffffu) : (bits ^ 0x8000u);
            keys[i] = (order << 8) | (255 - id);
        }
        float val = 0, high = 0, total = 0;
        for (int j = 0; j < 8; j++) {
            unsigned k = max(max(keys[0], keys[1]), max(keys[2], keys[3]));
            k = max(k, exchange<32>(k));
            k = max(k, exchange<16>(k));
            k = max(k, exchange<8>(k));
            k = max(k, exchange<4>(k));
            k = max(k, exchange<2>(k));
            k = max(k, exchange<1>(k));
            int id = 255 - (k & 255);
            unsigned o = k >> 8;
            float best = fp((o & 0x8000u) ? (o ^ 0x8000u) : (o ^ 0xffffu));
#pragma unroll
            for (int i = 0; i < 4; i++)
                if (keys[i] == k)
                    keys[i] = 0;
            if (!j)
                high = best;
            float e = expf(best - high);
            total += e;
            if (lane() == j) {
                val = e;
                s.ids[off + j] = id;
            }
        }
        if (lane() < 8)
            s.prob[off + lane()] = val / total;
        if (lane() == 8) {
            s.ids[off + 8] = 256;
            s.prob[off + 8] = sig(fp(s.logits[r][256]));
        }
    }
    g.sync();
    // 28 waves per route keep the expert and token fixed for 18 or 19 columns.
    if (wave() < 36 * 28) {
        int j = wave() / 28, r = j / 9, expert = s.ids[j];
        for (int c = wave() % 28; c < 512; c += 28) {
            int row = expert * 1024 + c;
            float gate = dot<H>(s.xq[r], w.gu + row * H) * s.xs[r] * w.gs[row];
            float up = dot<H>(s.xq[r], w.gu + (row + 512) * H) * s.xs[r] * w.gs[row + 512];
            if (!lane())
                s.mid[j][c] = bf(gate * sig(gate) * up);
        }
    }
    g.sync();
    if (bid() < 36) {
        __shared__ float rmax[8];
        int i = tid(), j = bid();
        float x = i < 512 ? fp(s.mid[j][i]) : 0.f;
        float m = maxwave(fabsf(x));
        if (i < 512 && !lane())
            rmax[i / 64] = m;
        __syncthreads();
        m = maxwave(lane() < 8 ? rmax[lane()] : 0.f);
        float scale = m > 0 ? m / 127.f : 1.f;
        if (!i)
            s.ms[j] = scale;
        if (i < 512)
            s.mq[j][i] = quantize(x, scale);
    }
    g.sync();
    for (int i = wave() * 4 + lane() / 16; i < 4 * H; i += N * (T / 16)) {
        float y = 0;
        for (int j = 0; j < 9; j++) {
            int route = i / H * 9 + j, row = s.ids[route] * H + i % H;
            int v = dot<512, 16>(s.mq[route], w.down + row * 512);
            y += v * s.ms[route] * w.ds[row] * s.prob[route];
        }
        if (lane() % 16 == 0)
            inject(&s.h1[0][0], io.output, s, i, y);
    }
    return;
}

#include "qsa.h"
static_assert(sizeof(Qsa) == 26 * 8);
static_assert(sizeof(Work) == 429040); // Keep in sync with check_qwen4_mono64.views.

DEVICE void attention(Grid g, Weights w, Delta d, Work &s) {
    __shared__ Tile tile;
    project<12288>(w, s);
    rows4(&s.mix[0][0], d.ba, &s.ba[0][0], 64);
    g.sync();
    delta(g, d, s, tile);
    return;
}
template <class Op, class Scratch>
__global__ __launch_bounds__(T) void mono(Weights w, Op d, IO io) {
    auto g = cooperative_groups::this_grid();
    Scratch &s = *reinterpret_cast<Scratch *>(io.s);
    mix(g, w.attn, io.input, s);
    attention(g, w, d, s);
    // Two waves per K slice, eight slices per CTA, 32 output columns.
    __shared__ float partial[8][128];
    {
        int slice = tid() / 128, t = tid() % 128, row = lane() / 16;
        int col = bid() * 32 + (t / 64) * 16 + lane() % 16;
        Acc a = mmac<512>(w.out + col * 4096 + slice * 512, s.core[lane() % 4] + slice * 512);
        partial[slice][t] = a[0];
        __syncthreads();
        if (slice == 0) {
            float y = 0;
#pragma unroll
            for (int j = 0; j < 8; j++)
                y += partial[j][t];
            s.attn[row][col] = bf(y);
        }
    }
    g.sync();
    int i = bid() * T + tid();
    if (i < 4 * H)
        inject(io.input, &s.h1[0][0], s, i, fp(s.attn[i / H][i % H]));
    g.sync();
    mix(g, w.mlp, &s.h1[0][0], s);
    experts(g, w, io);
    return;
}
} // namespace

#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto e = (call);                                                                           \
        if (e != hipSuccess)                                                                       \
            return int(e);                                                                         \
    } while (0)
template <class Op, class Scratch> int limits(int *a) {
    // Only launch through HIP's cooperative API. The ordinary grid
    // launcher does not guarantee progress through cross-block barriers.
    auto kernel = mono<Op, Scratch>;
    int dev = 0, n = 0;
    hipDeviceProp_t p;
    hipFuncAttributes f;
    CHECK(hipGetDevice(&dev));
    CHECK(hipGetDeviceProperties(&p, dev));
    if (strncmp(p.gcnArchName, "gfx938", 6) || p.maxThreadsPerBlock < T ||
        p.multiProcessorCount != N || p.warpSize != 64 || !p.cooperativeLaunch)
        return -1;
    CHECK(hipFuncGetAttributes(&f, (const void *)kernel));
    CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, T, 0));
    a[0] = n;
    a[1] = f.sharedSizeBytes;
    a[2] = f.numRegs;
    a[3] = f.localSizeBytes;
    a[4] = sizeof(Scratch);
    return n < 1 || f.sharedSizeBytes > p.sharedMemPerBlock ? -2 : 0;
}
extern "C" int resources(int *a) { return limits<Delta, Work>(a); }
extern "C" int qsa_resources(int *a) { return limits<Qsa, QWork>(a); }
extern "C" int launch(Weights *w, Delta *d, IO *io, hipStream_t stream) {
    void *args[] = {w, d, io};
    CHECK(hipLaunchCooperativeKernel((void *)mono<Delta, Work>, N, T, args, 0, stream));
    return 0;
}
extern "C" int qsa_launch(Weights *w, Qsa *d, IO *io, hipStream_t stream) {
    void *args[] = {w, d, io};
    CHECK(hipLaunchCooperativeKernel((void *)mono<Qsa, QWork>, N, T, args, 0, stream));
    return 0;
}
