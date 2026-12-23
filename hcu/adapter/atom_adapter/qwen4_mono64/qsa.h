// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// One request, page size 16, BF16 indices, FP8 E4M3FN K/V with row scales.
struct Qsa {
    const B *idx, *qn, *kn, *iqn, *ikn;
    const void *cos, *sin;
    B *raw, *compressed;
    int64_t *axes;
    uint8_t *k, *v;
    float *ks, *vs;
    const int *table;
    const int64_t *slots, *cslots, *logical;
    const void *pos;
    int64_t pages, width, positions, axis_stride, token_stride, pos64, rope32;
};
struct QWork : Work {
    B index[4][640], iq[4][512];
    uint64_t rank[4][2048];
    int selected[4][2051];
};
union QTile {
    uint64_t keys[2048];
    struct {
        int rows[2051];
        float score[2051], red[16], fp8[256];
        float acc[16][256];
    } partial;
};
DEVICE int physical(const Qsa &d, int t) {
    if (t < 0 || t / 16 >= d.width)
        return -1;
    int page = d.table[t / 16];
    return page >= 0 && page < d.pages ? page * 16 + t % 16 : -1;
}
DEVICE int length(const Qsa &d, int r) {
    int64_t p = d.logical[r];
    return p >= 0 && p < 8192 && d.slots[r] >= 0 ? int(p) + 1 : 0;
}
DEVICE int64_t position(const Qsa &d, int r, int a) {
    int64_t i = a * d.axis_stride + r * d.token_stride;
    return d.pos64 ? ((const int64_t *)d.pos)[i] : ((const int *)d.pos)[i];
}
DEVICE float trig(const void *data, int64_t off, bool f32) {
    return f32 ? round_b(((const float *)data)[off]) : fp(((const B *)data)[off]);
}
// NeoX partial RoPE uses 32 interleaved frequencies. Preserve both BF16
// product roundings. One wave owns the normalized vector.
template <int K> DEVICE void rotate(float (&x)[K], const B *w, const Qsa &d, int row, int pooled) {
    float a = 0;
#pragma unroll
    for (int j = 0; j < K; j++)
        a += x[j] * x[j];
    float inv = rsqrtf(sum(a) / (K * 64) + 1.e-6f);
#pragma unroll
    for (int j = 0; j < K; j++)
        x[j] = round_b(x[j] * inv * (1 + fp(w[64 * j + lane()])));
    int f = lane() % 32;
    int64_t p = pooled < 0 ? position(d, row, f % 3)
                           : (d.axes ? d.axes[pooled * 3 + f % 3] : d.logical[row] - 3);
    if (p < 0 || p >= d.positions)
        p = 0;
    float other = __shfl_xor(x[0], 32);
    float c = trig(d.cos, p * 32 + f, d.rope32), s = trig(d.sin, p * 32 + f, d.rope32);
    x[0] = round_b(round_b(x[0] * c) + round_b((lane() < 32 ? -other : other) * s));
    return;
}
DEVICE uint8_t encode(float v) {
    float a = fminf(fabsf(v), 448.f);
    unsigned bits = __float_as_uint(a);
    int e = int(bits >> 23) - 127;
    int m = e < -6 ? int(rintf(a * 512.f))
                   : ((e + 6) * 8 + int(rintf(a * __uint_as_float((130 - e) << 23))));
    return (v < 0 ? 128 : 0) | m;
}
DEVICE float decode(uint8_t v) {
    unsigned a = v & 127;
    float y = a < 8 ? float(a) * (1.f / 512) : __uint_as_float((a << 20) + (120u << 23));
    return v & 128 ? -y : y;
}
DEVICE void store8(uint8_t *out, float *scale, int row, float (&x)[4]) {
    float m = 1.e-12f;
    for (int j = 0; j < 4; j++)
        m = fmaxf(m, fabsf(x[j]));
    m = maxwave(m);
    if (!lane())
        scale[row] = m / 448.f;
    for (int j = 0; j < 4; j++)
        out[row * 256 + 64 * j + lane()] = encode(x[j] * (448.f / m));
    return;
}
DEVICE void update(const Qsa &d, QWork &s) {
    if (wave() < 72) {
        int r = wave() / 18, h = wave() % 18;
        B *z = s.proj[r] + 4096 + h * 256;
        float x[4];
        for (int i = 0; i < 4; i++)
            x[i] = fp(z[i * 64 + lane()]);
        rotate(x, h < 16 ? d.qn : d.kn, d, r, -1);
        if (h < 16) {
            for (int i = 0; i < 4; i++)
                z[i * 64 + lane()] = bf(x[i]);
        } else if (d.slots[r] >= 0 && d.slots[r] < d.pages * 16) {
            int j = d.slots[r] * 2 + h - 16;
            store8(d.k, d.ks, j, x);
            for (int i = 0; i < 4; i++)
                x[i] = fp(z[512 + i * 64 + lane()]);
            store8(d.v, d.vs, j, x);
        }
    }
    if (wave() < 16) {
        int r = wave() / 4, h = wave() % 4;
        int64_t j = d.slots[r];
        if (!h && j >= 0 && j < d.pages * 16) {
            for (int i = lane(); i < 128; i += 64)
                d.raw[j * 128 + i] = s.index[r][512 + i];
            if (d.axes && lane() < 3)
                d.axes[j * 3 + lane()] = position(d, r, lane());
        }
        float x[2];
        for (int i = 0; i < 2; i++)
            x[i] = fp(s.index[r][h * 128 + 64 * i + lane()]);
        rotate(x, d.iqn, d, r, -1);
        for (int i = 0; i < 2; i++)
            s.iq[r][h * 128 + 64 * i + lane()] = bf(x[i]);
    }
    return;
}
DEVICE void pool(const Qsa &d) {
    if (wave() >= 4)
        return;
    int64_t j = d.cslots[wave()];
    if (j < 0 || j >= d.pages * 4)
        return;
    float x[2] = {};
    for (int i = 0; i < 2; i++) {
        for (int t = 0; t < 4; t++)
            x[i] += fp(d.raw[(4 * j + t) * 128 + 64 * i + lane()]);
        x[i] = round_b(x[i] * .25f);
    }
    rotate(x, d.ikn, d, wave(), 4 * j);
    for (int i = 0; i < 2; i++)
        d.compressed[j * 128 + 64 * i + lane()] = bf(x[i]);
}
DEVICE void scores(const Qsa &d, QWork &s) {
    // Keep the original 64-lane addition order when a subgroup owns a key.
    constexpr int L = 16, W = 64 / L;
    int r = bid() / 16, count = length(d, r) / 4;
    float q[4][128 / L];
#pragma unroll
    for (int h = 0; h < 4; h++)
        for (int i = 0; i < 128 / L; i++)
            q[h][i] = fp(s.iq[r][h * 128 + i * L + lane() % L]);
    // Sixteen CTAs per row, 64 groups per CTA in each of two passes.
    for (int c = (bid() % 16) * (T / L) + tid() / L; c < 2048; c += 16 * T / L) {
        int slot = c < count ? physical(d, c * 4) : -1;
        float score = 0;
        if (slot >= 0) {
            float k[128 / L];
#pragma unroll
            for (int i = 0; i < 128 / L; i++)
                k[i] = fp(d.compressed[slot / 4 * 128 + i * L + lane() % L]);
#pragma unroll
            for (int h = 0; h < 4; h++) {
                float a[W];
#pragma unroll
                for (int i = 0; i < W; i++)
                    a[i] = k[i] * q[h][i] + k[i + W] * q[h][i + W];
#pragma unroll
                for (int j = W / 2; j; j /= 2)
                    for (int i = 0; i < j; i++)
                        a[i] += a[i + j];
                score += fmaxf(0.f, sum<L>(a[0]));
            }
        }
        if (lane() % L == 0)
            s.rank[r][c] = slot < 0 ? 0 : (uint64_t(__float_as_uint(score)) << 12) + (2048 - c);
    }
    return;
}
// The last six strides stay within each wave. Exchange both halves
// of a key in registers rather than round-tripping through shared memory.
template <int D> DEVICE uint64_t swap_key(uint64_t a, bool desc) {
    uint64_t b = (uint64_t(exchange<D>(unsigned(a >> 32))) << 32) | exchange<D>(unsigned(a));
    bool take_max = desc != bool(lane() & D);
    return (a > b) == take_max ? a : b;
}
DEVICE uint64_t wave_sort(uint64_t a, int k, int i) {
    bool desc = !(i & k);
    if (k > 32)
        a = swap_key<32>(a, desc);
    if (k > 16)
        a = swap_key<16>(a, desc);
    if (k > 8)
        a = swap_key<8>(a, desc);
    if (k > 4)
        a = swap_key<4>(a, desc);
    if (k > 2)
        a = swap_key<2>(a, desc);
    return swap_key<1>(a, desc);
}
DEVICE void select_rows(const Qsa &d, QWork &s, QTile &tile) {
    int r = bid(), t = tid();
    if (r >= 4)
        return;
    int n = length(d, r), groups = n / 4, keep = min(512, groups) * 4;
    // With no pruning the attention result is invariant to group ordering.
    if (groups > 512) {
        uint64_t x = s.rank[r][t], y = s.rank[r][t + 1024];
        for (int k = 2; k <= 64; k *= 2) {
            x = wave_sort(x, k, t);
            y = wave_sort(y, k, t + 1024);
        }
        tile.keys[t] = x;
        tile.keys[t + 1024] = y;
        __syncthreads();
        for (int k = 128; k <= 2048; k *= 2) {
            for (int j = k / 2; j >= 64; j /= 2) {
                int lo = 2 * t - (t & (j - 1)), hi = lo + j;
                uint64_t a = tile.keys[lo], b = tile.keys[hi];
                bool same = (a > b) == ((lo & k) == 0);
                uint64_t x = same ? a : b, y = same ? b : a;
                if (j == 64) {
                    x = wave_sort(x, k, lo);
                    y = wave_sort(y, k, hi);
                }
                tile.keys[lo] = x;
                tile.keys[hi] = y;
                __syncthreads();
            }
        }
    }
    for (int j = t; j < 2051; j += T) {
        int tok = groups * 4 + j - keep;
        if (j < keep) {
            int col = groups > 512 ? 2048 - int(tile.keys[j / 4] & 4095) : j / 4;
            tok = 4 * col + j % 4;
        }
        s.selected[r][j] = tok < n ? tok : -1;
    }
}
// Each CTA owns a query row and head. Resolve physical slots only once.
DEVICE void attend(const Qsa &d, QWork &s, QTile &tile) {
    int r = bid() / 16, h = bid() % 16, u = tid() / 64;
    int n = length(d, r);
    int count = min(n / 4, 512) * 4 + n % 4;
    auto &t = tile.partial;
    // Both K and V reuse the exact byte-to-float conversion.
    if (tid() < 256)
        t.fp8[tid()] = decode(tid());
    for (int j = tid(); j < count; j += T) {
        int slot = physical(d, s.selected[r][j]);
        t.rows[j] = slot < 0 ? -1 : slot * 2 + h / 8;
    }
    __syncthreads();
    constexpr int L = 16, D = 256 / L;
    float q[D];
#pragma unroll
    for (int i = 0; i < D; i++)
        q[i] = fp(s.proj[r][4096 + h * 256 + (lane() % L) * D + i]) * (1.f / 16);
    float hi = -INFINITY;
    for (int j = tid() / L; j < count; j += T / L) {
        int row = t.rows[j];
        float x = -INFINITY;
        if (row >= 0) {
            unsigned char keys[D];
            __builtin_memcpy(keys, d.k + row * 256 + (lane() % L) * D, D);
            float a = 0;
#pragma unroll
            for (int i = 0; i < D; i++)
                a += q[i] * t.fp8[keys[i]];
            x = sum<L>(a) * d.ks[row];
        }
        hi = fmaxf(hi, x);
        if (lane() % L == 0)
            t.score[j] = x;
    }
    hi = maxwave(hi);
    if (!lane())
        t.red[u] = hi;
    __syncthreads();
    hi = maxwave(lane() < 16 ? t.red[lane()] : -INFINITY);
    __syncthreads();
    float z = 0;
    for (int j = tid(); j < count; j += T) {
        int row = t.rows[j];
        float a = row >= 0 ? expf(t.score[j] - hi) : 0;
        z += a;
        t.score[j] = row >= 0 ? a * d.vs[row] : 0;
    }
    z = sum(z);
    if (!lane())
        t.red[u] = z;
    __syncthreads();
    z = sum(lane() < 16 ? t.red[lane()] : 0.f);
    // Two groups per wave read V, then merge 16 wave partials.
    constexpr int V = 8, GROUPS = T * V / 256;
    float y[V] = {};
    int c = tid() * V % 256;
#pragma unroll 4
    for (int j = tid() * V / 256; j < count; j += GROUPS) {
        int row = t.rows[j];
        if (row >= 0) {
            unsigned char vals[V];
            __builtin_memcpy(vals, d.v + row * 256 + c, V);
            float a = t.score[j];
#pragma unroll
            for (int i = 0; i < V; i++)
                y[i] += t.fp8[vals[i]] * a;
        }
    }
    // Reduce adjacent groups in a wave before the final LDS reduction.
#pragma unroll
    for (int i = 0; i < V; i++) {
        float a = y[i];
        a += exchange<32>(a);
        if (lane() < 256 / V)
            t.acc[u][c + i] = a;
    }
    __syncthreads();
    if (tid() < 256) {
        float y0 = 0;
#pragma unroll
        for (int i = 0; i < 16; i++)
            y0 += t.acc[i][tid()];
        int off = h * 256 + tid();
        s.core[r][off] = bf((z > 0 ? round_b(y0 / z) : 0.f) * round_b(sig(fp(s.proj[r][off]))));
    }
    return;
}
DEVICE void attention(Grid g, Weights w, Qsa d, QWork &s) {
    __shared__ QTile tile;
    project<9216>(w, s);
    rows4(&s.mix[0][0], d.idx, &s.index[0][0], 640);
    g.sync();
    update(d, s);
    g.sync();
    pool(d);
    g.sync();
    // The first pruned group is number 513. Still join every grid barrier.
    if (length(d, 0) >= 2052 || length(d, 1) >= 2052 || length(d, 2) >= 2052 ||
        length(d, 3) >= 2052)
        scores(d, s);
    g.sync();
    select_rows(d, s, tile);
    g.sync();
    attend(d, s, tile);
    g.sync();
    return;
}
