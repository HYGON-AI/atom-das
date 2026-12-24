# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Offline one-layer check. No model server or graph compiler required."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from adapter.atom_adapter.qwen4_mono64.runtime import B, F, U, Kernel


def load(path, layer, draft=False):
    p = Path(path)
    index = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        key = (
            "mtp.layers.0." if draft else f"model.language_model.layers.{layer}."
        ) + name
        with safe_open(p / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).cuda()

    def hc(prefix):
        def get(k):
            return read(prefix + "_hyper_connection." + k + ".weight")

        return [
            get("hc_norm"),
            torch.cat([get("input_mix_weight_down"), get("block_inject_weight")]),
            get("input_mix_weight_up"),
        ]

    def g(k):
        return read("linear_attn." + k)

    def mlp(k):
        return read("mlp." + k)

    def expert(gu, scale):
        tail = ".weight_scale" if scale else ""
        main = mlp("experts." + ("gate_up" if gu else "down") + "_proj" + tail)
        last = torch.cat(
            [
                mlp("shared_expert." + k + "_proj.weight" + ("_scale" if scale else ""))
                for k in (["gate", "up"] if gu else ["down"])
            ]
        )
        full = torch.cat([main, last[None]])
        return full.squeeze(-1) if scale else full

    qsa = draft or layer % 4 == 3

    def q(k):
        return read("self_attn." + k)

    def proj(ext):
        if qsa:
            weight, key, value = [q(k + "_proj.weight" + ext) for k in ("q", "k", "v")]
            query, gate = weight.view(16, 2, 256, -1).unbind(1)
            return torch.cat(
                [gate.flatten(0, 1), query.flatten(0, 1), key, value]
            ).squeeze(-1)
        return torch.cat(
            [g("in_proj_" + k + ".weight" + ext) for k in ("qkv", "z")]
        ).squeeze(-1)

    w = [
        *hc("attn"),
        *hc("mlp"),
        proj(""),
        proj("_scale"),
        q("o_proj.weight") if qsa else g("out_proj.weight"),
        torch.cat([mlp("gate.weight"), mlp("shared_expert_gate.weight")]),
        expert(True, False),
        expert(True, True),
        expert(False, False),
        expert(False, True),
    ]
    if qsa:
        freq = 10000000.0 ** (-torch.arange(32, device="cuda") / 32)
        angle = torch.arange(262144, device="cuda")[:, None] * freq
        d = [
            q("indexer.index_qk_proj.weight"),
            q("q_norm.weight"),
            q("k_norm.weight"),
            q("indexer.q_layernorm.weight"),
            q("indexer.k_layernorm.weight"),
            angle.cos(),
            angle.sin(),
        ]
        if draft:
            w.append(q("o_proj.weight_scale").flatten())
        return w, d
    d = [
        torch.cat([g("in_proj_" + k + ".weight") for k in ("b", "a")]),
        g("conv1d.weight").view(8192, 4),
        g("A_log"),
        g("dt_bias"),
        g("norm.weight"),
    ]
    return w, d


def cache_inputs():
    def rand(*shape):
        return (torch.randn(shape, device="cuda") * 0.02).bfloat16()

    def ints(*items):
        return torch.tensor(items, device="cuda", dtype=U)

    return [
        rand(2, 6, 8192),
        rand(2, 32, 128, 128).float(),
        rand(2, 32, 16, 128),
        rand(2, 32, 16, 128),
        -torch.rand(2, 32, 16, device="cuda") * 0.1,
        ints(1),
        ints(1),
        ints(0, 0),
    ]


def b(x):
    return x.bfloat16().float()


def mix(x, w):
    h = x.view(4, 4, 2048).float()
    n = b(
        h
        * torch.rsqrt(h.square().mean(-1, True) + 1e-6)
        * (1 + w[0].view(4, -1).float())
    )
    z = b(n.flatten(1) @ w[1].float().T)
    gate = b(b(torch.nn.functional.silu(z[:, :256] / 4)) @ w[2].float().T)
    return b((n * gate.view_as(n).sigmoid()).mean(1)), 2 * (z[:, 256:] / 4).sigmoid()


def quant(x):
    s = x.abs().amax(-1, True) / 127
    s = torch.where(s == 0, 1.0, s)
    return (x / s).round().clamp(-127, 127), s


def reference(x, w, d, c):
    a, inj = mix(x, w)
    xq, xs = quant(a)
    proj = b((xq @ w[6].float().T) * xs * w[7])
    ba = b(a @ d[0].float().T)
    hist, state, rk, ru, rg, slot, accepted, pos = c
    j = slot.item()
    t = accepted.item() - 1
    seq = torch.cat([hist[j, t : t + 3].float(), proj[:, :8192]])
    hist[j].copy_(seq[1:])
    gates = sum(b(seq[i : i + 4] * d[1][:, i].float()) for i in range(4))
    cv = b(torch.nn.functional.silu(gates))
    q, k, v = [z.view(4, -1, 128) for z in cv.split([2048, 2048, 4096], -1)]

    def norm(z):
        return (z * torch.rsqrt(z.square().sum(-1, True) + 1e-6)).repeat_interleave(
            2, 1
        )

    q, k = norm(q) / 128**0.5, norm(k)
    beta = b(ba[:, :32].sigmoid())
    g = -d[2].float().exp() * torch.nn.functional.softplus(ba[:, 32:] + d[3].float())
    st = state[j].float().clone()
    base = max(0, pos[j].item())
    for i in range(base):
        st = (
            st * rg[j, :, i, None, None].exp()
            + rk[j, :, i, :, None].float() * ru[j, :, i, None, :].float()
        )
    if base + 8 > 16:
        state[j].copy_(st)
        base = 0
    y = []
    for r in range(4):
        st = st * g[r, :, None, None].exp()
        u = beta[r, :, None] * (v[r] - (st * k[r, :, :, None]).sum(1))
        st = st + k[r, :, :, None] * u[:, None, :]
        y.append(b((st * q[r, :, :, None]).sum(1)))
        rk[j, :, base + r] = k[r]
        ru[j, :, base + r] = u
        rg[j, :, base + r] = g[r]
    y = torch.stack(y)
    normed = b(y * torch.rsqrt(y.square().mean(-1, True) + 1e-6))
    core = b(b(normed * d[4].float()) * proj[:, 8192:].view_as(y).sigmoid()).flatten(1)
    return finish(x, w, inj, core, dict(proj=proj, ba=ba, cv=cv, core=core))


def finish(x, w, inj, core, trace, router_logits=None):
    if w[8].dtype == torch.int8:
        cq, cs = quant(core)
        attn = b((cq @ w[8].float().T) * cs * w[14])
    else:
        attn = b(core @ w[8].float().T)
    h1 = b(x.float().view(4, 4, -1) + inj[:, :, None] * attn[:, None, :])
    m, gate = mix(h1, w[3:])
    logits = b(m @ w[9].float().T)
    if router_logits is not None:
        logits = router_logits
    ids = logits[:, :256].argsort(dim=-1, descending=True, stable=True)[:, :8]
    prob = logits.gather(1, ids).softmax(-1)
    ids = torch.cat([ids, torch.full_like(ids[:, :1], 256)], 1)
    prob = torch.cat([prob, logits[:, 256:].sigmoid()], 1)
    mq, ms = quant(m)

    def gemv(q, s, weight, scale):
        return (
            (weight[ids].float() @ q[:, None, :, None]).squeeze(-1)
            * s[:, None, :]
            * scale[ids]
        )

    g, u = gemv(mq, ms, w[10], w[11]).chunk(2, -1)
    mid = b(torch.nn.functional.silu(g) * u)
    z, zs = quant(mid)
    out = (w[12][ids].float() @ z[..., None]).squeeze(-1) * zs * w[13][ids]
    total = b((out * prob[:, :, None]).sum(1))
    res = b(h1 + gate[:, :, None] * total[:, None, :]).flatten(1)
    return res, dict(
        **trace, attn=attn, h1=h1, mix=m, logits=logits, ids=ids, prob=prob, mid=mid
    )


def views(buf):
    offset = 0
    fields = {}
    for name, dtype, n in [
        ("norm", B, 32768),
        ("low", B, 1024),
        ("mix", B, 8192),
        ("inj", B, 16),
        ("h1", B, 32768),
        ("xq", torch.int8, 8192),
        ("xs", F, 4),
        ("proj", B, 49152),
        ("ba", B, 256),
        ("cv", B, 32768),
        ("core", B, 16384),
        ("attn", B, 8192),
        ("logits", B, 1028),
        ("ids", U, 36),
        ("prob", F, 36),
        ("mid", B, 18432),
    ]:
        data = buf[offset:].view(dtype)[:n]
        fields[name] = data
        offset += data.nbytes
    return fields


def rel(x, y):
    x, y = x.flatten().float(), y.flatten().float()
    return ((x - y).norm() / y.norm().clamp_min(1.0e-15)).item()


def qsa_inputs(past, min_pages=512):
    device = "cuda"
    pages = max(min_pages, (past + 19) // 16)
    table = torch.randperm(pages, device=device, dtype=U)[None, :]
    p = torch.arange(past, past + 4, device=device)
    slots = table[0, p // 16].long() * 16 + p % 16
    pooled = torch.where(p % 4 == 3, slots // 4, -1)
    pos = torch.stack([p, p // 2, p // 3])

    def rand(*shape):
        return torch.randn(shape, device=device)

    raw = rand(pages, 16, 1, 128).bfloat16()
    keys = rand(pages, 4, 1, 128).bfloat16()
    axes = torch.zeros((pages, 16, 1, 3), device=device, dtype=torch.long)
    k, v = [
        (rand(pages, 16, 2, 256) * 100).clamp(-448, 448).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    ks, vs = [torch.full((pages, 16, 2), 0.01, device=device) for _ in range(2)]
    return [raw, keys, axes, k, v, ks, vs, table, slots, pooled, p, pos]


def qref(x, w, d, cache):
    raw, keys, axes, k, v, ks, vs, table, slots, pooled, p, pos = cache
    a, inj = mix(x, w)
    xq, xs = quant(a)
    proj = b((xq @ w[6].float().T) * xs * w[7])
    index = b(a @ d[0].float().T)

    def rotate(x, weight, position):
        z = b(x * torch.rsqrt(x.square().mean(-1, True) + 1e-6) * (1 + weight.float()))
        f = torch.arange(32, device=x.device)
        off = position[:, f % 3]
        cos, sin = [b(t[off, f])[:, None, :] for t in d[-2:]]
        left, right = z[..., :32], z[..., 32:64]
        return torch.cat(
            [
                b(b(left * cos) - b(right * sin)),
                b(b(right * cos) + b(left * sin)),
                z[..., 64:],
            ],
            -1,
        )

    gate, q, key, value = proj.split([4096, 4096, 512, 512], -1)
    q = rotate(q.reshape(4, 16, 256), d[1], pos.T)
    key = rotate(key.reshape(4, 2, 256), d[2], pos.T)
    value = value.reshape(4, 2, 256)
    for vals, dst, sc in [(key, k, ks), (value, v, vs)]:
        if dst.dtype == B:
            dst.view(-1, 2, 256)[slots] = vals.to(B)
            continue
        peak = vals.abs().amax(-1).clamp_min(1e-12)
        sc.view(-1, 2)[slots] = peak / 448
        data = (vals * (448 / peak)[..., None]).clamp(-448, 448).to(dst.dtype)
        dst.view(torch.uint8).view(-1, 2, 256)[slots] = data.view(torch.uint8)
    iq = rotate(index[:, :512].reshape(4, 4, 128), d[3], pos.T)
    raw.view(-1, 128)[slots] = index[:, 512:].to(B)
    axes.view(-1, 3)[slots] = pos.T
    end = pooled[pooled >= 0]
    data = b(raw.view(-1, 4, 128)[end].float().mean(1))
    keys.view(-1, 128)[end] = (
        rotate(data[:, None], d[4], axes.view(-1, 3)[end * 4]).squeeze(1).to(B)
    )
    output = []
    chosen = []
    for row, n in enumerate((p + 1).tolist()):
        idx = torch.arange(n // 4, device=x.device)
        group = table[0, idx // 4] * 4 + idx % 4
        score = (iq[row] @ keys.view(-1, 128)[group].float().T).relu().sum(0)
        sel = score.argsort(descending=True, stable=True)[:512]
        tids = (sel[:, None] * 4 + torch.arange(4, device=x.device)).flatten()
        tids = torch.cat([tids, torch.arange(n // 4 * 4, n, device=x.device)])
        chosen.append(tids)
        addr = table[0, tids // 16] * 16 + tids % 16

        def read(t, scale):
            if t.dtype == B:
                return t.float().view(-1, 2, 256)[addr].transpose(0, 1)
            return (
                t.float().view(-1, 2, 256)[addr] * scale.view(-1, 2)[addr, :, None]
            ).transpose(0, 1)

        logits = q[row].view(2, 8, 256) @ read(k, ks).transpose(1, 2) / 16
        output.append((logits.softmax(-1) @ read(v, vs)).reshape(4096))
    core = b(b(torch.stack(output)) * b(gate.sigmoid()))
    return finish(x, w, inj, core, dict(core=core)), chosen


def replay_check(run, out, c):
    import statistics

    before = [t.clone() for t in c]

    def restore():
        for t, v in zip(c, before):
            t.copy_(v)

    run()
    expected = out.clone()
    states = [t.clone() for t in c]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    restore()
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(expected, out) and torch.isfinite(out).all()
    for t, y in zip(c, states):
        assert torch.equal(t.view(torch.uint8), y.view(torch.uint8))
    times = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(50):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 20)
    print("graph matched, 350 replays, median us", round(statistics.median(times), 2))
    restore()


def check_selection(buf, c, selected):
    # Short tables retain all unsorted keys. Long tables retain only finalists.
    qoff = 429040 + 4 * 640 * 2
    query = buf[qoff : qoff + 4096].view(B).view(4, 4, 128).float()
    rank = buf[qoff + 4096 : qoff + 4096 + 65536].view(torch.int64).view(4, 2048)
    tok = buf[qoff + 4096 + 65536 :].view(U)[:8204].view(4, 2051)
    diff = []
    shadow = []
    for r, t in enumerate(selected):
        n = c[-2][r].item() + 1
        got = tok[r, : len(t)].long()
        assert (tok[r, len(t) :] == -1).all()
        assert got.unique().numel() == len(t) and (got >= 0).all() and (got < n).all()
        diff.append(int((~torch.isin(got, t)).sum()))
        groups = n // 4
        if groups > 512:
            best = got[:2048:4] // 4
            if groups <= 2048 and c[7].numel() <= 512:
                assert torch.equal(
                    best, rank[r, :groups].argsort(descending=True)[:512]
                )
            ids = torch.arange(groups, device="cuda")
            addr = c[7][0, ids // 4] * 4 + ids % 4
            keys = c[1].view(-1, 128)[addr].float()
            scores = (query[r] @ keys.T).relu().sum(0)
            exact = scores.argsort(descending=True, stable=True)[:512]
            shadow.append(int((~torch.isin(best, exact)).sum()))
            if c[7].numel() > 512:
                assert torch.equal(best, exact), (r, (best != exact).sum())
                offsets = torch.arange(4, device=got.device)
                assert torch.equal(got[:2048].view(-1, 4), exact[:, None] * 4 + offsets)
                assert torch.equal(
                    got[2048:], torch.arange(groups * 4, n, device=got.device)
                )
    return diff, shadow


def check_qsa(op, w, d, x, out, buf):
    # Keep earlier fixtures stable. At past=2048 only the last query has
    # 513 complete groups and needs pruning. Follow it with a fully padded window.
    lengths = (0, 15, 2047, 4094, 8188, 2048)
    if op.max_pages > 512:
        lengths += (8191, 65536, 131071, 132092, 262140)
    for past in lengths:
        c = qsa_inputs(past)
        if past == 132092:
            # Equal scores across all partitions except the new pooled key.
            c[1].zero_()
        saved = [t.clone() for t in c]
        run = op.bind(w, d, c, x, out, buf)
        (ref, trace), selected = qref(x, w, d, saved)
        run()
        torch.cuda.synchronize()
        diff, shadow = check_selection(buf, c, selected)
        if op.fly:
            trace.pop("attn")  # Direct injection keeps this value in registers.
        errors = {k: round(rel(views(buf)[k], v), 6) for k, v in trace.items()}
        ce = [round(rel(t, y), 8) for t, y in zip(c[:7], saved[:7])]
        print(
            past,
            errors,
            "cache",
            ce,
            "new_tokens",
            diff,
            "index_only_groups",
            shadow,
            "out",
            rel(out, ref),
        )
        assert torch.isfinite(out).all()
        # Check actual writes separately. Untouched pages would otherwise
        # dominate a full-cache relative error.
        for j in range(7):
            addr = c[9] if j == 1 else c[8]
            addr = addr[addr >= 0]
            cached, want = c[j].flatten(0, 1), saved[j].flatten(0, 1)
            got_rows = cached.view(torch.uint8)[addr].view(cached.dtype)
            ref_rows = want.view(torch.uint8)[addr].view(want.dtype)
            assert rel(got_rows, ref_rows) < 0.01
            mismatch = (
                (cached.view(torch.uint8) != want.view(torch.uint8)).flatten(1).any(1)
            )
            mismatch[addr] = False
            assert not mismatch.any()
        assert max(ce) < 0.001 and not any(diff) and not any(shadow)
        ids = views(buf)["ids"].view(4, 9)
        print("different expert slots", (ids != trace["ids"]).sum().item())
        if past in (132092, 262140) and not torch.equal(ids, trace["ids"]):
            # Tiny BF16 differences at the eighth expert can change a discrete
            # route. Check both sides of that decision independently.
            assert (ids != trace["ids"]).sum() == 1
            assert errors["core"] < 0.005 and errors["logits"] < 0.01
            logits = views(buf)["logits"].view(4, 257).float()
            _, inj = mix(x, w)
            ref, routed = finish(x, w, inj, trace["core"], {}, logits)
            assert torch.equal(ids, routed["ids"])
            print("same-route output error", rel(out, ref))
        assert rel(out, ref) < 0.025
        if past in (15, 2047, 8188, 2048, 65536, 131071, 132092):
            replay_check(run, out, c)
    # Negative physical slots must not mutate any cache. A padded query
    # has no attended positions and must not normalize an empty softmax.
    c[8].fill_(-1)
    c[9].fill_(-1)
    saved = [t.clone() for t in c[:7]]
    buf.fill_(255)
    run()
    assert torch.isfinite(out).all()
    assert not torch.count_nonzero(views(buf)["core"])
    for got, expected in zip(c[:7], saved):
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    print("padding slots left QSA caches untouched")
    return run, out, buf


def batched_inputs(batch, qsa, scale, rows):
    if not qsa:
        c = [torch.cat(ts) for ts in zip(*(cache_inputs() for _ in range(batch)))]
        c[5] = torch.arange(1, 2 * batch, 2, device="cuda", dtype=U)
        c[6] = torch.arange(1, batch + 1, device="cuda", dtype=U)
        c[7][1::2] = torch.arange(batch, device="cuda", dtype=U) * 4
        return c
    requests = []
    # The four-request fixture mixes short rows with a history above the
    # 512-page ranking boundary. All requests have the same table stride.
    for i, past in enumerate((15, 50, 2095, 8207)[:batch]):
        c = qsa_inputs(past, 514 if batch == 4 else 512)
        pages = c[0].size(0)
        c[7] += i * pages
        c[8] += i * pages * 16
        c[9][c[9] >= 0] += i * pages * 4
        requests.append(c)
    cache = [torch.cat(ts) for ts in zip(*(c[:8] for c in requests))]
    for i in range(8, 12):
        cache.append(torch.cat([c[i][..., :rows] for c in requests], -1))
    if scale is not None:
        for i in (3, 4):
            cache[i] = (cache[i].float() * 0.01).to(B)
        cache[5] = cache[6] = scale
    return cache


def check_shared_routes(op, w, d, x, cache, buf):
    # A padded GDN slot has zero attention output. Equal residual streams
    # then give every token exactly the same eight routed experts. Change
    # the inputs on graph replay to catch stale expert lists in either
    # direction, including a return to the highly overlapping case.
    slots = cache[5].clone()
    cache[5].fill_(-1)
    out = torch.empty_like(x)
    ref = torch.empty_like(x)
    tile = op.workspace(4)
    first = x[:1].clone()
    original = x.clone()
    run = op.bind(w, d, cache, x, out, buf)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for shared in (True, False, True):
        x.copy_(first.expand_as(x) if shared else original)
        for i in range(x.size(0) // 4):
            single = [*cache[:5], cache[5][i : i + 1], cache[6][i : i + 1], cache[7]]
            sl = slice(i * 4, i * 4 + 4)
            op.bind(w, d, single, x[sl], ref[sl], buf[:tile])()
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, ref)
        ids = torch.cat([views(part)["ids"] for part in buf.split(tile)])
        distinct = ids.unique().numel()
        assert distinct == 9 if shared else distinct > 9
        print("batch", x.size(0) // 4, "active experts", distinct, "graph match")

    # Reuse the graph with live and padded slots interleaved. A whole
    # head now belongs to one CTA, including both halves of its replay
    # history. Exercise the transition from appending to flushing it.
    x.copy_(original)
    cache[5].copy_(slots.flip(0))
    cache[5][1] = -1
    for length in (8, 9, 12):
        cache[7][1::2] = length
        expected = [t.clone() for t in cache]
        for i in range(slots.numel()):
            req = slice(i, i + 1)
            single = [*expected[:5], expected[5][req], expected[6][req], expected[7]]
            sl = slice(i * 4, i * 4 + 4)
            op.bind(w, d, single, x[sl], ref[sl], buf[:tile])()
        graph.replay()
        assert torch.equal(out, ref)
        for got, want in zip(cache, expected):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        print("batch", slots.numel(), "mixed slots", length, "graph match")


def check_batch(path, layer, draft):
    qsa = draft or layer % 4 == 3
    op = Kernel("flydsl", qsa, batched=True, draft=draft)
    w, d = load(path, layer, draft)
    scale = w.pop() if draft else None
    print("Draft" if draft else layer, op.batch_resources)
    for rows in (4, 1) if draft else (4,):
        for batch in range(1 if draft else 2, 5):
            tokens = rows * batch
            x = torch.randn(tokens, 8192, device="cuda", dtype=B) * 0.03
            out, ref = torch.empty_like(x), torch.empty_like(x)
            c = batched_inputs(batch, qsa, scale, rows)
            expected = [v.clone() for v in c]
            buf = torch.empty(op.workspace(tokens), device="cuda", dtype=torch.uint8)
            tile = buf[: op.workspace(4)]
            for i in range(batch):
                req = slice(i, i + 1)
                sl = slice(i * rows, (i + 1) * rows)
                if qsa:
                    single = [
                        *expected[:7],
                        expected[7][req],
                        *[v[..., sl] for v in expected[8:]],
                    ]
                else:
                    single = [
                        *expected[:5],
                        expected[5][req],
                        expected[6][req],
                        expected[7],
                    ]
                if draft and rows == 4 and batch == 1:
                    saved = [v.clone() for v in single]
                op.bind(w, d, single, x[sl], ref[sl], tile)()
            run = op.bind(w, d, c, x, out, buf)
            replay_check(run, out, c)
            run()
            assert torch.equal(out, ref)
            for got, want in zip(c, expected):
                assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
            if draft and rows == 4 and batch == 1:
                (want, trace), _ = qref(x, w + [scale], d, saved)
                fields = views(tile)
                assert rel(fields["core"], trace["core"]) < 0.01
                assert rel(fields["logits"], trace["logits"]) < 0.02
                assert rel(out, want) < 0.025
                for j in range(5):
                    slots = c[9] if j == 1 else c[8]
                    slots = slots[slots >= 0]
                    assert (
                        rel(c[j].flatten(0, 1)[slots], saved[j].flatten(0, 1)[slots])
                        < 0.01
                    )
                print("draft PyTorch relative error", rel(out, want))
            print("batch", batch, "rows per request", rows, "match")
            if not qsa and batch >= 3:
                check_shared_routes(op, w, d, x, c, buf)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("model")
    arg.add_argument(
        "library",
        nargs="?",
        default="flydsl",
        help="FlyDSL JIT (default), flydsl:<directory> or a HIP library",
    )
    arg.add_argument("--layer", type=int, default=0)
    arg.add_argument(
        "--batch",
        action="store_true",
        help="check batched JIT verification and Draft with real weights",
    )
    a = arg.parse_args()
    if a.batch:
        if a.library != "flydsl":
            arg.error("--batch requires FlyDSL JIT")
        for layer, draft in ((0, False), (3, False), (0, True)):
            torch.manual_seed(47)
            check_batch(a.model, layer, draft)
        return
    torch.manual_seed(47)
    op = Kernel(a.library, a.layer % 4 == 3)
    print(op.resources)
    w, d = load(a.model, a.layer)
    print("loaded", a.layer)
    buf = torch.empty(op.resources["workspace"], device="cuda", dtype=torch.uint8)
    x = (torch.randn(4, 8192, device="cuda") * 0.02).bfloat16()
    out = torch.empty_like(x)
    if op.qsa:
        return check_qsa(op, w, d, x, out, buf)
    c = cache_inputs()
    run = op.bind(w, d, c, x, out, buf)
    fields = views(buf)
    for i, p in enumerate([0, 4, 8, 12]):
        c[-1][1] = p
        c[-2][0] = i + 1
        expected = [t.clone() for t in c]
        ref, trace = reference(x, w, d, expected)
        run()
        torch.cuda.synchronize()
        if op.fly:
            trace.pop("attn")  # Direct injection keeps this value in registers.
        errors = {k: round(rel(fields[k], v), 7) for k, v in trace.items()}
        ce = [round(rel(t, y), 8) for t, y in zip(c, expected)]
        print(p, errors, "cache", ce, "out", rel(out, ref))
        assert rel(out, ref) < 0.005 and max(ce) < 0.0005
        assert all(torch.equal(t[0], y[0]) for t, y in zip(c[:5], expected[:5]))
        start = p if p + 8 <= 16 else 0
        for j in (2, 3, 4):
            assert (
                rel(c[j][1, :, start : start + 4], expected[j][1, :, start : start + 4])
                < 0.001
            )
        assert torch.equal(fields["ids"].view(4, 9), trace["ids"])
        if p in (0, 12):
            replay_check(run, out, c)
    c[-3][0] = -1
    saved = [t.clone() for t in c]
    run()
    assert all(torch.equal(t, y) for t, y in zip(c, saved))
    print("padding slot did not change state")
    return run, out, buf


if __name__ == "__main__":
    main()
