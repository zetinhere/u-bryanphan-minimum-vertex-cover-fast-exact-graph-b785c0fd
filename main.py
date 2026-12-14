import os

try:
    from _json import make_scanner
except ImportError:  # pragma: no cover - CPython always ships it
    make_scanner = None


def greedy_lb(adj, pairs):
    # Greedy independent set, lowest degree first: a lower bound.
    blocked = 0
    best = 0
    for _d, v in pairs:
        bit = 1 << v
        if not blocked & bit:
            best += 1
            blocked |= adj[v] | bit
    return best


def mcq(adj, p, pairs):
    # Maximum independent set of G = maximum clique of the complement,
    # Tomita-style: colour the complement (colour classes are cliques
    # of G, so the colour count bounds the independent set), branch
    # on the last-coloured vertices first.
    best = greedy_lb(adj, pairs)
    comp = [~adj[v] ^ (1 << v) for v in range(len(adj))]

    def expand(r, p):
        nonlocal best
        verts = []
        starts = []
        uncolored = p
        while uncolored:
            starts.append(len(verts))
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                uncolored ^= lsb
                avail &= adj[v]
        end = len(verts)
        for ci in range(len(starts) - 1, -1, -1):
            if r + ci + 1 <= best:
                return
            s = starts[ci]
            for i in range(end - 1, s - 1, -1):
                v = verts[i]
                np = p & comp[v]
                if np:
                    expand(r + 1, np)
                elif r + 1 > best:
                    best = r + 1
                p ^= 1 << v
            end = s

    expand(0, p)
    return best


def branch_fold(adj0, p0, pairs):
    # Branch and reduce for sparse graphs: degree <= 1 vertices are
    # taken, a degree-2 vertex in a triangle is taken, and a degree-2
    # vertex with non-adjacent neighbours is folded into one vertex
    # (alpha grows by exactly one).  Otherwise branch on a vertex of
    # maximum degree: out, or in with its neighbours out.
    best = greedy_lb(adj0, pairs)

    def branch(adj, p, c):
        nonlocal best
        while p:
            bv = -1
            bd = -1
            q = p
            acted = False
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                nb = adj[v] & p
                d = nb.bit_count()
                if d <= 1:
                    c += 1
                    p &= ~(lsb | nb)
                    acted = True
                    break
                if d == 2:
                    a = (nb & -nb).bit_length() - 1
                    b = (nb ^ (nb & -nb)).bit_length() - 1
                    if adj[a] >> b & 1:
                        c += 1
                        p &= ~(lsb | nb)
                    else:
                        adj = adj.copy()
                        new_nb = (adj[a] | adj[b]) & p & ~(lsb | nb)
                        adj[v] = new_nb
                        x = new_nb
                        while x:
                            b2 = x & -x
                            u = b2.bit_length() - 1
                            adj[u] = (adj[u] & ~nb) | lsb
                            x ^= b2
                        adj[a] = 0
                        adj[b] = 0
                        p &= ~nb
                        c += 1
                    acted = True
                    break
                if d > bd:
                    bd = d
                    bv = v
                q ^= lsb
            if not acted:
                break
        if not p:
            if c > best:
                best = c
            return
        if c + p.bit_count() <= best:
            return
        bit = 1 << bv
        branch(adj, p ^ bit, c)
        branch(adj, p & ~(bit | adj[bv]), c + 1)

    branch(adj0, p0, 0)
    return best


def alpha(adj, n):
    # Peel degree <= 1 vertices (some maximum independent set holds
    # each), then solve each remaining component apart.
    p = (1 << n) - 1
    taken = 0
    while p:
        q = p
        acted = False
        while q:
            lsb = q & -q
            v = lsb.bit_length() - 1
            if (adj[v] & p).bit_count() <= 1:
                taken += 1
                p &= ~(lsb | adj[v])
                acted = True
                break
            q ^= lsb
        if not acted:
            break
    if not p:
        return taken
    total = taken
    unseen = p
    while unseen:
        lsb = unseen & -unseen
        comp_mask = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            q = frontier
            while q:
                b = q & -q
                nxt |= adj[b.bit_length() - 1]
                q ^= b
            frontier = nxt & unseen & ~comp_mask
            comp_mask |= frontier
        unseen &= ~comp_mask
        pairs = []
        deg_sum = 0
        q = comp_mask
        while q:
            b = q & -q
            v = b.bit_length() - 1
            d = (adj[v] & comp_mask).bit_count()
            pairs.append((d, v))
            deg_sum += d
            q ^= b
        pairs.sort()
        k = len(pairs)
        avg = deg_sum / k
        if k <= 22 or avg < 5:
            total += branch_fold(adj, comp_mask, pairs)
        elif pairs[-1][0] - pairs[0][0] > 1 and avg < 8:
            # Relabel by degree ascending: the colouring then picks
            # low-degree vertices first, which bounds much tighter
            # on irregular sparse graphs.
            pos = [0] * n
            for i, (_d, v) in enumerate(pairs):
                pos[v] = i
            adj2 = [0] * k
            for i, (_d, v) in enumerate(pairs):
                a = adj[v] & comp_mask
                mask = 0
                while a:
                    b = a & -a
                    mask |= 1 << pos[b.bit_length() - 1]
                    a ^= b
                adj2[i] = mask
            total += mcq(adj2, (1 << k) - 1,
                         [(pairs[i][0], i) for i in range(k)])
        else:
            total += mcq(adj, comp_mask, pairs)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    # Parse the integer stream with the C JSON scanner: turn the
    # space/LF separators into commas and scan "[n,n,...]".  The
    # input format is strict (plain decimals, one space, LF line
    # ends, last line included), so this is exact; anything else
    # falls back to split/int.
    a = None
    if make_scanner is not None and data.endswith(b"\n"):
        try:
            class _Ctx:
                object_hook = None
                object_pairs_hook = None
                parse_int = int
                parse_float = float
                parse_constant = float
                strict = True
                memo = {}

            text = data.translate(bytes.maketrans(b" \n", b",,")).decode()
            a = make_scanner(_Ctx())("[" + text[:-1] + "]", 0)[0]
        except Exception:
            a = None
    if a is None:
        a = list(map(int, data.split()))
    bits = [1 << i for i in range(40)]
    out = []
    i = 1
    for _ in range(a[0] if a else 0):
        n = a[i]
        m = a[i + 1]
        i += 2
        adj = [0] * n
        e = a[i:i + 2 * m]
        i += 2 * m
        for u, v in zip(e[::2], e[1::2]):
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        out.append(str(n - alpha(adj, n)))
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


main()
