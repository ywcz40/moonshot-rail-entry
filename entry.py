"""Railway recipe: trunk + greedy multi-objective growth + pruning.

Candidate mesh: peaks plus a hex grid kept where population is dense.
Start from a population-discounted Steiner-style trunk joining the peaks,
then greedily add edges by Lagrangian benefit per km (coverage gain,
detour reduction, bridge-cycle gain, weighted by remaining gaps) until
coverage / detour / cut-off targets are met, then prune lowest-benefit
edges under the same constraints. Several deterministic variants (grid
offset, trunk discount, batch size) are tried and the shortest feasible
network wins. Targets leave a margin over typical real railways.
"""
import json, math, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, cKDTree

COV, DET, CUT = 0.775, 1.365, 0.022
CORE_DET, CORE_CUT = 1.27, 0.005
SPACING = 1.0
MAX_EDGE = 2.2
GRID_KEEP = 1300
BETA = 3.0
OFFSET = (0.0, 0.0)


def build_nodes(people, peaks):
    X, P = np.array(people, float), np.array(peaks, float)
    pts, dy, row, y = [], SPACING * math.sqrt(3) / 2, 0, -30.0 + OFFSET[1] * SPACING
    while y <= 30.0:
        x = -30.0 + OFFSET[0] * SPACING + (SPACING / 2 if row % 2 else 0.0)
        while x <= 30.0:
            pts.append((x, y)); x += SPACING
        y += dy; row += 1
    G = np.array(pts)
    tree = cKDTree(X[:, :2])
    dens = np.array([X[idx, 2].sum() if idx else 0.0
                     for idx in tree.query_ball_point(G, 2.2)])
    keep = [i for i in np.argsort(-dens, kind="stable")[:GRID_KEEP] if dens[i] > 0]
    G = G[keep]
    d, _ = cKDTree(P).query(G)
    return np.vstack([P, G[d > 0.45]]), X


def candidate_edges(N, npeak):
    edges = set()
    for t in Delaunay(N).simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            if np.hypot(*(N[a] - N[b])) <= MAX_EDGE:
                edges.add((min(a, b), max(a, b)))
    tree = cKDTree(N)
    _, idx = tree.query(N[:npeak], k=9)
    for a in range(npeak):
        for b in idx[a][1:]:
            edges.add((min(a, int(b)), max(a, int(b))))
    # peak-to-peak: Delaunay plus 8 nearest peaks (core candidates)
    P = N[:npeak]
    for t in Delaunay(P).simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            edges.add((min(a, b), max(a, b)))
    _, idx = cKDTree(P).query(P, k=min(9, npeak))
    for a in range(npeak):
        for b in idx[a][1:]:
            edges.add((min(a, int(b)), max(a, int(b))))
    return sorted(edges)


class Net:
    def __init__(self, N, edges, X, npeak):
        self.N, self.edges, self.npeak = N, edges, npeak
        self.L = np.array([np.hypot(*(N[a] - N[b])) for a, b in edges])
        self.sel = np.zeros(len(edges), bool)
        self.deg = np.zeros(len(N), int)
        self.pop = X[:, 2]; self.total = self.pop.sum()
        tree = cKDTree(X[:, :2])
        self.cells = []
        for a, b in edges:
            m = max(2, int(np.hypot(*(N[a] - N[b])) / 0.2) + 1)
            samp = N[a] + (N[b] - N[a]) * np.linspace(0, 1, m)[:, None]
            hit = set()
            for lst in tree.query_ball_point(samp, 1.0):
                hit.update(lst)
            self.cells.append(np.array(sorted(hit), dtype=int))
        self.count = np.zeros(len(X), int)
        self.covered = 0.0
        P = N[:npeak]
        self.iu = np.triu_indices(npeak, 1)
        self.straight_iu = np.hypot(P[:, None, 0] - P[None, :, 0],
                                     P[:, None, 1] - P[None, :, 1])[self.iu]

    def coverage(self):
        return self.covered / self.total

    def add(self, i):
        self.sel[i] = True
        a, b = self.edges[i]; self.deg[a] += 1; self.deg[b] += 1
        c = self.cells[i]
        self.covered += float(self.pop[c[self.count[c] == 0]].sum())
        self.count[c] += 1

    def remove(self, i):
        self.sel[i] = False
        a, b = self.edges[i]; self.deg[a] -= 1; self.deg[b] -= 1
        c = self.cells[i]
        self.covered -= float(self.pop[c[self.count[c] == 1]].sum())
        self.count[c] -= 1

    def graph(self):
        idx = np.where(self.sel)[0]
        a = np.array([self.edges[i][0] for i in idx])
        b = np.array([self.edges[i][1] for i in idx])
        w = self.L[idx]
        G = csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])),
                       shape=(len(self.N), len(self.N)))
        return idx, a, b, w, G

    def metrics(self):
        """(detour, cut_off_share) over all peaks, or None if disconnected."""
        idx, a, b, w, G = self.graph()
        D = dijkstra(G, indices=list(range(self.npeak)))
        sub = D[:, :self.npeak]
        if not np.isfinite(sub).all():
            return None
        detour = float(np.mean(sub[self.iu] / self.straight_iu))
        n = len(self.N)
        adj = [[] for _ in range(n)]
        for ei, (u, v) in enumerate(zip(a, b)):
            adj[u].append((v, ei)); adj[v].append((u, ei))
        disc = [-1] * n; low = [0] * n; parent_edge = [-1] * n; timer = 0
        cut_km = 0.0
        for root in range(n):
            if disc[root] != -1 or not adj[root]:
                continue
            stack = [(root, iter(adj[root]))]
            disc[root] = low[root] = timer; timer += 1
            order = [root]
            while stack:
                u, it = stack[-1]; advanced = False
                for v, ei in it:
                    if ei == parent_edge[u]:
                        continue
                    if disc[v] == -1:
                        parent_edge[v] = ei; disc[v] = low[v] = timer; timer += 1
                        stack.append((v, iter(adj[v]))); order.append(v)
                        advanced = True; break
                    low[u] = min(low[u], disc[v])
                if not advanced:
                    stack.pop()
                    if stack:
                        low[stack[-1][0]] = min(low[stack[-1][0]], low[u])
            par = [-1] * n; sub_peaks = [0] * n
            for v in order[1:]:
                u, w_ = a[parent_edge[v]], b[parent_edge[v]]
                par[v] = w_ if u == v else u
            for u in reversed(order):
                sub_peaks[u] += 1 if u < self.npeak else 0
                if par[u] != -1:
                    sub_peaks[par[u]] += sub_peaks[u]
            for v in order[1:]:
                ei = parent_edge[v]
                if low[v] > disc[par[v]] and 0 < sub_peaks[v] < self.npeak:
                    cut_km += w[ei]
        return detour, cut_km / w.sum()

    def betweenness(self):
        idx, a, b, w, G = self.graph()
        D, pred = dijkstra(G, indices=list(range(self.npeak)),
                           return_predecessors=True)
        edge_id = {(min(u, v), max(u, v)): i for i, (u, v) in enumerate(self.edges)}
        betw = np.zeros(len(self.edges)); n = len(self.N)
        for s in range(self.npeak):
            sub = np.zeros(n); sub[:self.npeak] = 1.0; sub[s] = 0.0
            for v in np.argsort(-D[s]):
                p = pred[s, v]
                if p >= 0 and np.isfinite(D[s, v]):
                    betw[edge_id[(min(p, v), max(p, v))]] += sub[v]
                    sub[p] += sub[v]
        return betw

    def drop_loose(self):
        """Remove selected edges outside the peaks' connected component
        (the scorer ignores loose track, so it must not count for us)."""
        adj = [[] for _ in range(len(self.N))]
        for i, (a, b) in enumerate(self.edges):
            if self.sel[i]:
                adj[a].append(b); adj[b].append(a)
        seen = {0}; stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); stack.append(v)
        dropped = []
        for i, (a, b) in enumerate(self.edges):
            if self.sel[i] and a not in seen:
                self.remove(i); dropped.append(i)
        return dropped

    def benefit(self):
        uniq = np.zeros(len(self.edges))
        for i, c in enumerate(self.cells):
            if self.sel[i] and len(c):
                uniq[i] = self.pop[c[self.count[c] == 1]].sum()
        return uniq / self.L + BETA * self.betweenness() / self.L

    def prune(self, ok, rounds=8):
        """ok() -> bool constraints hold. Remove lowest-benefit edges."""
        for _ in range(rounds):
            ben = self.benefit()
            order = [i for i in np.lexsort((-self.L, ben)) if self.sel[i]]
            removed, pos = 0, 0
            while pos < len(order):
                chunk = []
                while pos < len(order) and len(chunk) < 24:
                    i = order[pos]; pos += 1
                    if not self.sel[i]:
                        continue
                    a, b = self.edges[i]
                    if (self.deg[a] <= (2 if a < self.npeak else 1)
                            or self.deg[b] <= (2 if b < self.npeak else 1)):
                        continue
                    self.remove(i)
                    if self.coverage() >= COV or not ok.coverage:
                        chunk.append(i)
                    else:
                        self.add(i)
                if not chunk:
                    continue
                dropped = self.drop_loose()
                if ok():
                    removed += len(chunk) + len(dropped)
                else:
                    for i in chunk + dropped:
                        self.add(i)
                    for i in chunk:
                        self.remove(i)
                        dropped = self.drop_loose()
                        if ok():
                            removed += 1 + len(dropped)
                        else:
                            self.add(i)
                            for j in dropped:
                                self.add(j)
            self.drop_loose()
            if removed == 0:
                break

    def grow_coverage(self):
        while self.coverage() < COV:
            gains = np.full(len(self.edges), -1.0)
            for i, (a, b) in enumerate(self.edges):
                if self.sel[i] or (self.deg[a] == 0 and self.deg[b] == 0):
                    continue
                c = self.cells[i]
                if len(c):
                    gains[i] = self.pop[c[self.count[c] == 0]].sum() / self.L[i]
            best = np.argsort(-gains, kind="stable")[:20]
            added = 0
            for i in best:
                if gains[i] <= 0:
                    break
                a, b = self.edges[i]
                if self.deg[a] == 0 and self.deg[b] == 0:
                    continue
                self.add(int(i)); added += 1
                if self.coverage() >= COV:
                    break
            if added == 0:
                break


class Ok:
    def __init__(self, net, det, cut, coverage):
        self.net, self.det, self.cut, self.coverage = net, det, cut, coverage

    def __call__(self):
        if self.coverage and self.net.coverage() < COV:
            return False
        m = self.net.metrics()
        return m is not None and m[0] <= self.det and m[1] <= self.cut


def grow(net, edges, npeak, batch):
    # --- greedy add by Lagrangian benefit
    for rnd in range(160):
        cov = net.coverage(); m = net.metrics()
        if m and cov >= COV and m[0] <= DET and m[1] <= CUT:
            break
        det, cut = m if m else (2.0, 1.0)
        # weights from remaining gaps
        w_cov = 3.0 * max(0.0, COV - cov) / 0.05 + (0.2 if cov < COV else 0.0)
        w_det = 3.0 * max(0.0, det - DET) / 0.05 + (0.2 if det > DET else 0.0)
        w_cut = 3.0 * max(0.0, cut - CUT) / 0.02 + (0.2 if cut > CUT else 0.0)
        # peak-to-node distances in current network
        idx, aa, bb, ww, GG = net.graph()
        Dn = dijkstra(GG, indices=list(range(npeak)))  # 50 x N
        cur = Dn[:, :npeak]
        # bridges + component tree for cutoff gain
        n = len(net.N)
        adj = [[] for _ in range(n)]
        for ei, (u, v) in enumerate(zip(aa, bb)):
            adj[u].append((v, ei)); adj[v].append((u, ei))
        disc = [-1] * n; low = [0] * n; pe = [-1] * n; timer = 0; bridges = set()
        for root in range(n):
            if disc[root] != -1 or not adj[root]:
                continue
            stack = [(root, iter(adj[root]))]; disc[root] = low[root] = timer; timer += 1
            order = [root]
            while stack:
                u, it = stack[-1]; adv = False
                for v, ei in it:
                    if ei == pe[u]:
                        continue
                    if disc[v] == -1:
                        pe[v] = ei; disc[v] = low[v] = timer; timer += 1
                        stack.append((v, iter(adj[v]))); order.append(v); adv = True; break
                    low[u] = min(low[u], disc[v])
                if not adv:
                    stack.pop()
                    if stack:
                        low[stack[-1][0]] = min(low[stack[-1][0]], low[u])
            par = [-1] * n; subp = [0] * n
            for v in order[1:]:
                u, w_ = aa[pe[v]], bb[pe[v]]; par[v] = w_ if u == v else u
            for u in reversed(order):
                subp[u] += 1 if u < npeak else 0
                if par[u] != -1:
                    subp[par[u]] += subp[u]
            for v in order[1:]:
                if low[v] > disc[par[v]]:
                    bridges.add(idx[pe[v]])
                    # mark value: bridge km if it separates peaks
                    net._bval = {} if ei == idx[pe[v]] and False else getattr(net, '_bval', {})
                    net._bval[idx[pe[v]]] = net.L[idx[pe[v]]] if 0 < subp[v] < npeak else 0.0
        # components without bridges
        comp = [-1] * n; cid = 0
        sel_set = set(idx.tolist())
        adj2 = [[] for _ in range(n)]
        for ei, (u, v) in enumerate(zip(aa, bb)):
            if idx[ei] not in bridges:
                adj2[u].append(v); adj2[v].append(u)
        for s0 in range(n):
            if comp[s0] != -1 or net.deg[s0] == 0:
                continue
            stack = [s0]; comp[s0] = cid
            while stack:
                u = stack.pop()
                for v in adj2[u]:
                    if comp[v] == -1:
                        comp[v] = cid; stack.append(v)
            cid += 1
        # bridge tree parent/depth/prefix value
        tree_adj = [[] for _ in range(cid)]
        for ei in bridges:
            u, v = edges[ei]
            tree_adj[comp[u]].append((comp[v], net._bval.get(ei, 0.0)))
            tree_adj[comp[v]].append((comp[u], net._bval.get(ei, 0.0)))
        parent = [-1] * cid; depth = [0] * cid; pref = [0.0] * cid
        for s0 in range(cid):
            if parent[s0] != -1:
                continue
            parent[s0] = s0; stack = [s0]
            while stack:
                u = stack.pop()
                for v, val in tree_adj[u]:
                    if parent[v] == -1:
                        parent[v] = u; depth[v] = depth[u] + 1; pref[v] = pref[u] + val
                        stack.append(v)
        def cut_gain(u, v):
            cu, cv = comp[u], comp[v]
            if cu < 0 or cv < 0 or cu == cv:
                return 0.0
            # walk to LCA
            x, y = cu, cv
            while depth[x] > depth[y]:
                x = parent[x]
            while depth[y] > depth[x]:
                y = parent[y]
            while x != y:
                if parent[x] == x or parent[y] == y:
                    return 0.0
                x = parent[x]; y = parent[y]
            return pref[cu] + pref[cv] - 2 * pref[x]
        # evaluate candidates
        straight = np.ones((npeak, npeak))
        P = net.N[:npeak]
        straight = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        np.fill_diagonal(straight, 1.0)
        best = []
        for i, (u, v) in enumerate(edges):
            if net.sel[i]:
                continue
            if net.deg[u] == 0 and net.deg[v] == 0:
                continue
            c = net.cells[i]
            dcov = net.pop[c[net.count[c] == 0]].sum() / net.total if len(c) else 0.0
            # detour gain
            via = np.minimum(Dn[:, u][:, None] + net.L[i] + Dn[:, v][None, :],
                             Dn[:, v][:, None] + net.L[i] + Dn[:, u][None, :])
            gain_det = np.maximum(0.0, cur - via) / straight
            ddet = gain_det[np.triu_indices(npeak, 1)].mean()
            dcut_km = cut_gain(u, v)
            ben = (w_cov * dcov / 0.01 + w_det * ddet / 0.01
                   + w_cut * (dcut_km / max(net.L[net.sel].sum(), 1)) / 0.01) / net.L[i]
            best.append((ben, i))
        best.sort(reverse=True)
        added = 0
        for ben, i in best[:batch]:
            if ben <= 0:
                break
            u, v = edges[i]
            if net.deg[u] == 0 and net.deg[v] == 0:
                continue
            net.add(i); added += 1
        if added == 0:
            break


def solve_variant(city, offset, discount, batch, spacing=1.0):
    global OFFSET, SPACING
    OFFSET, SPACING = offset, spacing
    npeak = len(city['peaks'])
    N, X = build_nodes(city['people'], city['peaks'])
    edges = candidate_edges(N, npeak)
    net = Net(N, edges, X, npeak)
    # --- trunk: Prim MST over peaks, paths through candidate graph with
    # population-discounted edge weights, union of paths selected
    pop_e = np.array([net.pop[c].sum() if len(c) else 0.0 for c in net.cells])
    w_disc = net.L / (1.0 + pop_e / net.L / discount)
    a = np.array([e[0] for e in edges]); b = np.array([e[1] for e in edges])
    G = csr_matrix((np.r_[w_disc, w_disc], (np.r_[a, b], np.r_[b, a])), shape=(len(N), len(N)))
    D, pred = dijkstra(G, indices=list(range(npeak)), return_predecessors=True)
    edge_id = {(min(u, v), max(u, v)): i for i, (u, v) in enumerate(edges)}
    in_tree = [False] * npeak; in_tree[0] = True
    for _ in range(npeak - 1):
        best = None
        for s in range(npeak):
            if not in_tree[s]:
                continue
            for t in range(npeak):
                if in_tree[t]:
                    continue
                if best is None or D[s, t] < best[0]:
                    best = (D[s, t], s, t)
        _, s, t = best; in_tree[t] = True
        v = t
        while v != s and v >= 0:
            p = pred[s, v]
            if p < 0:
                break
            i = edge_id[(min(p, v), max(p, v))]
            if not net.sel[i]:
                net.add(i)
            v = p
    for _ in range(3):
        grow(net, edges, npeak, batch)
        net.prune(Ok(net, DET, CUT, coverage=True))
        net.drop_loose()
        m = net.metrics()
        if net.coverage() >= COV and m and m[0] <= DET and m[1] <= CUT:
            break
    return net


def main():
    city = json.load(open(sys.argv[1]))
    npeak = len(city["peaks"])
    variants = [((0.0, 0.0), 15000.0, 6, 1.0), ((0.5, 0.29), 15000.0, 6, 1.0),
                ((0.25, 0.58), 15000.0, 6, 1.0), ((0.0, 0.0), 8000.0, 6, 1.0),
                ((0.5, 0.29), 8000.0, 4, 1.0), ((0.25, 0.58), 30000.0, 6, 1.0),
                ((0.75, 0.15), 15000.0, 4, 1.0), ((0.15, 0.8), 12000.0, 8, 1.0),
                ((0.0, 0.0), 15000.0, 4, 0.9), ((0.5, 0.29), 12000.0, 6, 0.9),
                ((0.25, 0.58), 8000.0, 4, 1.1), ((0.75, 0.15), 30000.0, 6, 1.1),
                ((0.15, 0.8), 15000.0, 4, 0.9), ((0.6, 0.7), 10000.0, 6, 1.0)]
    best = None
    for offset, discount, batch, spacing in variants:
        net = solve_variant(city, offset, discount, batch, spacing)
        m = net.metrics()
        length = float(net.L[net.sel].sum())
        feasible = (m is not None and net.coverage() >= COV
                    and m[0] <= DET and m[1] <= CUT)
        key = (0 if feasible else 1, length)
        if best is None or key < best[0]:
            best = (key, net)
    net = best[1]
    sel = [net.edges[i] for i in range(len(net.edges)) if net.sel[i]]
    used = sorted({x for e in sel for x in e} | set(range(npeak)))
    remap = {old: new for new, old in enumerate(used)}
    json.dump({"nodes": net.N[used].tolist(),
               "links": [[remap[a], remap[b]] for a, b in sel],
               "peaks": [remap[i] for i in range(npeak)]},
              open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
