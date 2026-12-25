"""Exact-walk checks of the statements on small symmetric groups.

The transition probabilities are computed from the chain itself (uniformisation
of the continuous-time walk), so no character theory enters. Runs in seconds:
    python exact_check.py
"""
import itertools
import math
import random


def cycle_lengths(s):
    seen, out = set(), []
    for i in range(len(s)):
        if i not in seen:
            j, n = i, 0
            while j not in seen:
                seen.add(j)
                j = s[j]
                n += 1
            out.append(n)
    return tuple(sorted(out, reverse=True))


def merges(a, b):
    """True if cycle type b arises from type a by joining two cycles."""
    for i, j in itertools.combinations(range(len(a)), 2):
        rest = [a[k] for k in range(len(a)) if k not in (i, j)]
        if tuple(sorted(rest + [a[i] + a[j]], reverse=True)) == b:
            return True
    return False


class Walk:
    def __init__(self, n, edges=None):
        self.states = list(itertools.permutations(range(n)))
        index = {s: k for k, s in enumerate(self.states)}
        edges = edges or list(itertools.combinations(range(n), 2))
        self.rate = len(edges)
        self.nbr = []
        for s in self.states:
            row = []
            for i, j in edges:
                t = list(s)
                t[i], t[j] = t[j], t[i]
                row.append(index[tuple(t)])
            self.nbr.append(row)
        self.index = index

    def apply(self, f, u):
        """(P_u f)(sigma) for every sigma."""
        total = [0.0] * len(f)
        term = list(f)
        weight = math.exp(-self.rate * u)
        mean = self.rate * u
        k = 0
        while True:
            for i, v in enumerate(term):
                total[i] += weight * v
            k += 1
            weight *= mean / k
            if k > mean and weight < 1e-18:
                return total
            term = [sum(term[j] for j in row) / self.rate for row in self.nbr]


def by_type(walk, values):
    out = {}
    for s, v in zip(walk.states, values):
        out.setdefault(cycle_lengths(s), v)
    return out


def check(n, u, rng):
    walk = Walk(n)
    types = [cycle_lengths(s) for s in walk.states]
    pairs = [(a, b) for a in set(types) for b in set(types) if merges(a, b)]
    worst = 0.0

    identity = [1.0 if s == tuple(range(n)) else 0.0 for s in walk.states]
    p = by_type(walk, walk.apply(identity, u))
    for a, b in pairs:
        assert p[b] <= p[a] + 1e-12, ("merge", n, u, a, b)
    formula = (1 - math.exp(-n * u)) ** (n - 1) / math.factorial(n)
    worst = max(worst, abs(p[(n,)] - formula))
    assert min(p.values()) >= formula - 1e-12, ("minimum", n, u)

    alphas = [rng.random() for _ in range(3)]
    gamma = rng.random()
    power = lambda k: sum(a ** k for a in alphas) + (gamma if k == 1 else 0)
    w = by_type(walk, walk.apply([math.prod(power(k) for k in t) for t in types], u))
    for a, b in pairs:
        assert w[b] <= w[a] * (1 + 1e-11), ("trace weight", n, u, a, b)

    top = math.exp(4.5 * u)
    for y, sign in ((0.0, -1), (0.4, -1), (1 + (top - 1) / 2, 1), (top, 1)):
        f = [sum(length * y ** length for length in t) for t in types]
        g = by_type(walk, walk.apply(f, u))
        for a, b in pairs:
            assert sign * (g[b] - g[a]) >= -1e-9 * max(1.0, abs(g[a])), ("length", n, u, y, a, b)
    return worst


def path_example(u):
    walk = Walk(3, edges=[(0, 1), (1, 2)])
    g = walk.apply([2.0 ** len(cycle_lengths(s)) for s in walk.states], u)
    s13 = (2, 1, 0)
    s13_12 = tuple(s13[{0: 1, 1: 0, 2: 2}[i]] for i in range(3))
    got = g[walk.index[s13]] - g[walk.index[s13_12]]
    return abs(got - math.exp(-u) * (3 * math.exp(-2 * u) - 1))


if __name__ == "__main__":
    rng = random.Random(1)
    for n in range(2, 7):
        times = (0.05, 0.2, 0.5, 1.0) if n < 6 else (0.05, 0.2, 0.5)
        err = max(check(n, u, rng) for u in times)
        print(f"n={n}: all inequalities hold at u={times}; n-cycle formula error {err:.1e}")
    print(f"path example error {max(path_example(u) for u in (0.2, 0.55, 1.5)):.1e}")
