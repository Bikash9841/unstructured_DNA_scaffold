"""Stem-loop layout for a dot-bracket secondary structure.

Paired bases are drawn as a ladder (the stem); every base enclosed by a pair is
pushed onto a circle (the loop). This is the same circle-and-stick scheme
ViennaRNA's RNAplot uses, in a compact form.
"""

import math


def pair_table(structure):
    pt, st = [-1] * len(structure), []
    for i, c in enumerate(structure):
        if c == "(":
            st.append(i)
        elif c == ")":
            if not st:
                raise ValueError(f"unbalanced ')' at {i}")
            j = st.pop()
            pt[i], pt[j] = j, i
    if st:
        raise ValueError(f"unbalanced '(' at {st}")
    return pt


def _items_between(pt, a, b):
    """Elements enclosed by pair (a,b): ('base', k) or ('helix', k, l)."""
    out, k = [], a + 1
    while k < b:
        if pt[k] == -1:
            out.append(("base", k))
            k += 1
        else:
            out.append(("helix", k, pt[k]))
            k = pt[k] + 1
    return out


def layout(structure, rise=1.0, sep=1.0):
    """Returns (xs, ys, pairs). Exterior bases run along the x axis; each helix
    rises perpendicular to its loop, each loop is a circle."""
    n = len(structure)
    pt = pair_table(structure)
    xs, ys = [0.0] * n, [0.0] * n
    pairs = [(i, pt[i]) for i in range(n) if -1 < pt[i] and i < pt[i]]

    def stack_helix(i, j, d):
        """Walk inward while pairs stack; returns innermost pair."""
        a, b = i, j
        while a + 1 < b - 1 and pt[a + 1] == b - 1:
            xs[a + 1], ys[a + 1] = xs[a] + d[0] * rise, ys[a] + d[1] * rise
            xs[b - 1], ys[b - 1] = xs[b] + d[0] * rise, ys[b] + d[1] * rise
            a, b = a + 1, b - 1
        return a, b

    def place_loop(a, b, d):
        """Lay out everything inside pair (a,b) on a circle. d = outward dir."""
        items = _items_between(pt, a, b)
        if not items:
            return
        P = len(items) + 2                      # slots: a, items..., b
        r = sep / (2 * math.sin(math.pi / P))
        mx, my = (xs[a] + xs[b]) / 2, (ys[a] + ys[b]) / 2
        half = math.dist((xs[a], ys[a]), (xs[b], ys[b])) / 2
        off = math.sqrt(max(r * r - half * half, 0.0))
        cx, cy = mx + d[0] * off, my + d[1] * off

        ang_a = math.atan2(ys[a] - cy, xs[a] - cx)
        ang_b = math.atan2(ys[b] - cy, xs[b] - cx)
        # a and b are adjacent slots across the mouth of the loop, so the chain
        # a -> items -> b must travel the LONG way round. Pick the sign that
        # lands slot P-1 on b rather than cutting straight across.
        mag = 2 * math.pi / P
        step = mag if (ang_b - ang_a) % (2 * math.pi) > math.pi else -mag

        def pt_at(k):
            t = ang_a + step * k
            return cx + r * math.cos(t), cy + r * math.sin(t)

        slot = 1
        for it in items:
            if it[0] == "base":
                xs[it[1]], ys[it[1]] = pt_at(slot)
                slot += 1
            else:
                _, k, l = it
                xs[k], ys[k] = pt_at(slot)
                xs[l], ys[l] = pt_at(slot + 1)
                slot += 2
                hmx, hmy = (xs[k] + xs[l]) / 2, (ys[k] + ys[l]) / 2
                nd = (hmx - cx, hmy - cy)
                nrm = math.hypot(*nd) or 1.0
                nd = (nd[0] / nrm, nd[1] / nrm)
                ia, ib = stack_helix(k, l, nd)
                place_loop(ia, ib, nd)

    # --- exterior loop: straight line, helices rise upward ---
    cur, k = 0.0, 0
    while k < n:
        if pt[k] == -1:
            xs[k], ys[k] = cur, 0.0
            cur += sep
            k += 1
        else:
            j = pt[k]
            xs[k], ys[k] = cur, 0.0
            xs[j], ys[j] = cur + sep, 0.0
            d = (0.0, 1.0)
            ia, ib = stack_helix(k, j, d)
            place_loop(ia, ib, d)
            cur += sep * 2
            k = j + 1

    return xs, ys, pairs