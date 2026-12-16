"""simulate_data_v2.py - event-level synthetic authentication log (revised corpus).

Only observable authentication-service fields are emitted:
    ts (s), src (source IP id), user (username), success (0/1), label (ground truth)
No password text and no geolocation are emitted, so no feature can use
generator-private knowledge. Attack and benign parameters are drawn from
deliberately overlapping ranges, and hard negatives (misconfigured service
accounts, stale saved-password clients, forgotten-password episodes, NAT gateways, admin jump hosts) are included.

Profile "A" = main corpus; profile "B" = independently parameterised corpus used
only for the shifted-generator (independence) test.
"""
import numpy as np, pandas as pd, argparse

HORIZON = 72 * 3600.0
ADMIN = ["root", "admin", "administrator", "operator", "oracle", "postgres", "ubuntu", "test", "guest", "support"]

P = {
 "A": dict(n_benign=1184, n_fast=220, n_slow=398, misconf=0.25, typo=(0.0, 0.30),
           slow_gap=(20, 1800), slow_cv=(0.1, 1.0), slow_dur=(6, 72), slow_acc=[0.30, 0.40, 0.30],
           fast_rate=(20, 200), fast_dur=(1, 30), auto_period=(60, 1800)),
 "B": dict(n_benign=800, n_fast=150, n_slow=250, misconf=0.40, typo=(0.05, 0.45),
           slow_gap=(60, 3600), slow_cv=(0.05, 1.5), slow_dur=(3, 48), slow_acc=[0.60, 0.25, 0.15],
           fast_rate=(10, 300), fast_dur=(0.5, 45), auto_period=(30, 3600)),
}

def loguni(r, lo, hi):
    return float(np.exp(r.uniform(np.log(lo), np.log(hi))))

def gaps_series(r, start, end, mean_gap, cv):
    k = max(1.0 / max(cv, 1e-3) ** 2, 0.05)
    out, t = [], start
    while True:
        t += r.gamma(k, mean_gap / k)
        if t >= end or len(out) > 20000: break
        out.append(t)
    return out

def human(r, src, users, p):
    ev = []
    typo = r.uniform(*p["typo"])
    for d in range(3):
        for _ in range(r.integers(1, 9)):
            t = d * 86400 + r.normal(13, 3.5) * 3600
            u = users[r.integers(len(users))]
            while r.random() < typo:            # mistyped attempts, then retry
                ev.append((t, src, u, 0)); t += r.uniform(3, 20)
            ev.append((t, src, u, 1))
    if r.random() < 0.12:                         # forgotten-password episode
        t = r.uniform(0, HORIZON); u = users[0]
        for _ in range(r.integers(4, 12)):
            ev.append((t, src, u, 0)); t += r.uniform(5, 90)
    return ev

def automated(r, src, p, misconf):
    per = loguni(r, *p["auto_period"]); u = "svc_" + str(r.integers(1000))
    s = r.uniform(0, 6 * 3600); ts = gaps_series(r, s, HORIZON, per, r.uniform(0.01, 0.1))
    fail_from = (s if r.random() < 0.5 else r.uniform(s, HORIZON)) if misconf else np.inf   # rotated/wrong credential
    return [(t, src, u, 0 if t >= fail_from else int(r.random() > 0.01)) for t in ts]

def stale_client(r, src, pool):
    """Mail/VPN/sync client retrying a saved, outdated password (common real false-positive source)."""
    u = pool[r.integers(len(pool))]; s = r.uniform(0, HORIZON - 3600); dur = r.uniform(2, 48) * 3600
    ts = gaps_series(r, s, min(s + dur, HORIZON), loguni(r, 120, 1800), r.uniform(0.2, 0.8))
    return [(t, src, u, 0) for t in ts]

def admin_host(r, src, pool):
    accs = list(r.choice(ADMIN[:6], r.integers(2, 4), replace=False)) + list(r.choice(pool, r.integers(1, 6)))
    ev = []
    for d in range(3):
        for _ in range(r.integers(3, 25)):
            t = d * 86400 + r.uniform(7, 20) * 3600; u = accs[r.integers(len(accs))]
            if r.random() < 0.1: ev.append((t, src, u, 0)); t += r.uniform(3, 15)
            ev.append((t, src, u, 1))
    return ev

def targets(r, pool, probs):
    c = r.choice(3, p=probs)
    n = 1 if c == 0 else (r.integers(2, 6) if c == 1 else r.integers(6, 41))
    mix = ADMIN + list(r.choice(pool, 30))          # attackers also hit real usernames
    return list(r.choice(mix, n, replace=n > len(mix)))

def slow(r, src, pool, p):
    dur = r.uniform(*p["slow_dur"]) * 3600; s = r.uniform(0, HORIZON - 3600)
    ts = gaps_series(r, s, min(s + dur, HORIZON), loguni(r, *p["slow_gap"]), r.uniform(*p["slow_cv"]))
    acc = targets(r, pool, p["slow_acc"])
    return [(t, src, acc[i % len(acc)], int(r.random() < 0.002)) for i, t in enumerate(ts)]

def fast(r, src, pool, p):
    rate = r.uniform(*p["fast_rate"]) / 60.0; dur = r.uniform(*p["fast_dur"]) * 60
    s = r.uniform(0, HORIZON - dur); ts = gaps_series(r, s, s + dur, 1.0 / rate, r.uniform(0.2, 1.0))
    acc = targets(r, pool, [0.3, 0.4, 0.3])
    return [(t, src, acc[i % len(acc)], int(r.random() < 0.002)) for i, t in enumerate(ts)]

def evasion(r, src):
    """Mimicry campaign: periodic gaps in the legitimate-automation range, one account."""
    per = loguni(r, 60, 1800); s = r.uniform(0, 24 * 3600)
    ts = gaps_series(r, s, HORIZON, per, r.uniform(0.01, 0.1)); u = ADMIN[r.integers(4)]
    return [(t, src, u, 0) for t in ts]

def generate(profile="A", seed=42, n_evasion=0):
    p = P[profile]; r = np.random.default_rng(seed)
    pool = np.array([f"user{i:04d}" for i in range(3000)]); rows = []; sid = 0
    for i in range(p["n_benign"]):
        kind = r.choice(5, p=[0.55, 0.20, 0.09, 0.08, 0.08])
        if kind == 0: ev = human(r, sid, [pool[r.integers(3000)]], p)
        elif kind == 1: ev = automated(r, sid, p, r.random() < p["misconf"])
        elif kind == 2: ev = admin_host(r, sid, pool)
        elif kind == 4: ev = stale_client(r, sid, pool)
        else: ev = sum((human(r, sid, [pool[r.integers(3000)]], p) for _ in range(r.integers(2, 15))), [])  # NAT
        rows += [e + (0,) for e in ev]; sid += 1
    for _ in range(p["n_fast"]): rows += [e + (1,) for e in fast(r, sid, pool, p)]; sid += 1
    for _ in range(p["n_slow"]): rows += [e + (2,) for e in slow(r, sid, pool, p)]; sid += 1
    for _ in range(n_evasion): rows += [e + (3,) for e in evasion(r, sid)]; sid += 1
    df = pd.DataFrame(rows, columns=["ts", "src", "user", "success", "label"])
    df = df[(df.ts >= 0) & (df.ts < HORIZON)]
    return df.sort_values("ts").reset_index(drop=True)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--profile", default="A"); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--out", default="events_A.csv"); x = a.parse_args()
    generate(x.profile, x.seed).to_csv(x.out, index=False)
