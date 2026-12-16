"""run_revised.py - all experiments requested in the revision (Reviewer B, points 1-7)."""
import numpy as np, pandas as pd, time, json, warnings
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from simulate_data_v2 import generate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

FEATS = ["iat_mean", "iat_std", "iat_min", "n_attempts", "attempts_per_hour",
         "burst1m_mean", "burst1m_max", "burst10m_mean", "burst10m_max", "burst1h_mean", "burst1h_max",
         "fail_ratio", "n_accounts", "obs_hours", "user_entropy"]
NAMES = ["benign", "fast", "low-and-slow"]

def fp(ts, users, succ):
    ts = np.asarray(ts); n = len(ts)
    iat = np.diff(ts) if n > 1 else np.array([0.0])
    f = [iat.mean(), iat.std(), iat.min(), n]
    dur = max(ts[-1] - ts[0], 1.0); f.append(n / (dur / 3600 + 1 / 60))
    for w in (60, 600, 3600):
        _, c = np.unique(np.floor(ts / w), return_counts=True); f += [c.mean(), c.max()]
    _, uc = np.unique(users, return_counts=True); pu = uc / uc.sum()
    f += [1 - np.mean(succ), len(uc), dur / 3600, float(-(pu * np.log2(pu)).sum())]
    return f

def fingerprints(df, horizon=None):
    out = []
    for s, g in df.groupby("src", sort=False):
        t = g.ts.values
        if horizon is not None:
            m = t <= t[0] + horizon; g = g[m]; t = t[m]
        out.append([s, g.label.iat[0]] + fp(t, g.user.values, g.success.values))
    X = pd.DataFrame(out, columns=["src", "label"] + FEATS)
    X["label"] = X.label.replace({3: 2})
    return X

def pipe(clf):
    return Pipeline([("sc", StandardScaler()), ("sm", SMOTE(random_state=42)),
                     ("fs", RFE(RandomForestClassifier(n_estimators=60, random_state=42), n_features_to_select=10)),
                     ("clf", clf)])

# ---------- event-level conventional baselines (replayed on the full log) ----------
def baselines(ev):
    ev = ev.sort_values("ts"); lock_src, f2b_src, rate_src = set(), set(), set()
    cnt, last_fail, locked_until = {}, {}, {}
    for t, s, u, ok in zip(ev.ts.values, ev.src.values, ev.user.values, ev.success.values):
        # account lockout: 5 consecutive failures per account, counter reset on success or after 30 min, lock 15 min
        if locked_until.get(u, -1) > t: continue                     # attempt rejected while locked
        if ok: cnt[u] = 0; continue
        if t - last_fail.get(u, -1e18) > 1800: cnt[u] = 0
        cnt[u] = cnt.get(u, 0) + 1; last_fail[u] = t
        if cnt[u] >= 5: lock_src.add(s); locked_until[u] = t + 900; cnt[u] = 0
    for s, g in ev.groupby("src"):
        t = g.ts.values; tf = g.ts.values[g.success.values == 0]
        if len(tf) >= 5 and np.any(tf[4:] - tf[:-4] <= 600): f2b_src.add(s)   # Fail2Ban 5 failures / 10 min
        if len(t) >= 11 and np.any(t[10:] - t[:-10] < 60): rate_src.add(s)     # >10 requests in any 60 s
    return {"Account lockout (5/30 min, 15 min lock)": lock_src,
            "Fail2Ban-style IP ban (5 failures/10 min)": f2b_src,
            "Fixed-rate limit (>10 req/min per IP)": rate_src}

def binm(ytrue_att, pred_att):
    tn, fp_, fn, tp = confusion_matrix(ytrue_att, pred_att, labels=[0, 1]).ravel()
    return dict(precision=tp / max(tp + fp_, 1), recall=tp / max(tp + fn, 1),
                f1=f1_score(ytrue_att, pred_att, zero_division=0), fpr_benign=fp_ / max(fp_ + tn, 1), fp=int(fp_), tn=int(tn))

def mcnemar_exact(c1, c2):
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p

def main():
    R = {}; t0 = time.time()
    ev = generate("A", 42, n_evasion=200)
    evasion_src = set(ev.src[ev.label == 3].unique()); evA = ev[ev.label != 3]
    D = fingerprints(evA); R["n_events"] = len(evA); R["class_counts"] = D.label.value_counts().sort_index().tolist()
    tr, te = train_test_split(D, test_size=0.2, stratify=D.label, random_state=42)
    Xtr, ytr, Xte, yte = tr[FEATS].values, tr.label.values, te[FEATS].values, te.label.values
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    gs_rf = GridSearchCV(pipe(RandomForestClassifier(random_state=42)),
        {"clf__n_estimators": [150, 300], "clf__max_depth": [None, 12], "clf__min_samples_leaf": [1, 3]},
        scoring="f1_macro", cv=cv, n_jobs=1).fit(Xtr, ytr)
    gs_xgb = GridSearchCV(pipe(XGBClassifier(eval_metric="mlogloss", random_state=42, n_jobs=1)),
        {"clf__n_estimators": [150, 300], "clf__max_depth": [3, 6], "clf__learning_rate": [0.05, 0.1]},
        scoring="f1_macro", cv=cv, n_jobs=1).fit(Xtr, ytr)
    R["rf_best"] = gs_rf.best_params_; R["xgb_best"] = gs_xgb.best_params_
    R["rf_cv"] = [gs_rf.best_score_, gs_rf.cv_results_["std_test_score"][gs_rf.best_index_]]
    R["xgb_cv"] = [gs_xgb.best_score_, gs_xgb.cv_results_["std_test_score"][gs_xgb.best_index_]]
    rf, xgb = gs_rf.best_estimator_, gs_xgb.best_estimator_
    sel = rf.named_steps["fs"].support_; R["selected"] = [f for f, s in zip(FEATS, sel) if s]
    R["rf_importance"] = dict(zip(R["selected"], rf.named_steps["clf"].feature_importances_.round(4).tolist()))
    pr, px = rf.predict(Xte), xgb.predict(Xte); Pr, Px = rf.predict_proba(Xte), xgb.predict_proba(Xte)
    for nm, p, P_ in (("RF", pr, Pr), ("XGB", px, Px)):
        R[nm] = dict(cm=confusion_matrix(yte, p).tolist(),
                     per_class={NAMES[k]: [precision_score(yte == k, p == k), recall_score(yte == k, p == k), f1_score(yte == k, p == k)] for k in range(3)},
                     macro_f1=f1_score(yte, p, average="macro"), auc_ovr=roc_auc_score(yte, P_, multi_class="ovr", average="macro"),
                     attack=binm(yte > 0, p > 0), slow_vs_benign=binm(yte[yte != 1] == 2, p[yte != 1] == 2))
    # baselines on the same test sources (event-level replay on the full log)
    B = baselines(evA); test_src = te.src.values; ya = yte > 0
    R["baselines"] = {}
    for k, s in B.items():
        pb = np.isin(test_src, list(s)); m = binm(ya, pb)
        m["recall_fast"] = pb[yte == 1].mean(); m["recall_slow"] = pb[yte == 2].mean()
        m["mcnemar_RF_vs"] = mcnemar_exact((pr > 0) == ya, pb == ya); R["baselines"][k] = m
    R["RF"]["attack"]["recall_fast"] = (pr[yte == 1] > 0).mean(); R["RF"]["attack"]["recall_slow"] = (pr[yte == 2] > 0).mean()
    R["XGB"]["attack"]["recall_fast"] = (px[yte == 1] > 0).mean(); R["XGB"]["attack"]["recall_slow"] = (px[yte == 2] > 0).mean()
    R["mcnemar_RF_XGB_3class"] = mcnemar_exact(pr == yte, px == yte)
    R["mcnemar_RF_XGB_attack"] = mcnemar_exact((pr > 0) == ya, (px > 0) == ya)
    # paired bootstrap of RF-XGB differences (macro-F1, macro AUC)
    rng = np.random.default_rng(1); dF, dA = [], []
    for _ in range(2000):
        i = rng.integers(0, len(yte), len(yte))
        if len(np.unique(yte[i])) < 3: continue
        dF.append(f1_score(yte[i], pr[i], average="macro") - f1_score(yte[i], px[i], average="macro"))
        dA.append(roc_auc_score(yte[i], Pr[i], multi_class="ovr") - roc_auc_score(yte[i], Px[i], multi_class="ovr"))
    R["boot_diff_f1"] = [np.mean(dF), *np.percentile(dF, [2.5, 97.5])]; R["boot_diff_auc"] = [np.mean(dA), *np.percentile(dA, [2.5, 97.5])]
    boots = {"RF": [], "XGB": []}
    for _ in range(2000):
        i = rng.integers(0, len(yte), len(yte))
        if len(np.unique(yte[i])) < 3: continue
        boots["RF"].append(f1_score(yte[i], pr[i], average="macro")); boots["XGB"].append(f1_score(yte[i], px[i], average="macro"))
    R["ci_macro_f1"] = {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in boots.items()}
    # detection delay: prefix fingerprints of test sources
    evT = evA[evA.src.isin(test_src)]; R["delay"] = {}
    for h in [0.25, 1, 2, 4, 8, 12, 24, 48]:
        Fh = fingerprints(evT, horizon=h * 3600).set_index("src").loc[test_src]
        ph = rf.predict(Fh[FEATS].values); yl = Fh.label.values
        R["delay"][h] = dict(recall_fast=(ph[yl == 1] > 0).mean(), recall_slow=(ph[yl == 2] > 0).mean(),
                             fpr_benign=(ph[yl == 0] > 0).mean())
    # attempts / time until first alert for slow campaigns (checked after every 10 attempts, then hourly cap)
    tta, att = [], []
    for s in test_src[yte == 2]:
        g = evT[evT.src == s]; t = g.ts.values; u = g.user.values; ok = g.success.values; hit = None
        for k in list(range(5, len(t) + 1, max(10, len(t) // 150))) + [len(t)]:
            x = np.array(fp(t[:k], u[:k], ok[:k]))[None]
            if rf.predict(x)[0] > 0: hit = k; break
        if hit: tta.append((t[hit - 1] - t[0]) / 3600); att.append(hit)
    R["slow_ttd_hours_median_iqr"] = np.percentile(tta, [50, 25, 75]).tolist() if tta else None
    R["slow_attempts_to_detect_median_iqr"] = np.percentile(att, [50, 25, 75]).tolist() if att else None
    R["slow_detected_eventually"] = len(tta) / int((yte == 2).sum())
    # latency: feature extraction (one source update) + prediction
    g = evT[evT.src == test_src[yte == 2][0]]; x = Xte[:1]
    t1 = time.perf_counter(); [fp(g.ts.values, g.user.values, g.success.values) for _ in range(500)]; R["lat_feat_ms"] = (time.perf_counter() - t1) / 500 * 1e3
    t1 = time.perf_counter(); [rf.predict(x) for _ in range(500)]; R["lat_pred_ms"] = (time.perf_counter() - t1) / 500 * 1e3
    # independence: (a) shifted generator B, (b) evasion set, (c) feature-group ablation
    B_ = fingerprints(generate("B", 7)); pb = rf.predict(B_[FEATS].values); yb = B_.label.values
    R["shifted_B"] = dict(macro_f1=f1_score(yb, pb, average="macro"), attack=binm(yb > 0, pb > 0),
                          recall_slow=(pb[yb == 2] > 0).mean(), recall_fast=(pb[yb == 1] > 0).mean(), n=len(yb))
    Ev = fingerprints(ev[ev.src.isin(evasion_src)]); pe = rf.predict(Ev[FEATS].values)
    R["evasion_recall_attack"] = (pe > 0).mean(); R["evasion_n"] = len(pe)
    R["ablation"] = {}
    groups = {"without account features (n_accounts, user_entropy)": ["n_accounts", "user_entropy"],
              "without history features (n_attempts, obs_hours)": ["n_attempts", "obs_hours"],
              "without failure ratio": ["fail_ratio"]}
    for nm, drop in groups.items():
        keep = [f for f in FEATS if f not in drop]
        m = Pipeline([("sc", StandardScaler()), ("sm", SMOTE(random_state=42)),
                      ("clf", RandomForestClassifier(**{k.split("__")[1]: v for k, v in R["rf_best"].items()}, random_state=42))])
        m.fit(tr[keep].values, ytr); pa = m.predict(te[keep].values); pbb = m.predict(B_[keep].values)
        R["ablation"][nm] = dict(test_macro_f1=f1_score(yte, pa, average="macro"), shifted_macro_f1=f1_score(yb, pbb, average="macro"))
    # figures
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); cm = np.array(R["RF"]["cm"])
    ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(NAMES); ax.set_yticklabels(NAMES, rotation=90, va="center")
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); plt.tight_layout(); plt.savefig("fig2_cm3.png", dpi=200); plt.close()
    hs = list(R["delay"].keys()); fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(hs, [R["delay"][h]["recall_slow"] for h in hs], "o-", label="Low-and-slow recall")
    ax.plot(hs, [R["delay"][h]["recall_fast"] for h in hs], "s-", label="Fast recall")
    ax.plot(hs, [R["delay"][h]["fpr_benign"] for h in hs], "^-", label="Benign false-alarm rate")
    ax.set_xscale("log"); ax.set_xlabel("Observation time since first attempt (h, log scale)"); ax.set_ylabel("Rate"); ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center right"); ax.grid(alpha=.3); plt.tight_layout(); plt.savefig("fig5_delay.png", dpi=200); plt.close()
    imp = sorted(R["rf_importance"].items(), key=lambda x: x[1]); fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh([a for a, _ in imp], [b for _, b in imp]); ax.set_xlabel("Mean decrease in impurity"); plt.tight_layout(); plt.savefig("fig4_imp.png", dpi=200); plt.close()
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for k in range(3):
        f_, t_, _ = roc_curve(yte == k, Pr[:, k]); ax.plot(f_, t_, label=f"{NAMES[k]} vs rest (AUC = {roc_auc_score(yte == k, Pr[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig("fig3_roc.png", dpi=200); plt.close()
    R["auc_per_class"] = [roc_auc_score(yte == k, Pr[:, k]) for k in range(3)]
    # which benign sub-types are mis-flagged (for discussion)
    R["runtime_s"] = time.time() - t0
    json.dump(R, open("results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))

if __name__ == "__main__":
    main()
