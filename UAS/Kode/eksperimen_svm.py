"""Eksperimen TF-IDF + SVM pada SmSA (E1, E2, E5, E6).

Jalankan: python eksperimen_svm.py
Keluaran : hasil/svm_hasil.json, hasil/svm_hasil.md, hasil/cm_*.png
"""
import json, re, time, itertools, random
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
BASE = "https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa"
LABELS = ["positive", "neutral", "negative"]
INFORMAL = {"enggak", "nggak", "gue", "lo", "aja", "udah", "kayak", "gimana", "gak", "ga", "tp", "yg", "dgn"}

def load(split):
    return pd.read_csv(f"{BASE}/{split}_preprocess.tsv", sep="\t", header=None, names=["text", "label"], quoting=3)

# ---------- prapemrosesan ----------
KAMUS = {"gue": "saya", "gua": "saya", "lo": "kamu", "loe": "kamu", "enggak": "tidak", "nggak": "tidak", "gak": "tidak",
         "ga": "tidak", "tdk": "tidak", "aja": "saja", "udah": "sudah", "udh": "sudah", "kayak": "seperti", "gimana": "bagaimana",
         "tp": "tetapi", "yg": "yang", "dgn": "dengan", "bgt": "banget", "krn": "karena", "utk": "untuk", "sdh": "sudah",
         "jd": "jadi", "bs": "bisa", "gk": "tidak", "dr": "dari", "sy": "saya", "klo": "kalau", "kalo": "kalau"}
# stopword sederhana; kata negasi (tidak, bukan, belum, jangan, tanpa) SENGAJA dipertahankan
STOP = set("""yang dan di ke dari pada untuk dengan ini itu atau juga saja sih deh dong lah kah nya ada adalah akan oleh
dalam sebagai agar karena sudah telah lagi para sebuah suatu hanya bahwa saat ketika seperti tetapi tapi jadi""".split())

def clean_min(t):
    t = re.sub(r"https?://\S+|@\w+", " ", t.lower())
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def prep(t, skenario):
    t = clean_min(t)
    if skenario == "A":
        return t
    toks = t.split()
    if skenario in ("B", "B_norm"):          # normalisasi kamus
        toks = [KAMUS.get(w, w) for w in toks]
    if skenario in ("B", "B_stop"):          # penghapusan stopword (negasi dipertahankan)
        toks = [w for w in toks if w not in STOP]
    return " ".join(toks)

# ---------- gangguan sintetis (E6) ----------
NOISE = {"tidak": "gak", "banget": "bgt", "yang": "yg", "dengan": "dgn", "tetapi": "tp", "sudah": "udh", "saya": "gue", "karena": "krn", "untuk": "utk"}
def add_noise(t, p=0.7, seed=SEED):
    rng = random.Random(seed)
    return " ".join(NOISE[w] if (w in NOISE and rng.random() < p) else w for w in t.split())

# ---------- evaluasi ----------
def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=LABELS),
            "weighted_f1": f1_score(y, p, average="weighted", labels=LABELS),
            "f1_per_kelas": dict(zip(LABELS, f1.round(4).tolist())),
            "precision_per_kelas": dict(zip(LABELS, pr.round(4).tolist())),
            "recall_per_kelas": dict(zip(LABELS, rc.round(4).tolist()))}

def boot_ci(y, p, n=1000, seed=SEED):
    rng = np.random.RandomState(seed); y = np.array(y); p = np.array(p); vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y)); vals.append(f1_score(y[i], p[i], average="macro", labels=LABELS))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def mcnemar(y, pa, pb):
    y, pa, pb = map(np.array, (y, pa, pb))
    b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    from scipy.stats import chi2
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0.0
    return {"b": b, "c": c, "chi2": stat, "p": float(chi2.sf(stat, 1)) if (b + c) else 1.0}

def run(skenario, tr, va, te):
    Xtr = [prep(t, skenario) for t in tr.text]; Xva = [prep(t, skenario) for t in va.text]
    best = None; t0_all = time.time()
    for ng, C, mf in itertools.product([(1, 1), (1, 2)], [0.1, 1, 10, 100], [20000, None]):
        vec = TfidfVectorizer(ngram_range=ng, max_features=mf, sublinear_tf=True)
        A = vec.fit_transform(Xtr); clf = LinearSVC(C=C, random_state=SEED, max_iter=5000).fit(A, tr.label)
        f = f1_score(va.label, clf.predict(vec.transform(Xva)), average="macro", labels=LABELS)
        if best is None or f > best[0]: best = (f, ng, C, mf)
    f_val, ng, C, mf = best
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=ng, max_features=mf, sublinear_tf=True); A = vec.fit_transform(Xtr)
    clf = LinearSVC(C=C, random_state=SEED, max_iter=5000).fit(A, tr.label); t_train = time.time() - t0
    Xte = [prep(t, skenario) for t in te.text]; t0 = time.time(); pred = clf.predict(vec.transform(Xte)); t_inf = time.time() - t0
    res = {"skenario": skenario, "param_terbaik": {"ngram": list(ng), "C": C, "max_features": mf}, "macro_f1_validasi": f_val,
           "waktu_latih_detik": round(t_train, 2), "waktu_inferensi_500_teks_detik": round(t_inf, 4),
           "waktu_grid_search_detik": round(time.time() - t0_all, 1), "uji_asli": metrics(te.label, pred),
           "ci95_macro_f1_uji": boot_ci(te.label, pred)}
    # E5: subset informal
    inf = te.text.apply(lambda t: any(w in INFORMAL for w in t.split())).values
    res["E5_subset_informal"] = {"n_informal": int(inf.sum()), "macro_f1_informal": f1_score(te.label[inf], pred[inf], average="macro", labels=LABELS),
                                 "n_lainnya": int((~inf).sum()), "macro_f1_lainnya": f1_score(te.label[~inf], pred[~inf], average="macro", labels=LABELS)}
    # E6: gangguan sintetis
    noisy = [add_noise(clean_min(t)) for t in te.text]
    pn = clf.predict(vec.transform([prep(t, skenario) if skenario != "A" else t for t in noisy]))
    res["E6_gangguan_sintetis"] = {"macro_f1": f1_score(te.label, pn, average="macro", labels=LABELS),
                                   "penurunan_vs_asli": res["uji_asli"]["macro_f1"] - f1_score(te.label, pn, average="macro", labels=LABELS)}
    cm = confusion_matrix(te.label, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, rotation=30); ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xlabel("prediksi"); ax.set_ylabel("sebenarnya"); ax.set_title(f"TF-IDF + SVM, Skenario {skenario}")
    plt.tight_layout(); plt.savefig(f"hasil/cm_svm_{skenario}.png", dpi=160); plt.close()
    return res, pred

if __name__ == "__main__":
    tr, va, te = load("train"), load("valid"), load("test")
    out = {}; preds = {}
    for s in ["A", "B", "B_norm", "B_stop"]:
        out[s], preds[s] = run(s, tr, va, te); print(s, round(out[s]["uji_asli"]["macro_f1"], 4))
    out["mcnemar_A_vs_B"] = mcnemar(te.label, preds["A"], preds["B"])
    out["mcnemar_A_vs_B_norm"] = mcnemar(te.label, preds["A"], preds["B_norm"])
    out["mcnemar_A_vs_B_stop"] = mcnemar(te.label, preds["A"], preds["B_stop"])
    json.dump(out, open("hasil/svm_hasil.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k.startswith("mcnemar")}))
