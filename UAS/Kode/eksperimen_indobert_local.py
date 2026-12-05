"""Versi lokal GPU dari eksperimen_indobert_colab.ipynb.

Menjalankan IndoBERT untuk Skenario A dan B, 3 seed, lalu menyimpan
hasil, prediksi, ringkasan, dan uji McNemar ke folder hasil/.
"""
import os
os.environ["HF_HOME"] = r"D:\hf_cache\huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

import eksperimen_svm as svm

MODEL = "indobenchmark/indobert-base-p1"
LABELS = svm.LABELS
L2I = {label: i for i, label in enumerate(LABELS)}
SEEDS = [42, 43, 44]
MAX_LEN = 128
LR = 2e-5
BS = 16
EPOCHS = 4

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True
print(f"device={device}", flush=True)
if device == "cuda":
    print(torch.cuda.get_device_name(0), flush=True)

tr, va, te = svm.load("train"), svm.load("valid"), svm.load("test")
os.makedirs("hasil", exist_ok=True)


def prep_bert(text, skenario):
    text = svm.clean_min(text)
    if skenario == "A":
        return text
    return " ".join(svm.KAMUS.get(word, word) for word in text.split())


tok = AutoTokenizer.from_pretrained(MODEL)
lens = [len(tok(prep_bert(text, "A"))["input_ids"]) for text in tr.text]
meta = {
    "model": MODEL,
    "max_len": MAX_LEN,
    "batch_size": BS,
    "epochs": EPOCHS,
    "lr": LR,
    "seeds": SEEDS,
    "token_mean": round(float(np.mean(lens)), 2),
    "token_p95": int(np.percentile(lens, 95)),
    "token_max": int(max(lens)),
    "truncated_pct": round(float(100 * np.mean(np.array(lens) > MAX_LEN)), 2),
}
print("meta:", meta, flush=True)


def encode(texts):
    return tok(list(texts), truncation=True, max_length=MAX_LEN)


def make_loader(enc, labels, shuffle, batch_size):
    items = [
        {
            "input_ids": enc["input_ids"][i],
            "attention_mask": enc["attention_mask"][i],
            "labels": L2I[labels[i]],
        }
        for i in range(len(enc["input_ids"]))
    ]

    def collate(batch):
        max_len = max(len(item["input_ids"]) for item in batch)

        def pad(key, value):
            return torch.tensor(
                [item[key] + [value] * (max_len - len(item[key])) for item in batch]
            )

        return {
            "input_ids": pad("input_ids", tok.pad_token_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": torch.tensor([item["labels"] for item in batch]),
        }

    return DataLoader(items, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    predictions = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
        predictions += logits.argmax(-1).cpu().tolist()
    return np.array([LABELS[i] for i in predictions])


def train_eval(skenario, seed, enc_tr, enc_va, enc_te):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    loader_tr = make_loader(enc_tr, tr.label.tolist(), True, BS)
    loader_va = make_loader(enc_va, va.label.tolist(), False, 64)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=3
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader_tr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * steps), steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_f1 = -1.0
    best_state = None
    train_start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        epoch_start = time.time()
        for batch in loader_tr:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        val_f1 = f1_score(
            va.label, predict(model, loader_va), average="macro", labels=LABELS
        )
        print(
            f"  {skenario} seed {seed} epoch {epoch + 1}: "
            f"val macro F1 {val_f1:.4f} ({time.time() - epoch_start:.1f}s)",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    train_seconds = time.time() - train_start
    model.load_state_dict(best_state)
    loader_te = make_loader(enc_te, te.label.tolist(), False, 64)
    infer_start = time.time()
    pred = predict(model, loader_te)
    infer_seconds = time.time() - infer_start

    result = {
        "seed": seed,
        "macro_f1_validasi": float(best_f1),
        "waktu_latih_detik": round(train_seconds, 1),
        "waktu_inferensi_500_teks_detik": round(infer_seconds, 3),
        "uji_asli": svm.metrics(te.label, pred),
    }

    informal = te.text.apply(
        lambda text: any(word in svm.INFORMAL for word in text.split())
    ).values
    result["E5"] = {
        "n_informal": int(informal.sum()),
        "macro_f1_informal": float(
            f1_score(te.label[informal], pred[informal], average="macro", labels=LABELS)
        ),
        "n_lainnya": int((~informal).sum()),
        "macro_f1_lainnya": float(
            f1_score(te.label[~informal], pred[~informal], average="macro", labels=LABELS)
        ),
    }

    noisy = [svm.add_noise(svm.clean_min(text)) for text in te.text]
    noisy_input = [
        prep_bert(text, skenario) if skenario == "B" else text for text in noisy
    ]
    pred_noisy = predict(model, make_loader(encode(noisy_input), te.label.tolist(), False, 64))
    result["E6"] = {
        "macro_f1": float(
            f1_score(te.label, pred_noisy, average="macro", labels=LABELS)
        )
    }
    result["E6"]["penurunan_vs_asli"] = (
        result["uji_asli"]["macro_f1"] - result["E6"]["macro_f1"]
    )

    del model, optimizer, scaler, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return result, pred


hasil_path = "hasil/indobert_hasil.json"
hasil = {}
if os.path.exists(hasil_path):
    with open(hasil_path, encoding="utf-8") as handle:
        hasil = json.load(handle).get("hasil", {})

preds = {}
for skenario in ["A", "B"]:
    print(f"menyiapkan skenario {skenario}", flush=True)
    enc_tr = encode([prep_bert(text, skenario) for text in tr.text])
    enc_va = encode([prep_bert(text, skenario) for text in va.text])
    enc_te = encode([prep_bert(text, skenario) for text in te.text])
    hasil.setdefault(skenario, [])
    done = {row["seed"] for row in hasil[skenario]}
    for seed in SEEDS:
        pred_path = f"hasil/indobert_pred_{skenario}_{seed}.csv"
        if seed in done:
            print(f"  lewati {skenario} seed {seed} (sudah ada)", flush=True)
            preds[(skenario, seed)] = pd.read_csv(pred_path)["pred"].tolist()
            continue
        print(f"  mulai {skenario} seed {seed}", flush=True)
        result, pred = train_eval(skenario, seed, enc_tr, enc_va, enc_te)
        hasil[skenario].append(result)
        preds[(skenario, seed)] = pred
        with open(hasil_path, "w", encoding="utf-8") as handle:
            json.dump(
                {"meta": meta, "hasil": hasil},
                handle,
                indent=2,
                ensure_ascii=False,
            )
        pd.DataFrame(
            {"text": te.text, "label": te.label, "pred": pred}
        ).to_csv(pred_path, index=False)
        print(
            f"  selesai {skenario} seed {seed}: "
            f"test macro F1 {result['uji_asli']['macro_f1']:.4f}",
            flush=True,
        )

rows = []
for skenario in ["A", "B"]:
    rows_for = hasil[skenario]
    getter = lambda func: np.array([func(row) for row in rows_for])
    metrics = [
        ("accuracy", lambda row: row["uji_asli"]["accuracy"]),
        ("macro_f1", lambda row: row["uji_asli"]["macro_f1"]),
        ("f1_positif", lambda row: row["uji_asli"]["f1_per_kelas"]["positive"]),
        ("f1_netral", lambda row: row["uji_asli"]["f1_per_kelas"]["neutral"]),
        ("f1_negatif", lambda row: row["uji_asli"]["f1_per_kelas"]["negative"]),
        ("E5_informal", lambda row: row["E5"]["macro_f1_informal"]),
        ("E5_lainnya", lambda row: row["E5"]["macro_f1_lainnya"]),
        ("E6_penurunan", lambda row: row["E6"]["penurunan_vs_asli"]),
        ("waktu_latih_detik", lambda row: row["waktu_latih_detik"]),
        ("waktu_inferensi_detik", lambda row: row["waktu_inferensi_500_teks_detik"]),
    ]
    for name, func in metrics:
        values = getter(func)
        rows.append(
            {
                "skenario": skenario,
                "metrik": name,
                "rata2": round(float(values.mean()), 4),
                "sd": round(float(values.std(ddof=1)), 4),
            }
        )

ringkas = pd.DataFrame(rows)
ringkas.to_csv("hasil/indobert_ringkasan.csv", index=False)
print(ringkas.to_string(index=False), flush=True)

svm_preds = {
    skenario: pd.read_csv(f"hasil/svm_pred_{skenario}.csv")["pred"].tolist()
    for skenario in ["A", "B"]
}
mcnemar = {}
for skenario in ["A", "B"]:
    mcnemar[skenario] = svm.mcnemar(
        te.label, preds[(skenario, 42)], svm_preds[skenario]
    )
with open("hasil/mcnemar_indobert_vs_svm.json", "w", encoding="utf-8") as handle:
    json.dump(mcnemar, handle, indent=2)
print("McNemar IndoBERT vs SVM:", mcnemar, flush=True)
