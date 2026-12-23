"""Lance toutes les experiences et ecrit resultats/tableau.csv."""
import argparse, glob, os
import motmetrics as mm
import numpy as np
import pandas as pd
from tracker import suivre

a = argparse.ArgumentParser()
a.add_argument("--seqs", nargs="+", default=["PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte"])
a.add_argument("--racine", default="MOT15/train")
a.add_argument("--video", action="store_true")
a = a.parse_args()

# nom: (source, options du suivi)
CONFIGS = {
    "labels_code_origine": ("gt", dict(decalage=True)),
    "labels_decalage_corrige": ("gt", dict()),
    "labels_ameliore": ("gt", dict(max_age=10, methode="hongrois")),
    "yolo_base": ("yolo", dict()),
    "yolo_ameliore": ("yolo", dict(max_age=10, methode="hongrois")),
}
METRIQUES = ["mota", "idf1", "precision", "recall", "num_switches",
             "num_fragmentations", "num_false_positives", "num_misses"]


def par_image(fichier):
    if os.path.getsize(fichier) == 0:
        return {}
    d = np.loadtxt(fichier, delimiter=",", ndmin=2)
    return {int(f): d[d[:, 0] == f] for f in np.unique(d[:, 0])}


def distance_iou(a, b):
    """Matrice 1 - IoU (NaN si IoU < 0.5). Boites au format x, y, w, h."""
    a, b = a[:, None, :], b[None, :, :]
    bas = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.clip(bas - np.maximum(a[..., :2], b[..., :2]), 0, None).prod(axis=2)
    iou = inter / (a[..., 2:].prod(axis=2) + b[..., 2:].prod(axis=2) - inter)
    return np.where(iou >= 0.5, 1 - iou, np.nan)


def evaluer(seq_dir, fichier):
    """Toutes les boites annotees sont prises en compte (IoU >= 0.5)."""
    gt, hyp = par_image(os.path.join(seq_dir, "gt", "gt.txt")), par_image(fichier)
    acc = mm.MOTAccumulator(auto_id=True)
    vide = np.empty((0, 10))
    for chemin in sorted(glob.glob(os.path.join(seq_dir, "img1", "*.jpg"))):
        num = int(os.path.splitext(os.path.basename(chemin))[0])
        g, h = gt.get(num, vide), hyp.get(num, vide)
        dist = distance_iou(g[:, 2:6], h[:, 2:6])
        acc.update(g[:, 1].astype(int), h[:, 1].astype(int), dist)
    return mm.metrics.create().compute(acc, metrics=METRIQUES, name="x").iloc[0]


os.makedirs("resultats", exist_ok=True)
tableau = []
for seq in a.seqs:
    seq_dir = os.path.join(a.racine, seq)
    if not os.path.isdir(os.path.join(seq_dir, "img1")):
        print("Sequence absente, ignoree :", seq)
        continue
    for nom, (source, options) in CONFIGS.items():
        det = os.path.join(seq_dir, "gt", "gt.txt") if source == "gt" else f"detections/{seq}.txt"
        if not os.path.exists(det):
            print("Pas de detections (lancer detect_yolo.py) :", det)
            continue
        sortie = f"resultats/{seq}_{nom}.txt"
        n = suivre(seq_dir, det, sortie, video=a.video, **options)
        tableau.append({"sequence": seq, "config": nom, "ids": n, **evaluer(seq_dir, sortie).to_dict()})

t = pd.DataFrame(tableau)
t.to_csv("resultats/tableau.csv", index=False)
print(t.round(3).to_string(index=False))
