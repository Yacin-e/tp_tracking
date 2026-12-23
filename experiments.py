"""Detecteur seul + effet de conf, du seuil de distance et de max_age (YOLO)."""
import glob, os
import motmetrics as mm
import numpy as np
import pandas as pd
import tracker

SEQS = ["PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte"]
RACINE = "MOT15/train"
METRIQUES = ["mota", "idf1", "precision", "recall", "num_switches",
             "num_false_positives", "num_misses"]
BASE = dict(conf=0.25, dist=500, max_age=10)
ESSAIS = {"conf": [0.25, 0.4, 0.6], "dist": [500, 2000, 8000], "max_age": [2, 10, 30]}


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


os.makedirs("resultats/exp", exist_ok=True)
detecteur, essais = [], []
for seq in SEQS:
    seq_dir, det = os.path.join(RACINE, seq), f"detections/{seq}.txt"
    d = np.loadtxt(det, delimiter=",", ndmin=2)
    for conf in ESSAIS["conf"]:
        f_det, f_brut = f"resultats/exp/{seq}_det{conf}.txt", f"resultats/exp/{seq}_brut{conf}.txt"
        garde = d[d[:, 6] >= conf]
        np.savetxt(f_det, garde, delimiter=",", fmt="%.3f")
        brut = garde.copy()
        brut[:, 1] = np.arange(len(brut))        # identite unique : seuls P et R ont un sens
        np.savetxt(f_brut, brut, delimiter=",", fmt="%.3f")
        r = evaluer(seq_dir, f_brut)
        detecteur.append({"sequence": seq, "conf": conf, "precision": r["precision"], "recall": r["recall"]})
    for param, valeurs in ESSAIS.items():
        for v in valeurs:
            c = {**BASE, param: v}
            tracker.DIST_MAX = c["dist"]
            sortie = f"resultats/exp/{seq}_{param}{v}.txt"
            n = tracker.suivre(seq_dir, f"resultats/exp/{seq}_det{c['conf']}.txt", sortie,
                               max_age=c["max_age"], methode="hongrois")
            essais.append({"sequence": seq, "varie": param, **c, "ids": n, **evaluer(seq_dir, sortie).to_dict()})

for nom, lignes in [("detecteur_seul", detecteur), ("parametres", essais)]:
    t = pd.DataFrame(lignes)
    t.to_csv(f"resultats/{nom}.csv", index=False)
    print(t.round(3).to_string(index=False), "\n")
