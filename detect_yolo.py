"""Detecte les pietons avec YOLO et ecrit detections/<sequence>.txt (format MOT)."""
import argparse, glob, os, time
from ultralytics import YOLO

a = argparse.ArgumentParser()
a.add_argument("--seqs", nargs="+", default=["PETS09-S2L1", "TUD-Campus", "TUD-Stadtmitte"])
a.add_argument("--racine", default="MOT15/train")
a.add_argument("--modele", default="yolo11n.pt")
a.add_argument("--conf", type=float, default=0.25)
a = a.parse_args()

modele = YOLO(a.modele)
os.makedirs("detections", exist_ok=True)
for seq in a.seqs:
    images = sorted(glob.glob(os.path.join(a.racine, seq, "img1", "*.jpg")))
    if not images:
        print("Sequence absente, ignoree :", seq)
        continue
    lignes, debut = [], time.time()
    for chemin in images:
        num = int(os.path.splitext(os.path.basename(chemin))[0])
        r = modele.predict(chemin, classes=[0], conf=a.conf, verbose=False)[0]   # 0 = person
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            lignes.append(f"{num},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{c:.3f}")
    with open(f"detections/{seq}.txt", "w") as f:
        f.write("\n".join(lignes) + ("\n" if lignes else ""))
    print(f"{seq}: {len(lignes)} detections, {len(images) / (time.time() - debut):.1f} images/s")
