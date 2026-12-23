"""Suivi multi-objets (base: suivi_multiple.py) avec detections = labels ou YOLO."""
import argparse, glob, os
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from KalmanFilter import KalmanFilter

DIST_MAX = 500      # distance au carre sur (x, y, w, h), comme le code du cours
MARGE = 100         # suppression quand l'objet sort de l'image


def lire_detections(fichier):
    """Format MOT: frame,id,x,y,w,h,... -> {frame: [[xc, yc, w, h], ...]}"""
    dets = {}
    if os.path.getsize(fichier) == 0:
        return dets
    for d in np.loadtxt(fichier, delimiter=",", ndmin=2):
        x, y, w, h = d[2:6]
        dets.setdefault(int(d[0]), []).append([int(x + w / 2), int(y + h / 2), int(w), int(h)])
    return dets


def etat(kf):
    return np.asarray(kf.E, dtype=float).ravel()   # x, y, vx, vy, w, h


def associer(dets, pistes, methode):
    """Retourne les couples (indice detection, indice piste)."""
    if not dets or not pistes:
        return []
    P = np.array([etat(p["kf"]).astype(int)[[0, 1, 4, 5]] for p in pistes])
    D = ((np.array(dets)[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
    if methode == "hongrois":
        cout = np.where(D <= DIST_MAX, D, 1e9)
        return [(i, j) for i, j in zip(*linear_sum_assignment(cout)) if D[i, j] <= DIST_MAX]
    couples, pris_d, pris_p = [], set(), set()      # glouton (code du cours)
    for k in np.argsort(D, axis=None, kind="stable"):
        i, j = divmod(int(k), D.shape[1])
        if D[i, j] > DIST_MAX:
            break
        if i not in pris_d and j not in pris_p:
            couples.append((i, j))
            pris_d.add(i)
            pris_p.add(j)
    return couples


def suivre(seq_dir, fichier_det, sortie, max_age=None, methode="glouton",
           decalage=False, video=False, afficher=False):
    """max_age=None : comportement d'origine (pistes jamais oubliees, toutes ecrites).
    max_age=N : piste supprimee apres N images sans detection, seules les pistes
    associees a une detection sont ecrites.
    decalage=True : reproduit le bug d'indice du code fourni."""
    images = sorted(glob.glob(os.path.join(seq_dir, "img1", "*.jpg")))
    if not images:
        raise SystemExit("Aucune image dans " + os.path.join(seq_dir, "img1"))
    dets = lire_detections(fichier_det)
    pistes, prochain_id, lignes, writer = [], 0, [], None

    for chemin in images:
        num = int(os.path.splitext(os.path.basename(chemin))[0])   # 000001.jpg -> 1
        frame = cv2.imread(chemin)
        H, W = frame.shape[:2]
        obs = dets.get(num - 1 if decalage else num, [])

        for p in pistes:
            p["kf"].predict()
            p["age"] += 1

        associees = set()
        for i, j in associer(obs, pistes, methode):
            pistes[j]["kf"].update(np.array(obs[i])[:, None])
            pistes[j]["age"] = 0
            associees.add(i)

        for i, (x, y, w, h) in enumerate(obs):
            if i not in associees:
                pistes.append({"id": prochain_id, "kf": KalmanFilter(0.5, [x, y], [w, h]), "age": 0})
                prochain_id += 1

        def garder(p):
            x, y = etat(p["kf"])[:2]
            dedans = -MARGE <= x <= W + MARGE and -MARGE <= y <= H + MARGE
            return dedans and (max_age is None or p["age"] <= max_age)
        pistes = [p for p in pistes if garder(p)]

        for p in pistes:
            if max_age is not None and p["age"] > 0:
                continue
            x, y, _, _, w, h = etat(p["kf"])
            g, t = x - w / 2, y - h / 2
            lignes.append(f"{num},{p['id']},{g:.1f},{t:.1f},{w:.1f},{h:.1f},1,-1,-1,-1")
            couleur = tuple(int(c) for c in np.random.RandomState(p["id"]).randint(60, 255, 3))
            cv2.rectangle(frame, (int(g), int(t)), (int(g + w), int(t + h)), couleur, 2)
            cv2.putText(frame, f"ID{p['id']}", (int(g), int(t) - 5), cv2.FONT_HERSHEY_PLAIN, 1.2, couleur, 2)
        cv2.putText(frame, f"Frame {num}", (10, 20), cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 2)

        if video:
            if writer is None:
                writer = cv2.VideoWriter(sortie.replace(".txt", ".mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 7, (W, H))
            writer.write(frame)
        if afficher:
            cv2.imshow("suivi", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break

    if writer:
        writer.release()
    if afficher:
        cv2.destroyAllWindows()
    with open(sortie, "w") as f:
        f.write("\n".join(lignes) + ("\n" if lignes else ""))
    return prochain_id


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seq", default="MOT15/train/PETS09-S2L1")
    a.add_argument("--det", help="fichier de detections (defaut: les labels gt/gt.txt)")
    a.add_argument("--max-age", type=int)
    a.add_argument("--methode", choices=["glouton", "hongrois"], default="glouton")
    a.add_argument("--decalage", action="store_true")
    a = a.parse_args()
    os.makedirs("resultats", exist_ok=True)
    n = suivre(a.seq, a.det or os.path.join(a.seq, "gt", "gt.txt"), "resultats/essai.txt",
               a.max_age, a.methode, a.decalage, video=True, afficher=True)
    print("Identites creees :", n)
