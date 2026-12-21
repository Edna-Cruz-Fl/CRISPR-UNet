#!/usr/bin/env python3
"""
train_crispr_unet.py
Entrenamiento de CRISPR-UNet (version revisada para el arbitraje).

Cambios respecto a train_sequnet_v6.py:
  1. Lee los conjuntos de ajuste y validacion ya particionados
     (particiones_y_homologia.py), en lugar de dividir internamente.
  2. Mascaras con tres valores: 0 fondo, 1 DR, 2 excluida. Las posiciones
     con 2 no contribuyen a la perdida ni a las metricas (perdida enmascarada).
  3. Codificacion IUPAC fraccional (crispr_unet_model.py).
  4. Aumento opcional por complemento reverso (--rc_aug).
  5. La ventana final de cada region se alinea al extremo, para que las
     ultimas posiciones tambien se usen.
  6. Validacion sobre TODAS las ventanas (distribucion natural, ~5 % DR),
     no sobre ventanas balanceadas; se reporta PR-AUC y el umbral con mayor
     F1 en validacion.
  7. Seleccion del modelo por la perdida de validacion, con parada temprana.
  8. Arquitectura configurable para el estudio de ablacion; el checkpoint
     guarda pesos y configuracion.
  9. Las secuencias se guardan como indices uint8 y se codifican al vuelo
     (menos memoria que almacenar cada ventana en one-hot).

Uso:
  python train_crispr_unet.py \
      --data_dir particiones/genero \
      --out_dir  runs/genero_completo_s1 --seed 1

Variantes de ablacion (ejemplos):
  --rc_aug                       aumento por complemento reverso
  --sin_dilataciones             d=1 en toda la red
  --norm batch                   BatchNorm en lugar de GroupNorm
  --bloques_cuello 1             cuello de botella con un bloque
  --sin_skip                     sin conexiones de salto
  --arch cnn_plana               linea base sin U-Net
  --max_len 512                  ventana de 512 nt (stride = max_len/2)
  --atencion 1                   una capa de autoatencion en el cuello

Autora: Edna Cruz
Fecha: 2026-10-11
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from crispr_unet_model import (codificar_secuencia, construir_modelo,
                               contar_parametros, TABLA_ONEHOT)

N_BINS = 1000   # histograma de probabilidades para PR-AUC


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def fijar_semilla(seed, determinista=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if determinista:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def leer_fasta(ruta):
    ids, seqs, actual = [], [], []
    with open(ruta) as fh:
        for linea in fh:
            linea = linea.strip()
            if linea.startswith(">"):
                if actual:
                    seqs.append("".join(actual))
                    actual = []
                ids.append(linea[1:].split("|")[0])
            elif linea:
                actual.append(linea)
    if actual:
        seqs.append("".join(actual))
    return ids, seqs


def cargar_conjunto(data_dir, conjunto):
    ids_s, seqs = leer_fasta(os.path.join(data_dir, f"{conjunto}_sequences.fasta"))
    ids_m, masks = leer_fasta(os.path.join(data_dir, f"{conjunto}_masks.fasta"))
    assert ids_s == ids_m, f"Secuencias y mascaras de {conjunto} no coinciden"
    codigos, mascaras = [], []
    for s, m in zip(seqs, masks):
        assert len(s) == len(m), "Longitud de secuencia y mascara distinta"
        codigos.append(codificar_secuencia(s))
        mascaras.append(np.frombuffer(m.encode("ascii"), dtype=np.uint8) - ord("0"))
    return ids_s, codigos, mascaras


def enumerar_ventanas(mascaras, largo, paso):
    """Devuelve (indice_region, inicio, es_positiva) para cada ventana."""
    filas = []
    for i, m in enumerate(mascaras):
        n = len(m)
        if n < largo:
            continue
        inicios = list(range(0, n - largo + 1, paso))
        if inicios[-1] != n - largo:
            inicios.append(n - largo)          # ventana final alineada al extremo
        acum = np.concatenate([[0], np.cumsum(m == 1)])
        for s in inicios:
            filas.append((i, s, int(acum[s + largo] - acum[s] > 0)))
    return np.array(filas, dtype=np.int64)


def balancear(ventanas, pos_ratio, seed):
    rng = np.random.RandomState(seed)
    pos = np.flatnonzero(ventanas[:, 2] == 1)
    neg = np.flatnonzero(ventanas[:, 2] == 0)
    max_pos = min(int(len(neg) * pos_ratio / (1 - pos_ratio)), len(pos))
    max_neg = int(max_pos * (1 - pos_ratio) / pos_ratio)
    sel = np.concatenate([rng.choice(pos, max_pos, replace=False),
                          rng.choice(neg, max_neg, replace=False)])
    rng.shuffle(sel)
    return ventanas[sel], len(pos), len(neg)


class VentanasDataset(Dataset):
    def __init__(self, codigos, mascaras, ventanas, largo, rc_aug=False):
        self.codigos, self.mascaras = codigos, mascaras
        self.ventanas, self.largo, self.rc_aug = ventanas, largo, rc_aug

    def __len__(self):
        return len(self.ventanas)

    def __getitem__(self, k):
        i, s, _ = self.ventanas[k]
        c = self.codigos[i][s:s + self.largo]
        m = self.mascaras[i][s:s + self.largo]
        x = TABLA_ONEHOT[c].T                       # (4, L)
        y = (m == 1).astype(np.float32)
        w = (m != 2).astype(np.float32)             # 0 en posiciones excluidas
        if self.rc_aug and torch.rand(1).item() < 0.5:
            x, y, w = x[::-1, ::-1], y[::-1], w[::-1]
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y))[None],
                torch.from_numpy(np.ascontiguousarray(w))[None])


def perdida_enmascarada(logits, y, w):
    l = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (l * w).sum() / w.sum().clamp(min=1.0)


def metricas_desde_conteos(tp, fp, fn, tn):
    eps = 1e-12
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) + eps
    mcc = (tp * tn - fp * fn) / den
    return dict(precision=float(p), recall=float(r), f1=float(f1), mcc=float(mcc))


def pr_auc_desde_histogramas(h_pos, h_neg):
    """Average precision a partir de histogramas de probabilidad."""
    tp = np.cumsum(h_pos[::-1])
    fp = np.cumsum(h_neg[::-1])
    total_pos = h_pos.sum()
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(total_pos, 1)
    rec_prev = np.concatenate([[0], rec[:-1]])
    ap = float(np.sum((rec - rec_prev) * prec))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    k = int(np.argmax(f1))
    umbral = 1 - (k + 1) / N_BINS     # limite inferior del bin
    return ap, float(f1[k]), umbral


@torch.no_grad()
def evaluar(modelo, loader, device, umbral=0.5):
    modelo.eval()
    perdida_sum, peso_sum = 0.0, 0.0
    tp = fp = fn = tn = 0
    h_pos = np.zeros(N_BINS, dtype=np.int64)
    h_neg = np.zeros(N_BINS, dtype=np.int64)
    for x, y, w in loader:
        x, y, w = x.to(device), y.to(device), w.to(device)
        logits = modelo(x)
        l = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        perdida_sum += (l * w).sum().item()
        peso_sum += w.sum().item()
        prob = torch.sigmoid(logits)
        valido = w > 0
        pred = prob >= umbral
        yb = y > 0.5
        tp += (pred & yb & valido).sum().item()
        fp += (pred & ~yb & valido).sum().item()
        fn += (~pred & yb & valido).sum().item()
        tn += (~pred & ~yb & valido).sum().item()
        b = torch.clamp((prob * N_BINS).long(), max=N_BINS - 1)
        h_pos += torch.bincount(b[valido & yb], minlength=N_BINS).cpu().numpy()
        h_neg += torch.bincount(b[valido & ~yb], minlength=N_BINS).cpu().numpy()
    m = metricas_desde_conteos(tp, fp, fn, tn)
    m["loss"] = perdida_sum / max(peso_sum, 1.0)
    m["pr_auc"], m["f1_max"], m["umbral_f1_max"] = pr_auc_desde_histogramas(h_pos, h_neg)
    m.update(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    # Solo tipos nativos de Python: el checkpoint debe poder cargarse con
    # torch.load(weights_only=True), el valor por defecto desde PyTorch 2.6
    return {k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in m.items()}


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------

def entrenar(args):
    fijar_semilla(args.seed, args.determinista)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stride = args.stride or args.max_len // 2

    cfg_modelo = dict(arch=args.arch, norm=args.norm,
                      dilataciones=not args.sin_dilataciones,
                      bloques_cuello=args.bloques_cuello, skip=not args.sin_skip,
                      atencion=args.atencion, max_len=args.max_len)
    modelo, cfg_modelo = construir_modelo(cfg_modelo)
    modelo = modelo.to(device)
    n_params = contar_parametros(modelo)

    cfg_run = dict(vars(args), stride=stride, device=str(device),
                   n_parametros=n_params, modelo=cfg_modelo)
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump(cfg_run, fh, indent=2, default=list)

    print("=" * 64)
    print(f"  CRISPR-UNet | {args.out_dir}")
    print(f"  Dispositivo: {device} | parametros: {n_params:,}")
    print(f"  Modelo: {cfg_modelo}")
    print(f"  Ventana {args.max_len} | paso {stride} | rc_aug {args.rc_aug} | semilla {args.seed}")
    print("=" * 64)

    t0 = time.time()
    _, cod_tr, msk_tr = cargar_conjunto(args.data_dir, "train")
    _, cod_va, msk_va = cargar_conjunto(args.data_dir, "val")
    print(f"  Regiones: ajuste {len(cod_tr):,} | validacion {len(cod_va):,} "
          f"({time.time() - t0:.0f} s)")

    v_tr = enumerar_ventanas(msk_tr, args.max_len, stride)
    v_tr_bal, n_pos, n_neg = balancear(v_tr, args.pos_ratio, args.seed)
    v_va = enumerar_ventanas(msk_va, args.max_len, stride)
    print(f"  Ventanas de ajuste: {len(v_tr):,} (pos {n_pos:,}, neg {n_neg:,}) "
          f"-> balanceadas {len(v_tr_bal):,}")
    print(f"  Ventanas de validacion (todas): {len(v_va):,} "
          f"({100 * v_va[:, 2].mean():.1f} % con DR)")

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    g = torch.Generator().manual_seed(args.seed)
    dl_tr = DataLoader(VentanasDataset(cod_tr, msk_tr, v_tr_bal, args.max_len, args.rc_aug),
                       batch_size=args.batch, shuffle=True, generator=g, **kw)
    dl_va = DataLoader(VentanasDataset(cod_va, msk_va, v_va, args.max_len, False),
                       batch_size=args.batch, shuffle=False, **kw)

    opt = torch.optim.Adam(modelo.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                       factor=0.5, patience=2)

    ruta_log = os.path.join(args.out_dir, "training_log.tsv")
    ruta_ckpt = os.path.join(args.out_dir, "best.pth")
    cols = ["epoch", "train_loss", "val_loss", "val_precision", "val_recall",
            "val_f1", "val_mcc", "val_pr_auc", "val_f1_max", "val_umbral_f1_max",
            "lr", "seg", "mejor"]
    with open(ruta_log, "w") as fh:
        fh.write("\t".join(cols) + "\n")

    mejor, mejor_ep, sin_mejora = float("inf"), 0, 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        modelo.train()
        suma, nb = 0.0, 0
        for x, y, w in dl_tr:
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            loss = perdida_enmascarada(modelo(x), y, w)
            loss.backward()
            opt.step()
            suma += loss.item()
            nb += 1
        tr_loss = suma / nb
        vm = evaluar(modelo, dl_va, device)
        sched.step(vm["loss"])
        lr = opt.param_groups[0]["lr"]
        es_mejor = vm["loss"] < mejor
        if es_mejor:
            mejor, mejor_ep, sin_mejora = vm["loss"], ep, 0
            torch.save({"state_dict": modelo.state_dict(), "config": cfg_modelo,
                        "epoch": ep, "val": vm,
                        "args": {k: v for k, v in vars(args).items()}}, ruta_ckpt)
        else:
            sin_mejora += 1
        seg = time.time() - t_ep
        with open(ruta_log, "a") as fh:
            fh.write("\t".join(str(v) for v in [
                ep, f"{tr_loss:.6f}", f"{vm['loss']:.6f}", f"{vm['precision']:.6f}",
                f"{vm['recall']:.6f}", f"{vm['f1']:.6f}", f"{vm['mcc']:.6f}",
                f"{vm['pr_auc']:.6f}", f"{vm['f1_max']:.6f}",
                f"{vm['umbral_f1_max']:.3f}", f"{lr:.2e}", f"{seg:.0f}",
                "*" if es_mejor else ""]) + "\n")
        print(f"  ep {ep:2d} | train {tr_loss:.4f} | val {vm['loss']:.4f} | "
              f"F1 {vm['f1']:.4f} | PR-AUC {vm['pr_auc']:.4f} | "
              f"umbral F1max {vm['umbral_f1_max']:.2f} | lr {lr:.1e} | {seg:.0f} s"
              f"{'  *' if es_mejor else ''}")
        if sin_mejora >= args.paciencia:
            print(f"  Parada temprana: {args.paciencia} epocas sin mejora")
            break

    ck = torch.load(ruta_ckpt, map_location=device, weights_only=False)
    resumen = dict(mejor_epoca=mejor_ep, val=ck["val"], n_parametros=n_params,
                   minutos=(time.time() - t0) / 60, modelo=cfg_modelo,
                   seed=args.seed, data_dir=args.data_dir, rc_aug=args.rc_aug)
    with open(os.path.join(args.out_dir, "resumen.json"), "w") as fh:
        json.dump(resumen, fh, indent=2, default=list)
    print(f"  Mejor epoca {mejor_ep} | val loss {mejor:.4f} | "
          f"F1 {ck['val']['f1']:.4f} | PR-AUC {ck['val']['pr_auc']:.4f} | "
          f"{resumen['minutos']:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True,
                    help="Carpeta con train_/val_ sequences.fasta y masks.fasta")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos_ratio", type=float, default=0.5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--stride", type=int, default=None, help="Por defecto max_len/2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--determinista", action="store_true")
    # Ablacion
    ap.add_argument("--rc_aug", action="store_true")
    ap.add_argument("--arch", choices=["unet", "cnn_plana"], default="unet")
    ap.add_argument("--norm", choices=["group", "batch"], default="group")
    ap.add_argument("--sin_dilataciones", action="store_true")
    ap.add_argument("--bloques_cuello", type=int, choices=[0, 1, 3], default=3)
    ap.add_argument("--sin_skip", action="store_true")
    ap.add_argument("--atencion", type=int, default=0)
    entrenar(ap.parse_args())


if __name__ == "__main__":
    main()
