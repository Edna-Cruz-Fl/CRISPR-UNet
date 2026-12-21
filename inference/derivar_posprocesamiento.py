#!/usr/bin/env python3
"""
derivar_posprocesamiento.py
Deriva los parametros del posprocesamiento de CRISPR-UNet usando solo datos
de entrenamiento y validacion (comentario 7 del arbitraje). El conjunto de
prueba no se usa.

PARTE A. Parametros de agrupamiento a partir de los arreglos de ENTRENAMIENTO
  - Intervalo de espaciadores: percentiles de las longitudes de espaciador.
  - Tolerancia de longitud de DR: variacion relativa maxima de cada DR
    respecto a la primera DR de su arreglo (la semilla del agrupamiento).
  - Umbrales de Jaccard: percentil 1 de la similitud de k-mers contra el
    centroide, por separado para arreglos con <= 6 y >= 7 DR.
  Se generan tambien candidatos alternativos (incluidos los del borrador).

PARTE B. Busqueda en malla sobre las predicciones de VALIDACION
  Etapa 1: combinacion de ventanas x TTA x sigma x umbral x filtros de tramos,
           con el agrupamiento del borrador fijo.
  Etapa 2: con la mejor configuracion de la etapa 1, candidatos de
           agrupamiento (espaciadores, tolerancia, Jaccard).
  Criterio de seleccion, fijado de antemano: maximo F1 a nivel de DR
  (solapamiento reciproco >= 0.5, uno a uno; calcular_metricas_v4.py),
  promediado sobre las particiones evaluadas; en empate (< 0.0005) se
  prefiere la configuracion con menos cambios respecto al borrador
  (promedio, sin TTA, sigma 1, umbral 0.5, sin filtros de tramos).
  Las metricas son las de calcular_metricas_v4.py (mismo codigo que la prueba).

PARTE C. Calibracion y PR-AUC por nucleotido en validacion, por configuracion
  de inferencia (comentario 14).

ESTRUCTURA ESPERADA
  <dir_particiones>/<particion>/{val_sequences.fasta, val_masks.fasta, train_ids.txt}
  <dir_particiones>/regiones_genero.tsv
  <dir_pred>/<particion>_<promedio|centro>[_tta]/prob_val_sequences.npz

SALIDAS (--out_dir; todas sirven como datos de figuras)
  referencia_espaciadores.tsv, referencia_arreglos.tsv, parametros_derivados.json
  malla_etapa1.tsv, malla_etapa2.tsv, sensibilidad_umbral.tsv
  calibracion_val.tsv, pr_auc_val.tsv, seleccion_final.json, resumen.txt

Autora: Edna Cruz
Fecha: 2026-10-12
"""

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from calcular_metricas_v4 import (cargar_gt_arrays, cargar_gt_repeats, cargar_mascaras,
                                  evaluar_conjunto)
from crispr_unet_predict import (agrupar_en_arreglos, bloques_desde_prediccion,
                                 codificar_secuencia, filtrar_tramos, leer_fasta,
                                 similitud_grupo)

BORRADOR = dict(spacer_min=20, spacer_max=120, dr_len_tol_pct=0.15,
                sim_small=0.65, sim_large=0.50)
MALLA_SIGMA = [0.0, 1.0, 2.0]
MALLA_UMBRAL = [0.4, 0.5, 0.6]
MALLA_TRAMOS = [(1, 1), (2, 2), (3, 3)]
UMBRALES_FINOS = [round(x, 2) for x in np.arange(0.20, 0.81, 0.05)]
N_BINS = 1000


# =============================================================================
# Parte A
# =============================================================================

def arreglos_entrenamiento(repeats_csv, regiones_tsv, train_ids, kmer_k):
    reg = pd.read_csv(regiones_tsv, sep="\t")
    reg = reg[reg["region_id"].isin(train_ids)]
    rep = pd.read_csv(repeats_csv, usecols=["assembly_id", "contig_id", "array_id",
                                             "start", "end", "length", "sequence"])
    rep = rep.merge(reg[["assembly_id", "contig_id", "region_start", "region_end"]],
                    on=["assembly_id", "contig_id"])
    rep = rep[(rep["start"] >= rep["region_start"]) & (rep["end"] <= rep["region_end"])]
    rep = rep.drop_duplicates(["array_id", "start"]).sort_values(["array_id", "start"])

    filas, espaciadores = [], []
    for aid, g in rep.groupby("array_id", sort=False):
        lon = g["length"].to_numpy()
        ini, fin = g["start"].to_numpy(), g["end"].to_numpy()
        esp = ini[1:] - fin[:-1] - 1
        espaciadores.extend(esp.tolist())
        sim, _ = similitud_grupo(g["sequence"].str.upper().tolist(), kmer_k)
        filas.append(dict(array_id=aid, n_drs=len(g), dr_len_semilla=int(lon[0]),
                          var_rel_max=float(np.max(np.abs(lon - lon[0])) / lon[0]),
                          esp_min=int(esp.min()) if len(esp) else np.nan,
                          esp_max=int(esp.max()) if len(esp) else np.nan,
                          sim_jaccard=sim))
    return pd.DataFrame(filas), np.array(espaciadores)


def derivar_parametros(arr, esp, dr_mediana):
    p = lambda x, q: float(np.percentile(x, q))
    chico = arr.loc[(arr["n_drs"] >= 2) & (arr["n_drs"] <= 6), "sim_jaccard"]
    grande = arr.loc[arr["n_drs"] >= 7, "sim_jaccard"]
    der = dict(
        n_arreglos=len(arr), n_espaciadores=len(esp),
        esp_p0_05=p(esp, 0.05), esp_p0_5=p(esp, 0.5), esp_mediana=p(esp, 50),
        esp_p99_5=p(esp, 99.5), esp_p99_95=p(esp, 99.95), esp_min=int(esp.min()),
        esp_max=int(esp.max()),
        var_dr_p99=p(arr["var_rel_max"], 99), var_dr_p99_9=p(arr["var_rel_max"], 99.9),
        sim_p1_chico=p(chico, 1), sim_p1_grande=p(grande, 1),
        frac_chico_sobre_umbral_borrador=float((chico >= BORRADOR["sim_small"]).mean()),
        frac_grande_sobre_umbral_borrador=float((grande >= BORRADOR["sim_large"]).mean()),
        dr_mediana=dr_mediana,
    )
    # Candidatos
    esp_min_der = int(math.floor(der["esp_p0_05"]))
    esp_max_p = int(math.ceil(der["esp_p99_95"]))
    esp_max_1dr = int(math.ceil(2 * der["esp_mediana"] + dr_mediana))   # tolera 1 DR omitida
    der["candidatos"] = dict(
        espaciadores={"derivado": (esp_min_der, esp_max_p),
                      "derivado_1dr_omitida": (esp_min_der, max(esp_max_p, esp_max_1dr)),
                      "borrador": (BORRADOR["spacer_min"], BORRADOR["spacer_max"])},
        tolerancia={"derivado": round(math.ceil(der["var_dr_p99"] * 100) / 100, 2),
                    "borrador": BORRADOR["dr_len_tol_pct"]},
        jaccard={"derivado": (round(math.floor(der["sim_p1_chico"] * 100) / 100, 2),
                              round(math.floor(der["sim_p1_grande"] * 100) / 100, 2)),
                 "borrador": (BORRADOR["sim_small"], BORRADOR["sim_large"])},
    )
    return der


# =============================================================================
# Parte B
# =============================================================================

class Particion:
    def __init__(self, nombre, base, gt_rep, gt_arr):
        self.nombre = nombre
        self.seqs, self.cods, self.id_map = {}, {}, []
        for cid, _, seq in leer_fasta(str(base / nombre / "val_sequences.fasta")):
            self.seqs[cid] = seq
            self.cods[cid] = codificar_secuencia(seq)
            p = cid.split("|")
            self.id_map.append((p[0], p[1], p[2], int(p[3].split("-")[0])))
        self.mascaras = cargar_mascaras(str(base / nombre / "val_masks.fasta"))
        self.gt_rep, self.gt_arr = gt_rep, gt_arr

    def evaluar(self, probs, sigma, umbral, tramos, agr):
        drs, arrs = defaultdict(list), defaultdict(list)
        for cid, prob in probs.items():
            pr = prob.astype(np.float32)
            if sigma > 0:
                pr = gaussian_filter1d(pr, sigma=sigma)
            pred = filtrar_tramos(pr >= umbral, tramos[0], tramos[1])
            bl = bloques_desde_prediccion(pred, self.cods[cid], self.seqs[cid], agr.min_dr_len)
            bl = [b for b in bl if b["frac_n"] <= agr.max_n_frac]
            validos, _, _ = agrupar_en_arreglos(bl, agr)
            rid = cid.split("|")[0]
            for g, _, _ in validos:
                arrs[rid].append((g[0]["inicio"] + 1, g[-1]["fin"] + 1))
                drs[rid].extend((b["inicio"] + 1, b["fin"] + 1) for b in g)
        r, _ = evaluar_conjunto(drs, arrs, self.mascaras, self.id_map,
                                self.gt_rep, self.gt_arr)
        return r


def agrupamiento(espaciadores, tol, jac, min_drs, kmer_k=7, n_corte=6):
    return SimpleNamespace(spacer_min=espaciadores[0], spacer_max=espaciadores[1],
                           dr_len_tol_pct=tol, sim_small=jac[0], sim_large=jac[1],
                           min_drs=min_drs, kmer_k=kmer_k, n_drs_corte=n_corte,
                           min_dr_len=20, max_n_frac=0.10)


def cargar_probs(ruta):
    with np.load(ruta) as z:
        return {k: z[k] for k in z.files}


def complejidad(fila):
    """Distancia a la configuracion del borrador (en empate se cambia solo si mejora)."""
    cambios = (int(bool(fila["tta"])) + int(fila["combinar"] != "promedio")
               + int(fila["sigma"] != 1.0) + int(fila["min_one_run"] != 1)
               + int(fila["min_zero_run"] != 1) + int(fila["umbral"] != 0.5))
    return (cambios, abs(fila["umbral"] - 0.5))


def elegir(df, clave_grupo):
    m = df.groupby(clave_grupo, as_index=False)["f1_dr"].mean()
    mejor = m["f1_dr"].max()
    cand = m[m["f1_dr"] >= mejor - 0.0005].copy()
    if "combinar" in cand.columns:
        cand["_c"] = cand.apply(complejidad, axis=1)
        cand = cand.sort_values(["_c", "f1_dr"], ascending=[True, False])
    return cand.iloc[0].drop(labels=["_c"], errors="ignore").to_dict(), mejor


# =============================================================================
# Parte C
# =============================================================================

def calibracion(probs, part):
    h_pos = np.zeros(N_BINS, np.int64)
    h_neg = np.zeros(N_BINS, np.int64)
    for cid, p in probs.items():
        m = part.mascaras[cid.split("|")[0]]
        v = m != 2
        b = np.minimum((p.astype(np.float32) * N_BINS).astype(np.int64), N_BINS - 1)
        h_pos += np.bincount(b[v & (m == 1)], minlength=N_BINS)
        h_neg += np.bincount(b[v & (m == 0)], minlength=N_BINS)
    tp, fp = np.cumsum(h_pos[::-1]), np.cumsum(h_neg[::-1])
    prec, rec = tp / np.maximum(tp + fp, 1), tp / max(h_pos.sum(), 1)
    ap = float(np.sum((rec - np.concatenate([[0], rec[:-1]])) * prec))
    # Diagrama de fiabilidad en 10 intervalos
    filas = []
    centros = (np.arange(N_BINS) + 0.5) / N_BINS
    for k in range(10):
        sl = slice(k * N_BINS // 10, (k + 1) * N_BINS // 10)
        n = h_pos[sl].sum() + h_neg[sl].sum()
        filas.append(dict(intervalo=f"{k / 10:.1f}-{(k + 1) / 10:.1f}", n_posiciones=int(n),
                          prob_media=float(np.sum(centros[sl] * (h_pos[sl] + h_neg[sl])) / max(n, 1)),
                          frac_dr_observada=float(h_pos[sl].sum() / max(n, 1))))
    n_tot = h_pos.sum() + h_neg.sum()
    ece = sum(f["n_posiciones"] / n_tot * abs(f["prob_media"] - f["frac_dr_observada"])
              for f in filas)
    return ap, filas, float(ece)


# =============================================================================
# Principal
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir_particiones", required=True)
    ap.add_argument("--dir_pred", required=True)
    ap.add_argument("--repeats_csv", required=True)
    ap.add_argument("--arrays_csv", required=True)
    ap.add_argument("--particiones", nargs="+", default=["aleatoria", "genero"])
    ap.add_argument("--particion_ref", default="aleatoria",
                    help="Particion cuyo entrenamiento define los parametros de la parte A")
    ap.add_argument("--min_drs", type=int, default=3)
    ap.add_argument("--out_dir", default="derivacion_posproceso")
    a = ap.parse_args()

    base, out = Path(a.dir_particiones), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    resumen = []

    def log(t=""):
        print(t, flush=True)
        resumen.append(t)

    t0 = time.time()
    # ---------------- Parte A ----------------
    log("=" * 70)
    log("PARTE A. Parametros de agrupamiento desde los arreglos de entrenamiento")
    der_todas = {}
    for part in a.particiones:
        ids = set((base / part / "train_ids.txt").read_text().split())
        arr, esp = arreglos_entrenamiento(a.repeats_csv, base / "regiones_genero.tsv", ids, 7)
        dr_med = float(pd.read_csv(a.repeats_csv, usecols=["length"])["length"].median())
        der = derivar_parametros(arr, esp, dr_med)
        der_todas[part] = der
        arr.assign(particion=part).to_csv(out / f"referencia_arreglos_{part}.tsv",
                                          sep="\t", index=False)
        vc = pd.Series(esp).value_counts().sort_index()
        pd.DataFrame({"longitud": vc.index, "n": vc.values, "particion": part}).to_csv(
            out / f"referencia_espaciadores_{part}.tsv", sep="\t", index=False)
        log(f"  {part}: {der['n_arreglos']:,} arreglos, {der['n_espaciadores']:,} espaciadores")
        log(f"    espaciadores P0.05={der['esp_p0_05']:.0f} mediana={der['esp_mediana']:.0f} "
            f"P99.95={der['esp_p99_95']:.0f} (min {der['esp_min']}, max {der['esp_max']})")
        log(f"    variacion relativa de DR P99={der['var_dr_p99']:.3f}")
        log(f"    Jaccard P1: <=6 DR {der['sim_p1_chico']:.3f} | >=7 DR {der['sim_p1_grande']:.3f}"
            f"  (fraccion que pasa el umbral del borrador: "
            f"{der['frac_chico_sobre_umbral_borrador']:.3f} / "
            f"{der['frac_grande_sobre_umbral_borrador']:.3f})")
        log(f"    candidatos: {der['candidatos']}")
    with open(out / "parametros_derivados.json", "w") as fh:
        json.dump(der_todas, fh, indent=2)
    cand = der_todas[a.particion_ref]["candidatos"]

    # ---------------- Datos de validacion ----------------
    gt_rep, gt_arr = cargar_gt_repeats(a.repeats_csv), cargar_gt_arrays(a.arrays_csv)
    parts = {p: Particion(p, base, gt_rep, gt_arr) for p in a.particiones}
    configs = []
    for p in a.particiones:
        for comb, tta in itertools.product(["promedio", "centro"], [False, True]):
            d = Path(a.dir_pred) / f"{p}_{comb}{'_tta' if tta else ''}"
            f = d / "prob_val_sequences.npz"
            if f.exists():
                configs.append((p, comb, tta, f))
    log(f"\nConfiguraciones de inferencia encontradas: {len(configs)}")

    # ---------------- Parte C ----------------
    log("\nPARTE C. PR-AUC y calibracion por nucleotido (validacion)")
    filas_cal, filas_ap = [], []
    probs_cache = {}
    for p, comb, tta, f in configs:
        probs = cargar_probs(f)
        probs_cache[(p, comb, tta)] = probs
        apv, cal, ece = calibracion(probs, parts[p])
        filas_ap.append(dict(particion=p, combinar=comb, tta=tta, pr_auc_nt=apv, ece=ece))
        filas_cal += [dict(particion=p, combinar=comb, tta=tta, **c) for c in cal]
        log(f"  {p:<9} {comb:<8} tta={str(tta):<5} PR-AUC {apv:.4f} | ECE {ece:.4f}")
    pd.DataFrame(filas_ap).to_csv(out / "pr_auc_val.tsv", sep="\t", index=False)
    pd.DataFrame(filas_cal).to_csv(out / "calibracion_val.tsv", sep="\t", index=False)

    # ---------------- Parte B, etapa 1 ----------------
    log("\nPARTE B. Etapa 1: inferencia y suavizado (agrupamiento del borrador)")
    agr_borr = agrupamiento(cand["espaciadores"]["borrador"], cand["tolerancia"]["borrador"],
                            cand["jaccard"]["borrador"], a.min_drs)
    filas = []
    for (p, comb, tta), probs in probs_cache.items():
        for sg, um, tr in itertools.product(MALLA_SIGMA, MALLA_UMBRAL, MALLA_TRAMOS):
            r = parts[p].evaluar(probs, sg, um, tr, agr_borr)
            filas.append(dict(particion=p, combinar=comb, tta=tta, sigma=sg, umbral=um,
                              min_one_run=tr[0], min_zero_run=tr[1], **{
                                  k: r[k] for k in ["f1_nt", "mcc_nt", "prec_dr", "rec_dr",
                                                    "f1_dr", "f1_dr_s1nt", "f1_locus",
                                                    "prec_arr", "rec_arr", "f1_arr",
                                                    "f1_arr_laxo"]}))
        log(f"  {p} {comb} tta={tta}: mejor F1_DR "
            f"{max(f['f1_dr'] for f in filas if f['particion'] == p and f['combinar'] == comb and f['tta'] == tta):.4f}")
    e1 = pd.DataFrame(filas)
    e1.to_csv(out / "malla_etapa1.tsv", sep="\t", index=False, float_format="%.5f")
    clave = ["combinar", "tta", "sigma", "umbral", "min_one_run", "min_zero_run"]
    sel1, f1m = elegir(e1, clave)
    ref = e1[(e1.combinar == "promedio") & (~e1.tta) & (e1.sigma == 1.0) & (e1.umbral == 0.5)
             & (e1.min_one_run == 1)]
    log(f"  Seleccion etapa 1: {sel1}  (F1_DR medio {sel1['f1_dr']:.4f})")
    if len(ref):
        log(f"  Referencia borrador (promedio, sin TTA, sigma 1, umbral 0.5, sin filtros): "
            f"F1_DR medio {ref['f1_dr'].mean():.4f}")

    # Sensibilidad al umbral con el resto de la seleccion
    sens = []
    for p in a.particiones:
        probs = probs_cache.get((p, sel1["combinar"], bool(sel1["tta"])))
        if probs is None:
            continue
        for um in UMBRALES_FINOS:
            r = parts[p].evaluar(probs, sel1["sigma"], um,
                                 (int(sel1["min_one_run"]), int(sel1["min_zero_run"])), agr_borr)
            sens.append(dict(particion=p, umbral=um, f1_nt=r["f1_nt"], f1_dr=r["f1_dr"],
                             f1_dr_s1nt=r["f1_dr_s1nt"], f1_locus=r["f1_locus"],
                             prec_dr=r["prec_dr"], rec_dr=r["rec_dr"], f1_arr=r["f1_arr"]))
    pd.DataFrame(sens).to_csv(out / "sensibilidad_umbral.tsv", sep="\t", index=False,
                              float_format="%.5f")

    # ---------------- Parte B, etapa 2 ----------------
    log("\nPARTE B. Etapa 2: agrupamiento (con la seleccion de la etapa 1)")
    filas = []
    for (ne, e), (nt, t), (nj, j) in itertools.product(cand["espaciadores"].items(),
                                                       cand["tolerancia"].items(),
                                                       cand["jaccard"].items()):
        agr = agrupamiento(e, t, j, a.min_drs)
        for p in a.particiones:
            probs = probs_cache.get((p, sel1["combinar"], bool(sel1["tta"])))
            if probs is None:
                continue
            r = parts[p].evaluar(probs, sel1["sigma"], sel1["umbral"],
                                 (int(sel1["min_one_run"]), int(sel1["min_zero_run"])), agr)
            filas.append(dict(particion=p, espaciadores=ne, spacer_min=e[0], spacer_max=e[1],
                              tolerancia=nt, dr_len_tol_pct=t, jaccard=nj, sim_small=j[0],
                              sim_large=j[1], f1_nt=r["f1_nt"], prec_dr=r["prec_dr"],
                              rec_dr=r["rec_dr"], f1_dr=r["f1_dr"], f1_dr_s1nt=r["f1_dr_s1nt"],
                              f1_locus=r["f1_locus"], prec_arr=r["prec_arr"],
                              rec_arr=r["rec_arr"], f1_arr=r["f1_arr"],
                              f1_arr_laxo=r["f1_arr_laxo"]))
    e2 = pd.DataFrame(filas)
    e2.to_csv(out / "malla_etapa2.tsv", sep="\t", index=False, float_format="%.5f")
    m2 = e2.groupby(["espaciadores", "tolerancia", "jaccard"], as_index=False)[
        ["f1_dr", "f1_arr"]].mean().sort_values("f1_dr", ascending=False)
    for _, r in m2.iterrows():
        log(f"  esp={r.espaciadores:<22} tol={r.tolerancia:<9} jaccard={r.jaccard:<9} "
            f"F1_DR {r.f1_dr:.4f} | F1_ARR {r.f1_arr:.4f}")
    mejor2 = m2.iloc[0]
    # Empate: preferir los valores del borrador si no hay mejora real
    borr = m2[(m2.espaciadores == "borrador") & (m2.tolerancia == "borrador") &
              (m2.jaccard == "borrador")].iloc[0]
    elegido = borr if mejor2.f1_dr - borr.f1_dr < 0.0005 else mejor2

    final = dict(
        combinar=sel1["combinar"], tta_rc=bool(sel1["tta"]), sigma=float(sel1["sigma"]),
        threshold=float(sel1["umbral"]), min_one_run=int(sel1["min_one_run"]),
        min_zero_run=int(sel1["min_zero_run"]),
        spacer_min=int(cand["espaciadores"][elegido.espaciadores][0]),
        spacer_max=int(cand["espaciadores"][elegido.espaciadores][1]),
        dr_len_tol_pct=float(cand["tolerancia"][elegido.tolerancia]),
        sim_small=float(cand["jaccard"][elegido.jaccard][0]),
        sim_large=float(cand["jaccard"][elegido.jaccard][1]),
        min_drs=a.min_drs, f1_dr_val_medio=float(elegido.f1_dr),
        f1_arr_val_medio=float(elegido.f1_arr),
    )
    with open(out / "seleccion_final.json", "w") as fh:
        json.dump(final, fh, indent=2)
    log("\nSELECCION FINAL")
    for k, v in final.items():
        log(f"  {k}: {v}")
    flags = (f"--combinar {final['combinar']} {'--tta_rc ' if final['tta_rc'] else ''}"
             f"--sigma {final['sigma']} --threshold {final['threshold']} "
             f"--min_one_run {final['min_one_run']} --min_zero_run {final['min_zero_run']} "
             f"--spacer_min {final['spacer_min']} --spacer_max {final['spacer_max']} "
             f"--dr_len_tol_pct {final['dr_len_tol_pct']} --sim_small {final['sim_small']} "
             f"--sim_large {final['sim_large']} --min_drs {final['min_drs']}")
    log(f"\nArgumentos para crispr_unet_predict.py:\n  {flags}")
    log(f"\nTiempo total: {(time.time() - t0) / 60:.1f} min")
    (out / "resumen.txt").write_text("\n".join(resumen) + "\n")


if __name__ == "__main__":
    main()
