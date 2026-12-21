#!/usr/bin/env python3
"""
tabla3_desempeno_prueba.py
Tabla 3 del manuscrito (seccion 3.3) y filas de CRISPR-UNet de las Tablas
Suplementarias S4a y S4b: desempeno de CRISPR-UNet en los conjuntos de prueba,
media +/- DE (n-1) de las tres semillas por particion.

Las metricas se recalculan a partir de los conteos de cada semilla con las
mismas formulas de calcular_metricas_v4.py (funcion resumir), para no
arrastrar el redondeo a 5 decimales de los TSV.

ENTRADAS (salidas de calcular_metricas_v4.py, como las lee figuras_manuscrito.py)
  <datos>/benchmark/resumen_{aleatoria,genero}_ref3.tsv   referencia >= 3 DR
  <datos>/benchmark/resumen_{aleatoria,genero}_ref0.tsv   referencia completa
  Filas usadas: herramienta = crispr_unet_s1, crispr_unet_s2, crispr_unet_s3.

  Opcional: --metricas metricas_test/ref3 (carpetas <particion>_s<semilla>/
  resumen_benchmark.tsv). Si se da, se comprueba que los conteos coinciden con
  los de benchmark/ y se informa cualquier diferencia.

SALIDAS (en <datos>/tabla3/)
  tabla3_por_semilla.tsv   metricas por semilla, particion y referencia
  tabla3_resumen.tsv       media y DE por particion y referencia
  y en pantalla la Tabla 3 y las filas de S4a/S4b con 4 decimales.

USO
  python tabla3_desempeno_prueba.py --datos figuras_datos --metricas metricas_test/ref3

Autora: Edna Cruz · 2026-12-10
"""

import argparse
import math
from pathlib import Path

import pandas as pd

PARTICIONES = {"aleatoria": "Random", "genero": "Genus-disjoint"}
REFERENCIAS = {"ref3": "reference arrays >= 3 DRs", "ref0": "full reference"}
SEMILLAS = ["crispr_unet_s1", "crispr_unet_s2", "crispr_unet_s3"]
CONTEOS = ["tp_nt", "tn_nt", "fp_nt", "fn_nt", "match_dr", "fp_dr", "fn_dr",
           "tp_pred_arr", "tp_real_arr", "fp_arr", "fn_arr",
           "tp_pred_arr_laxo", "tp_real_arr_laxo", "fp_arr_laxo", "fn_arr_laxo",
           "tp_pred_locus", "tp_real_locus", "n_drs_pred", "n_drs_real",
           "n_arrs_pred", "n_arrs_real", "match_dr_s1nt", "match_dr_s090"]
TABLA3 = [("Nucleotide", "F1-score", "f1_nt"), ("Nucleotide", "MCC", "mcc_nt"),
          ("DR", "Precision", "prec_dr"), ("DR", "Recall", "rec_dr"),
          ("DR", "F1-score", "f1_dr"),
          ("Locus", "Precision", "prec_locus"), ("Locus", "Recall", "rec_locus"),
          ("Locus", "F1-score", "f1_locus"),
          ("Array", "Precision", "prec_arr"), ("Array", "Recall", "rec_arr"),
          ("Array", "F1-score", "f1_arr")]


def div(a, b):
    return a / b if b > 0 else 0.0


def metricas(c):
    """Mismas formulas que resumir() de calcular_metricas_v4.py."""
    r = {}
    tp, tn, fp, fn = c["tp_nt"], c["tn_nt"], c["fp_nt"], c["fn_nt"]
    p, rc = div(tp, tp + fp), div(tp, tp + fn)
    r["f1_nt"] = div(2 * p * rc, p + rc)
    d = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    r["mcc_nt"] = (tp * tn - fp * fn) / d if d > 0 else 0.0
    m = c["match_dr"]
    r["prec_dr"], r["rec_dr"] = div(m, m + c["fp_dr"]), div(m, m + c["fn_dr"])
    r["f1_dr"] = div(2 * r["prec_dr"] * r["rec_dr"], r["prec_dr"] + r["rec_dr"])
    for k in ["1nt", "090"]:
        mk = c[f"match_dr_s{k}"]
        p, rc = div(mk, c["n_drs_pred"]), div(mk, c["n_drs_real"])
        r[f"f1_dr_s{k}"] = div(2 * p * rc, p + rc)
    p, rc = div(c["tp_pred_locus"], c["n_arrs_pred"]), div(c["tp_real_locus"], c["n_arrs_real"])
    r["prec_locus"], r["rec_locus"], r["f1_locus"] = p, rc, div(2 * p * rc, p + rc)
    for suf in ["", "_laxo"]:
        tpp, tpr = c[f"tp_pred_arr{suf}"], c[f"tp_real_arr{suf}"]
        p, rc = div(tpp, tpp + c[f"fp_arr{suf}"]), div(tpr, tpr + c[f"fn_arr{suf}"])
        r[f"prec_arr{suf}"], r[f"rec_arr{suf}"] = p, rc
        r[f"f1_arr{suf}"] = div(2 * p * rc, p + rc)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True, help="carpeta figuras_datos")
    ap.add_argument("--metricas", default=None, help="metricas_test/ref3 (comprobacion opcional)")
    a = ap.parse_args()
    datos = Path(a.datos)
    out = datos / "tabla3"
    out.mkdir(parents=True, exist_ok=True)

    filas = []
    for part in PARTICIONES:
        for ref in REFERENCIAS:
            ruta = datos / "benchmark" / f"resumen_{part}_{ref}.tsv"
            df = pd.read_csv(ruta, sep="\t").set_index("herramienta")
            for sem in SEMILLAS:
                c = df.loc[sem, CONTEOS].astype(int).to_dict()
                filas.append(dict(particion=part, referencia=ref, semilla=sem,
                                  regiones=int(df.loc[sem, "regiones"]),
                                  n_drs_real=c["n_drs_real"], n_arrs_real=c["n_arrs_real"],
                                  **metricas(c)))
            print(f"Leido {ruta}")
    por_sem = pd.DataFrame(filas)
    por_sem.to_csv(out / "tabla3_por_semilla.tsv", sep="\t", index=False, float_format="%.6f")

    cols = [c for c in por_sem.columns if c not in
            ("particion", "referencia", "semilla", "regiones", "n_drs_real", "n_arrs_real")]
    g = por_sem.groupby(["particion", "referencia"])[cols]
    res = g.mean().add_suffix("_media").join(g.std(ddof=1).add_suffix("_de")).reset_index()
    res.to_csv(out / "tabla3_resumen.tsv", sep="\t", index=False, float_format="%.6f")

    if a.metricas:
        print("\nComprobacion contra", a.metricas)
        for part in PARTICIONES:
            for k, sem in enumerate(SEMILLAS, 1):
                ruta = Path(a.metricas) / f"{part}_s{k}" / "resumen_benchmark.tsv"
                if not ruta.exists():
                    print(f"  falta {ruta}")
                    continue
                m = pd.read_csv(ruta, sep="\t").iloc[0]
                b = pd.read_csv(datos / "benchmark" / f"resumen_{part}_ref3.tsv",
                                sep="\t").set_index("herramienta").loc[sem]
                dif = [c for c in CONTEOS if int(m[c]) != int(b[c])]
                print(f"  {part}_s{k}: " + ("conteos identicos" if not dif else f"DIFIEREN {dif}"))

    fmt = lambda r, m: f"{r[m + '_media']:.4f} ± {r[m + '_de']:.4f}"
    idx = res.set_index(["particion", "referencia"])
    print("\nTABLA 3 (referencia >= 3 DR; media ± DE de tres semillas)")
    print(f"{'Level':<11}{'Metric':<11}{'Random partition':<20}{'Genus-disjoint partition'}")
    for nivel, met, col in TABLA3:
        print(f"{nivel:<11}{met:<11}{fmt(idx.loc[('aleatoria', 'ref3')], col):<20}"
              f"{fmt(idx.loc[('genero', 'ref3')], col)}")
    print("\nS4a (CRISPR-UNet, referencia completa): DR F1 | Locus F1 | Array F1")
    for part in PARTICIONES:
        r = idx.loc[(part, "ref0")]
        print(f"  {PARTICIONES[part]:<15} {r['f1_dr_media']:.4f} | {r['f1_locus_media']:.4f} | "
              f"{r['f1_arr_media']:.4f}")
    print("\nS4b (CRISPR-UNet): DR F1 >=1nt (main) | DR F1 RO>=0.9 (main) | legacy array F1 (main) | "
          "DR F1 >=1nt (full) | legacy array F1 (full)")
    for part in PARTICIONES:
        r3, r0 = idx.loc[(part, "ref3")], idx.loc[(part, "ref0")]
        print(f"  {PARTICIONES[part]:<15} {r3['f1_dr_s1nt_media']:.4f} | {r3['f1_dr_s090_media']:.4f} | "
              f"{r3['f1_arr_laxo_media']:.4f} | {r0['f1_dr_s1nt_media']:.4f} | {r0['f1_arr_laxo_media']:.4f}")
    print(f"\nSalidas en {out}")


if __name__ == "__main__":
    main()
