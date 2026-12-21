#!/usr/bin/env python3
"""
tabla5_comparacion_herramientas.py
Tabla 5 del manuscrito (seccion 3.4): comparacion de CRISPR-UNet con
CRISPRCasFinder, CRISPRDetect, CRISPRidentify y PILER-CR en las regiones de
prueba de ambas particiones (arreglos de referencia con >= 3 DR).

Las metricas se recalculan a partir de los conteos con las mismas formulas de
calcular_metricas_v4.py (funcion metricas() de tabla3_desempeno_prueba.py).
CRISPR-UNet: media +/- DE (n-1) de las tres semillas; herramientas externas:
un valor por particion (salida determinista).

ENTRADAS
  <datos>/benchmark/resumen_{aleatoria,genero}_ref3.tsv
  Filas: ccf, crisprdetect, crispridentify, pilercr, crispr_unet_s1..s3

SALIDAS (en <datos>/tabla5/)
  tabla5_por_herramienta.tsv   metricas por herramienta (y semilla) y particion
  tabla5_resumen.tsv           CRISPR-UNet como media y DE; resto, valor unico
  y en pantalla la Tabla 5 con 4 decimales.

USO (desde la carpeta de los scripts)
  python tabla5_comparacion_herramientas.py --datos figuras_datos

Autora: Edna Cruz · 2026-12-12
"""

import argparse
from pathlib import Path

import pandas as pd

from tabla3_desempeno_prueba import CONTEOS, SEMILLAS, metricas

PARTICIONES = {"aleatoria": "Random", "genero": "Genus-disjoint"}
HERRAMIENTAS = {"crispr_unet": "CRISPR-UNet", "crisprdetect": "CRISPRDetect",
                "crispridentify": "CRISPRidentify", "pilercr": "PILER-CR",
                "ccf": "CRISPRCasFinder"}
COLUMNAS = [("NT F1", "f1_nt"), ("MCC", "mcc_nt"),
            ("DR P", "prec_dr"), ("DR R", "rec_dr"), ("DR F1", "f1_dr"),
            ("Locus P", "prec_locus"), ("Locus R", "rec_locus"), ("Locus F1", "f1_locus"),
            ("Array P", "prec_arr"), ("Array R", "rec_arr"), ("Array F1", "f1_arr")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True, help="carpeta figuras_datos")
    a = ap.parse_args()
    datos = Path(a.datos)
    out = datos / "tabla5"
    out.mkdir(parents=True, exist_ok=True)

    filas = []
    for part in PARTICIONES:
        ruta = datos / "benchmark" / f"resumen_{part}_ref3.tsv"
        df = pd.read_csv(ruta, sep="\t").set_index("herramienta")
        for fila in df.index:
            h = "crispr_unet" if fila in SEMILLAS else fila
            if h not in HERRAMIENTAS:
                continue
            c = df.loc[fila, CONTEOS].astype(int).to_dict()
            filas.append(dict(particion=part, herramienta=h, fila=fila,
                              regiones=int(df.loc[fila, "regiones"]),
                              n_arrs_pred=c["n_arrs_pred"], n_arrs_real=c["n_arrs_real"],
                              n_drs_pred=c["n_drs_pred"], n_drs_real=c["n_drs_real"],
                              **metricas(c)))
        print(f"Leido {ruta}")
    por_h = pd.DataFrame(filas)
    por_h.to_csv(out / "tabla5_por_herramienta.tsv", sep="\t", index=False, float_format="%.6f")

    cols = [c for _, c in COLUMNAS] + ["n_arrs_pred"]
    g = por_h.groupby(["particion", "herramienta"])[cols]
    res = g.mean().add_suffix("_media").join(g.std(ddof=1).add_suffix("_de")).reset_index()
    res.to_csv(out / "tabla5_resumen.tsv", sep="\t", index=False, float_format="%.6f")

    idx = res.set_index(["particion", "herramienta"])
    for part, etq in PARTICIONES.items():
        print(f"\nTABLA 5 - {etq} partition (reference arrays >= 3 DRs; "
              f"CRISPR-UNet: mean ± SD of three models)")
        print(f"{'Tool':<16}" + "".join(f"{n:>17}" for n, _ in COLUMNAS) + f"{'Pred. arrays':>14}")
        for h, nombre in HERRAMIENTAS.items():
            r = idx.loc[(part, h)]
            if h == "crispr_unet":
                vals = [f"{r[c + '_media']:.4f} ± {r[c + '_de']:.4f}" for _, c in COLUMNAS]
                n = f"{r['n_arrs_pred_media']:,.0f}"
            else:
                vals = [f"{r[c + '_media']:.4f}" for _, c in COLUMNAS]
                n = f"{int(r['n_arrs_pred_media']):,}"
            print(f"{nombre:<16}" + "".join(f"{v:>17}" for v in vals) + f"{n:>14}")
        ref = por_h[(por_h["particion"] == part)].iloc[0]
        print(f"Reference arrays: {ref['n_arrs_real']:,}; reference DRs: {ref['n_drs_real']:,}; "
              f"regions: {ref['regiones']:,}")
    print(f"\nSalidas en {out}")


if __name__ == "__main__":
    main()
