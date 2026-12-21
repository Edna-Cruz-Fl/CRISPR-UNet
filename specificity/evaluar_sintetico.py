#!/usr/bin/env python3
"""
evaluar_sintetico.py
Evalua las cinco herramientas en el conjunto sintetico de arreglos con
repeticiones de Markov (construir_sintetico.py), con las funciones de
calcular_metricas_v4.py.

Por herramienta (y por modelo de CRISPR-UNet):
  deteccion_loci  fraccion de arreglos insertados tocados por al menos una
                  repeticion de un arreglo predicho reportable (>= 3 DR)
  rec_dr          fraccion de repeticiones insertadas recuperadas
CRISPR-UNet se resume como media y d.e. de los tres modelos.

ENTRADAS
  --dir_sintetico  salida de construir_sintetico.py
  --dir_pred       carpeta con <herramienta>_drs.tsv y _arrays.tsv
  --tools          ccf crisprdetect pilercr crispridentify crispr_unet_s1 crispr_unet_s2 crispr_unet_s3

SALIDAS (--out_dir; datos de la Figura 6a)
  sintetico_por_herramienta.tsv  una fila por herramienta (y modelo)
  resumen.txt

Autora: Edna Cruz
Fecha: 2026-11-19
"""

import argparse
from pathlib import Path

import pandas as pd

from calcular_metricas_v4 import (cargar_gt_arrays, cargar_gt_repeats, cargar_mascaras,
                                  cargar_predicciones, evaluar_conjunto, leer_id_mapping)

GRUPO = "neg"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir_sintetico", required=True)
    ap.add_argument("--dir_pred", required=True)
    ap.add_argument("--tools", nargs="+", required=True)
    ap.add_argument("--out_dir", default="figuras_datos/sintetico_neg")
    a = ap.parse_args()
    S, out = Path(a.dir_sintetico), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    masks = cargar_mascaras(str(S / f"sintetico_{GRUPO}_masks.fasta"))
    idmap = leer_id_mapping(S / f"id_mapping_{GRUPO}.tsv")
    gt_rep = cargar_gt_repeats(S / f"referencia_repeats_{GRUPO}.csv")
    gt_arr = cargar_gt_arrays(S / f"referencia_arrays_{GRUPO}.csv")

    filas = []
    for t in a.tools:
        drs, arrs = cargar_predicciones(Path(a.dir_pred), t)
        r, _ = evaluar_conjunto(drs, arrs, masks, idmap, gt_rep, gt_arr,
                                por_region=True, min_drs_ref=3)
        es_unet = t.startswith("crispr_unet")
        filas.append(dict(herramienta="crispr_unet" if es_unet else t,
                          semilla=t.split("_s")[-1] if es_unet else "",
                          arreglos=r["n_arrs_real"], deteccion_loci=r["rec_locus"],
                          rec_dr=r["rec_dr"]))
    df = pd.DataFrame(filas)
    df.to_csv(out / "sintetico_por_herramienta.tsv", sep="\t", index=False, float_format="%.5f")

    g = df.groupby("herramienta").agg(arreglos=("arreglos", "first"), modelos=("semilla", "size"),
                                      det=("deteccion_loci", "mean"), det_sd=("deteccion_loci", "std"),
                                      rec=("rec_dr", "mean"), rec_sd=("rec_dr", "std"))
    lineas = ["=" * 70, "CONJUNTO SINTETICO (repeticiones de Markov)", "=" * 70,
              f"{'herramienta':<16}{'arreglos':>9}{'deteccion de loci':>22}{'repeticiones recuperadas':>28}"]
    for h, r in g.iterrows():
        sd = (lambda v: f" ± {v:.3f}" if r["modelos"] > 1 else "")
        lineas.append(f"{h:<16}{int(r['arreglos']):>9}{r['det']:>14.3f}{sd(r['det_sd']):<8}"
                      f"{r['rec']:>20.3f}{sd(r['rec_sd']):<8}")
    texto = "\n".join(lineas)
    print(texto)
    (out / "resumen.txt").write_text(texto + "\n")


if __name__ == "__main__":
    main()
