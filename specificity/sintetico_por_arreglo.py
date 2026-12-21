#!/usr/bin/env python3
"""
sintetico_por_arreglo.py
Deteccion de cada arreglo sintetico con repeticiones de Markov (locus tocado
por al menos una repeticion predicha) por herramienta, y su relacion con el
numero de copias de la repeticion (4-8). Usa solo salidas ya generadas.

Salidas (--out_dir; datos de la Figura 6b):
  sintetico_deteccion_por_arreglo.tsv   una fila por arreglo y corrida
  sintetico_deteccion_por_ndrs.tsv      deteccion por herramienta y n.o de copias
                                        (CRISPR-UNet: media y d.e. de los tres modelos)
  resumen_por_arreglo.txt

Uso:
  python sintetico_por_arreglo.py --dir_sintetico $S --dir_pred $S/pred \\
      --tools ccf crisprdetect pilercr crispridentify crispr_unet_s1 crispr_unet_s2 crispr_unet_s3 \\
      --out_dir figuras_datos/sintetico_neg

Autora: Edna Cruz
Fecha: 2026-11-19
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir_sintetico", required=True)
    ap.add_argument("--dir_pred", required=True)
    ap.add_argument("--tools", nargs="+", required=True)
    ap.add_argument("--out_dir", default="figuras_datos/sintetico_neg")
    a = ap.parse_args()
    S, out = Path(a.dir_sintetico), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(S / "metadata_sintetico.tsv", sep="\t")

    filas = []
    for t in a.tools:
        f = Path(a.dir_pred) / f"{t}_drs.tsv"
        # Una herramienta sin predicciones escribe una tabla de 1 byte: se trata como vacia
        drs = pd.read_csv(f, sep="\t", usecols=["reg_id", "dr_start", "dr_end"]) \
            if f.exists() and f.stat().st_size > 1 else pd.DataFrame(columns=["reg_id", "dr_start", "dr_end"])
        por_reg = defaultdict(list)
        for r, s, e in drs.itertuples(index=False):
            por_reg[str(r)].append((int(s), int(e)))
        for row in meta.itertuples(index=False):
            toca = any(s <= row.arreglo_fin and e >= row.arreglo_inicio for s, e in por_reg.get(row.id, []))
            filas.append(dict(herramienta="crispr_unet" if t.startswith("crispr_unet") else t,
                              corrida=t, id=row.id, n_drs=row.n_drs, largo_dr=row.largo_dr,
                              detectado=int(toca)))
    df = pd.DataFrame(filas)
    df.to_csv(out / "sintetico_deteccion_por_arreglo.tsv", sep="\t", index=False)

    # Deteccion por corrida y n.o de copias; luego media y d.e. entre corridas
    por_corrida = df.groupby(["herramienta", "corrida", "n_drs"], as_index=False).agg(
        arreglos=("id", "size"), deteccion=("detectado", "mean"))
    tab = por_corrida.groupby(["herramienta", "n_drs"], as_index=False).agg(
        arreglos=("arreglos", "first"), corridas=("corrida", "size"),
        deteccion=("deteccion", "mean"), deteccion_sd=("deteccion", "std"))
    tab.to_csv(out / "sintetico_deteccion_por_ndrs.tsv", sep="\t", index=False, float_format="%.4f")

    lineas = ["DETECCION POR NUMERO DE COPIAS DE LA REPETICION", "",
              "arreglos por n.o de copias: " + ", ".join(
                  f"{k}: {v}" for k, v in meta["n_drs"].value_counts().sort_index().items()), ""]
    for h, g in tab.groupby("herramienta"):
        vals = " | ".join(f"{int(k)}: {v:.3f}" + (f" ± {sd:.3f}" if c > 1 else "")
                          for k, v, sd, c in zip(g.n_drs, g.deteccion, g.deteccion_sd, g.corridas))
        lineas.append(f"  {h:<16} {vals}")
    texto = "\n".join(lineas)
    print(texto)
    (out / "resumen_por_arreglo.txt").write_text(texto + "\n")


if __name__ == "__main__":
    main()
