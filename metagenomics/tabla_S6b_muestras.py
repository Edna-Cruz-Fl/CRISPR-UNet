#!/usr/bin/env python3
"""
tabla_S6b_muestras.py
Supplementary Table S6b: las diez muestras metagenomicas, con su proyecto,
accesiones del SRA e instrumento. Ninguna cifra se escribe a mano: todas salen
de muestras_accesiones_151226.tsv (consultado en el runinfo del SRA el 15 de
diciembre de 2026).

ENTRADA
  --accesiones  muestras_accesiones_151226.tsv
  --contigs     (opcional) consenso/loci_consenso_metagenomica.tsv, para la
                columna de contigs analizados por muestra; si no se da, esa
                columna no se escribe
SALIDAS
  --out         tabla_S6b.tsv  (y la misma tabla en Markdown en la salida
                estandar, lista para pegar en el manuscrito)
"""
import argparse

import pandas as pd

# El nombre de muestra que usan las tablas de prediccion no es el del SRA.
PROYECTO = {"MCPOMS": "MCPOMS", "CHiMeGut-MX": "CHiMeGut-MX", "NL-PCMC": "NL-PCMC"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accesiones", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = pd.read_csv(a.accesiones, sep="\t")
    t = pd.DataFrame({
        "Sample": m["muestra"],
        "Project": m["proyecto"].map(lambda x: PROYECTO.get(x, x)),
        "BioProject": m["bioproject"],
        "SRA run": m["run_sra"],
        "BioSample": m["biosample"],
        "Library name": m["library_name"],
        "Instrument": m["instrumento"],
        "Layout": m["layout"].str.capitalize(),
        "Mean read length (nt)": m["avg_length"].astype(int),
        "Read pairs": m["spots"].astype(int),
        "Bases": m["bases"].astype(int),
    })
    # Orden de cita en el manuscrito: por proyecto y dentro de el por muestra.
    orden = {"MCPOMS": 0, "CHiMeGut-MX": 1, "NL-PCMC": 2}
    t = (t.assign(_o=t["Project"].map(orden))
         .sort_values(["_o", "Sample"]).drop(columns="_o").reset_index(drop=True))
    t.to_csv(a.out, sep="\t", index=False)

    cols = list(t.columns)
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join("-----" for _ in cols) + " |")
    for _, r in t.iterrows():
        celdas = [f"{r[c]:,}" if isinstance(r[c], (int,)) else str(r[c]) for c in cols]
        print("| " + " | ".join(celdas) + " |")
    print()
    print(f"Muestras: {len(t)} | proyectos: {t['Project'].nunique()} | "
          f"instrumentos: {sorted(t['Instrument'].unique())}")
    print(f"Lecturas totales: {int(t['Read pairs'].sum()):,} pares | "
          f"bases: {int(t['Bases'].sum()):,}")
    print(f"Escrito: {a.out}")


if __name__ == "__main__":
    main()
