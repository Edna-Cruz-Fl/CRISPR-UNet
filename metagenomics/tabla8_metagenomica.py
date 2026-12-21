#!/usr/bin/env python3
"""
tabla8_metagenomica.py
Seccion 3.8: Tabla 8 (deteccion, concordancia de espaciadores y recuperacion de
protoespaciadores por herramienta en los contigs metagenomicos), a partir de las
salidas de loci_consenso_metagenomica.py y buscar_espaciadores_uhvdb.py. Ninguna
cifra se toma de un log: todas se recalculan de las tablas.

ENTRADAS
  --arreglos    consenso/loci_consenso_arreglos_metagenomica.tsv
  --loci        consenso/loci_consenso_metagenomica.tsv
  --espaciadores consenso/espaciadores_metagenomica.tsv
  --concordancia consenso/espaciadores_concordancia.tsv
  --aciertos    uhvdb/aciertos_por_herramienta.tsv          (opcional)
  --aciertos_concordancia uhvdb/concordancia_aciertos_resumen.tsv  (opcional)
  --aciertos_virus virus/aciertos_por_herramienta.tsv          (opcional)
  --criterio    estricto | permisivo   (por omision estricto)
SALIDA
  --out         tabla8_resumen.tsv
"""
import argparse

import pandas as pd

HERR = [("crispr_unet", "CRISPR-UNet"), ("ccf", "CRISPRCasFinder"),
        ("crisprdetect", "CRISPRDetect"), ("crispridentify", "CRISPRidentify"),
        ("pilercr", "PILER-CR")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arreglos", required=True)
    ap.add_argument("--loci", required=True)
    ap.add_argument("--espaciadores", required=True)
    ap.add_argument("--concordancia", required=True)
    ap.add_argument("--aciertos")
    ap.add_argument("--aciertos_concordancia")
    ap.add_argument("--aciertos_virus",
                    help="virus/aciertos_por_herramienta.tsv, la busqueda contra los "
                         "contigs virales de las mismas muestras (opcional)")
    ap.add_argument("--criterio", default="estricto", choices=["estricto", "permisivo"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    arr = pd.read_csv(a.arreglos, sep="\t")
    loci = pd.read_csv(a.loci, sep="\t")
    esp = pd.read_csv(a.espaciadores, sep="\t")
    con = pd.read_csv(a.concordancia, sep="\t")
    ac = pd.read_csv(a.aciertos, sep="\t") if a.aciertos else None
    acc = pd.read_csv(a.aciertos_concordancia, sep="\t") if a.aciertos_concordancia else None
    av = pd.read_csv(a.aciertos_virus, sep="\t") if a.aciertos_virus else None

    loci["lista"] = loci["herramientas"].str.split(";")
    ea = esp[esp["en_analisis"]] if "en_analisis" in esp.columns else esp
    analisis = set(loci.loc[loci["confirmado"], "locus"])

    filas = []
    for h, nombre in HERR:
        en = loci["lista"].map(lambda x, h=h: h in x)
        f = {
            "Tool": nombre,
            "Arrays in consensus loci (>= 3 DRs)": int((arr["herramienta"] == h).sum()),
            "DRs": int(arr.loc[arr["herramienta"] == h, "n_drs_halladas"].sum()),
            "Consensus loci": int(en.sum()),
            "Loci in the analysis set": int((en & loci["locus"].isin(analisis)).sum()),
            "Spacers in the analysis set": int((ea["herramienta"] == h).sum()),
        }
        if h == "crispr_unet":
            f["Loci with spacer set identical to CRISPR-UNet (%)"] = None
            f["Median Jaccard index with CRISPR-UNet"] = None
        else:
            g = con[con["herramienta"] == h]
            f["Loci with spacer set identical to CRISPR-UNet (%)"] = (
                round(100 * g["identicos_todos"].mean(), 1) if len(g) else None)
            f["Median Jaccard index with CRISPR-UNet"] = (
                round(g["jaccard"].median(), 4) if len(g) else None)
        if ac is not None and h in set(ac["herramienta"]):
            r = ac[ac["herramienta"] == h].iloc[0]
            f["Spacers with a protospacer hit (%)"] = round(
                100 * r[f"tasa_{a.criterio}_real"], 1)
            f["Shuffled-control hits (%)"] = round(
                100 * r[f"tasa_{a.criterio}_barajado"], 1)
        if av is not None and h in set(av["herramienta"]):
            r = av[av["herramienta"] == h].iloc[0]
            # Conteos y no porcentajes: con 33 a 51 aciertos de 4,439 a 5,418
            # espaciadores, un decimal de porcentaje no distingue las herramientas.
            f["Spacers with a protospacer hit in sample-derived viruses (n)"] = int(
                r[f"aciertos_{a.criterio}_real"])
            f["Spacers searched (n)"] = int(r["espaciadores"])
            f["Shuffled-control hits in sample-derived viruses (n)"] = int(
                r[f"aciertos_{a.criterio}_barajado"])
        if acc is not None and h != "crispr_unet":
            g = acc[(acc["herramienta"] == h) & (acc["criterio"] == a.criterio)]
            # Se recalcula de los conteos y no de prop_identicos, que ya viene
            # redondeada a cuatro decimales: al redondear dos veces, 289/431 =
            # 67.05% quedaba en 67.0 en vez de 67.1 (CRISPRDetect, estricto).
            if len(g) and {"loci", "loci_identicos"} <= set(g.columns) and g["loci"].iloc[0]:
                f["Loci with protospacer set identical to CRISPR-UNet (%)"] = round(
                    100 * g["loci_identicos"].iloc[0] / g["loci"].iloc[0], 1)
            else:
                f["Loci with protospacer set identical to CRISPR-UNet (%)"] = (
                    round(100 * g["prop_identicos"].iloc[0], 1) if len(g) else None)
        elif acc is not None:
            f["Loci with protospacer set identical to CRISPR-UNet (%)"] = None
        filas.append(f)

    t = pd.DataFrame(filas)
    t.to_csv(a.out, sep="\t", index=False)
    print(f"Loci consenso: {len(loci):,}; en el conjunto de analisis: {len(analisis):,}")
    print(f"Espaciadores del conjunto de analisis: {len(ea):,}")
    print(f"Criterio de acierto: {a.criterio}")
    print(t.to_string(index=False))
    print(f"\nEscrito: {a.out}")


if __name__ == "__main__":
    main()
