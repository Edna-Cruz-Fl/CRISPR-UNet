#!/usr/bin/env python3
"""
tabla8_genomas_recientes.py
Seccion 3.7: Tabla 8 (arreglos y loci consenso por herramienta en los 20
genomas recientes), a partir de las salidas de loci_consenso_recientes.py.

  --tabla_s6a      consenso/tabla_S6a.tsv
  --loci           consenso/loci_consenso.tsv
  --out            tabla8_resumen.tsv
"""
import argparse
import pandas as pd

HERR = [("crisprdetect", "CRISPRDetect"), ("pilercr", "PILER-CR"), ("crispr_unet", "CRISPR-UNet"),
        ("crispridentify", "CRISPRidentify"), ("ccf", "CRISPRCasFinder")]
CORRIDA = {"crispr_unet": "crispr_unet_s1"}

ap = argparse.ArgumentParser()
ap.add_argument("--tabla_s6a", required=True)
ap.add_argument("--loci", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

s = pd.read_csv(a.tabla_s6a, sep="\t")
l = pd.read_csv(a.loci, sep="\t")
mbp = s["longitud_bp"].sum() / 1e6
l["lista"] = l["herramientas"].str.split(";")
filas = []
for h, nombre in HERR:
    col = f"arreglos_{CORRIDA.get(h, h)}"
    con = l["lista"].map(lambda x: h in x)
    filas.append({
        "Tool": nombre,
        "Arrays": int(s[col].sum()),
        "Arrays per Mbp": round(s[col].sum() / mbp, 2),
        "Genomes with arrays": int((s[col] > 0).sum()),
        "Arrays in cas-negative genomes": int(s.loc[s["clase"] == "cas-", col].sum()),
        "Consensus loci": int(con.sum()),
        "Loci predicted by this tool only": int((con & (l["n_herramientas"] == 1)).sum()),
        "Multi-tool loci": int((con & (l["n_herramientas"] >= 2)).sum()),
        "cas-adjacent loci": int((con & l["cas_adyacente"]).sum()),
    })
t = pd.DataFrame(filas)
t.to_csv(a.out, sep="\t", index=False)
print(f"Genomas: {len(s)}  Mbp: {mbp:.1f}  replicones: {s['n_secuencias'].sum()}")
print(f"Loci consenso: {len(l)}  con >= 2 herramientas: {(l['n_herramientas'] >= 2).sum()}  "
      f"con 5: {(l['n_herramientas'] == 5).sum()}  cas-adyacentes: {l['cas_adyacente'].sum()}")
print(t.to_string(index=False))
