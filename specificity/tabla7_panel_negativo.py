#!/usr/bin/env python3
"""
tabla7_panel_negativo.py
Tabla del panel biologico negativo (seccion 3.6; Tabla 7 del manuscrito v1, Tabla 6 si se renumera)
y cifras del texto de 3.6, calculadas desde las salidas de resumir_negcontrol.py.

ENTRADAS (salidas de resumir_negcontrol.py, panel corregido de 40 genomas)
  <datos>/negcontrol/negcontrol_por_grupo.tsv
      columnas: herramienta, corrida, grupo, grupo_nombre, genomas, mbp, arreglos,
                genomas_con_arreglos, arreglos_por_mbp
  <datos>/negcontrol/negcontrol_por_genoma.tsv
      columnas usadas: prefijo, grupo, longitud_bp, herramienta, corrida, arreglos

SALIDAS (<datos>/tabla7/)
  tabla7_por_corrida.tsv   clase x corrida: arreglos (CRISPR-UNet por modelo s1, s2, s3)
  tabla7_resumen.tsv       clase x herramienta: arreglos (CRISPR-UNet media y DE, n-1) y arreglos/Mbp
  tabla7_plantas_fraccion.tsv  fraccion de arreglos en genomas vegetales, por corrida
  tabla7_plantas.tsv           arreglos por genoma vegetal y corrida
  y la impresion en pantalla de todas las cifras usadas en el texto.

USO
  python tabla7_panel_negativo.py --datos figuras_datos
"""
import argparse
from pathlib import Path

import pandas as pd

# Clases de la tabla: grupos del panel (negative_control_panel.tsv)
CLASES = {"G5": "Bacteria", "G6": "Bacteria", "G7": "Bacteria",
          "G4": "Organelles",
          "G1": "Fungi", "G2": "Fungi", "G3": "Fungi",
          "G8": "Plants"}
ORDEN_CLASES = ["Bacteria", "Organelles", "Fungi", "Plants"]
HERRAMIENTAS = ["crisprdetect", "pilercr", "crispr_unet", "crispridentify", "ccf"]
CORRIDAS_UNET = ["crispr_unet_s1", "crispr_unet_s2", "crispr_unet_s3"]
NOMBRES = {"crisprdetect": "CRISPRDetect", "pilercr": "PILER-CR", "crispr_unet": "CRISPR-UNet",
           "crispridentify": "CRISPRidentify", "ccf": "CRISPRCasFinder"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default="figuras_datos")
    a = ap.parse_args()
    d = Path(a.datos)
    out = d / "tabla7"
    out.mkdir(parents=True, exist_ok=True)

    grp = pd.read_csv(d / "negcontrol" / "negcontrol_por_grupo.tsv", sep="\t")
    gen = pd.read_csv(d / "negcontrol" / "negcontrol_por_genoma.tsv", sep="\t")
    grp["clase"] = grp["grupo"].map(CLASES)
    if grp["clase"].isna().any():
        raise SystemExit(f"grupos sin clase: {sorted(grp.loc[grp['clase'].isna(), 'grupo'].unique())}")

    # Genomas y Mbp por clase (iguales para todas las corridas; se toman de ccf)
    base = grp[grp["corrida"] == "ccf"]
    if base["genomas"].sum() != 40:
        raise SystemExit(f"se esperaban 40 genomas y hay {base['genomas'].sum()}")
    tam = base.groupby("clase").agg(genomas=("genomas", "sum"), mbp=("mbp", "sum")).reindex(ORDEN_CLASES)
    mbp_total = base["mbp"].sum()

    # Arreglos por clase y corrida
    pc = grp.pivot_table(index="clase", columns="corrida", values="arreglos", aggfunc="sum")
    pc = pc.reindex(ORDEN_CLASES)
    pc.loc["All genomes"] = pc.sum()
    pc.to_csv(out / "tabla7_por_corrida.tsv", sep="\t", float_format="%.0f")

    # Resumen por herramienta (CRISPR-UNet: media y DE n-1 de los tres modelos)
    filas = []
    for clase in ORDEN_CLASES + ["All genomes"]:
        f = {"clase": clase,
             "genomas": tam["genomas"].sum() if clase == "All genomes" else tam.loc[clase, "genomas"],
             "mbp": mbp_total if clase == "All genomes" else tam.loc[clase, "mbp"]}
        for h in HERRAMIENTAS:
            if h == "crispr_unet":
                v = pc.loc[clase, CORRIDAS_UNET]
                f["crispr_unet"], f["crispr_unet_de"] = v.mean(), v.std(ddof=1)
            else:
                f[h] = pc.loc[clase, h]
        filas.append(f)
    res = pd.DataFrame(filas)
    por_mbp = {h: res.loc[res["clase"] == "All genomes", h].iloc[0] / mbp_total for h in HERRAMIENTAS}
    res.to_csv(out / "tabla7_resumen.tsv", sep="\t", index=False, float_format="%.4f")

    print("=" * 100)
    print(f"Tabla del panel negativo (arreglos con >= 3 DR); panel = {mbp_total:,.1f} Mbp")
    print("=" * 100)
    enc = f"{'Clase':<13}{'Genomas':>8}{'Mbp':>10}" + "".join(f"{NOMBRES[h]:>18}" for h in HERRAMIENTAS)
    print(enc)
    for r in res.itertuples(index=False):
        celdas = []
        for h in HERRAMIENTAS:
            if h == "crispr_unet":
                celdas.append(f"{r.crispr_unet:,.1f} ± {r.crispr_unet_de:,.1f}")
            else:
                celdas.append(f"{getattr(r, h):,.0f}")
        print(f"{r.clase:<13}{r.genomas:>8.0f}{r.mbp:>10.1f}" + "".join(f"{c:>18}" for c in celdas))
    print(f"{'Arrays/Mbp':<31}" + "".join(f"{por_mbp[h]:>18.4f}" for h in HERRAMIENTAS))

    print("\nArreglos por corrida (clase x corrida):")
    print(pc.round(0).astype(int).to_string())

    # Fraccion de arreglos en genomas vegetales, por corrida y por herramienta
    print("\nFraccion de arreglos en genomas vegetales (G8):")
    fr = (pc.loc["Plants"] / pc.loc["All genomes"]).rename("fraccion_plantas")
    for c in fr.index:
        print(f"  {c:<16} {pc.loc['Plants', c]:>8.0f} de {pc.loc['All genomes', c]:>8.0f}  = {100 * fr[c]:.2f}%")
    unet_media = res.set_index("clase").loc[["Plants", "All genomes"], "crispr_unet"]
    print(f"  {'crispr_unet (media)':<16} {unet_media['Plants']:>8.1f} de {unet_media['All genomes']:>8.1f}  = "
          f"{100 * unet_media['Plants'] / unet_media['All genomes']:.2f}%")
    por_herr = [100 * fr[h] for h in HERRAMIENTAS if h != "crispr_unet"] + \
               [100 * unet_media["Plants"] / unet_media["All genomes"]]
    print(f"  Intervalo entre herramientas (CRISPR-UNet como media): {min(por_herr):.1f}–{max(por_herr):.1f}%")

    # Conteos por genoma vegetal
    gv = gen[gen["grupo"] == "G8"]
    pv = gv.pivot_table(index="prefijo", columns="corrida", values="arreglos", aggfunc="sum")
    pv["crispr_unet_media"] = pv[CORRIDAS_UNET].mean(axis=1)
    pv["mbp"] = gv.groupby("prefijo")["longitud_bp"].first() / 1e6
    pv = pv.sort_values("mbp", ascending=False)
    print("\nGenomas vegetales: arreglos por corrida (orden por longitud del ensamblaje):")
    print(pv.round(1).to_string())
    u = pv["crispr_unet_media"]
    print("\nCRISPR-UNet (media) frente a cada herramienta, por genoma vegetal:")
    for h in ["pilercr", "crispridentify", "ccf"]:
        print(f"  {NOMBRES[h]:<16} CRISPR-UNet mayor en {(u > pv[h]).sum()}, menor en {(u < pv[h]).sum()}, "
              f"igual en {(u == pv[h]).sum()} de {len(pv)}")
    pd.concat([fr], axis=1).to_csv(out / "tabla7_plantas_fraccion.tsv", sep="\t", float_format="%.6f")
    pv.to_csv(out / "tabla7_plantas.tsv", sep="\t", float_format="%.4f")


if __name__ == "__main__":
    main()
