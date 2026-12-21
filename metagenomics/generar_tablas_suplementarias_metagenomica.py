#!/usr/bin/env python3
"""
generar_tablas_suplementarias_metagenomica.py
Seccion 2.7 / 3.8: Tablas Suplementarias S6e y S6f (contigs metagenomicos) en un
libro de Excel con el mismo formato de la Tabla S5 y de las S6a/S6c/S6d: reutiliza
las funciones de estilo de generar_tablas_suplementarias_recientes.py.

ENTRADAS
  --loci        consenso/loci_consenso_metagenomica.tsv
  --cas         cas/loci_consenso_cas_metagenomica.tsv
  --descuadre   consenso/arreglos_descuadre_drs.tsv            (opcional)
  --aciertos_locus  uhvdb/aciertos_por_locus.tsv               (opcional)
  --concordancia    uhvdb/concordancia_aciertos.tsv            (opcional)
  --accesiones  muestras_accesiones_151226.tsv                 (opcional)
  --fagos_virus virus/cruce/fagos_alcanzados.tsv               (opcional, S6g)
SALIDA
  --out         Supplementary_Tables_S6e_S6f.xlsx

S6e  un renglon por locus consenso (1,855): muestra, contig, coordenadas,
     herramientas, arreglo representativo, DR representativa e identidad.
S6f  un renglon por locus del conjunto de analisis (667): contexto cas y
     recuperacion de protoespaciadores por herramienta.
S6g  un renglon por contig viral de las mismas muestras con al menos un acierto
     (35): muestra de origen, longitud, anotacion viral y espaciadores que lo
     alcanzan. Solo se escribe si se da --fagos_virus.

Ninguna cifra se toma de un log: todas salen de las tablas de entrada.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generar_tablas_suplementarias_recientes import (anchos, cerrar, encabezado,  # noqa: E402
                                                     escribir, f, notas, titulo)

HERR = [("crispr_unet", "CRISPR-UNet"), ("ccf", "CRISPRCasFinder"),
        ("crisprdetect", "CRISPRDetect"), ("crispridentify", "CRISPRidentify"),
        ("pilercr", "PILER-CR")]
NOMBRE = dict(HERR)
CATEGORIA = {"cas-adyacente": "cas-adjacent", "huerfano": "orphan",
             "no evaluable": "not assessable"}


def leer(ruta, req=True):
    if ruta and Path(ruta).exists():
        return pd.read_csv(ruta, sep="\t")
    if req:
        sys.exit(f"ERROR: falta {ruta}")
    print(f"  AVISO: no esta {ruta}; esas columnas quedan vacias")
    return None


def tabla_s6e(wb, l, desc, acc):
    ws = wb.create_sheet("Table S6e")
    cols = ["Locus", "Sample", "SRA run", "Contig", "Start", "End", "Length (nt)", "Tools",
            "Number of tools", "In the analysis set", "Representative array", "DRs", "Spacers",
            "DR length (nt)", "Representative DR", "Maximum identity",
            "Arrays with a DR-count mismatch"]
    nc = len(cols)
    titulo(ws, "Supplementary Table S6e. Consensus CRISPR loci detected on metagenomic contigs: "
               "position, tools that predicted each locus, representative array and representative DR.", nc)
    encabezado(ws, 3, cols, n_izq=4)
    fila = 4
    n_desc, n_desc_contig = {}, {}
    if desc is not None and len(desc):
        if "locus" in desc.columns:
            n_desc = desc.groupby("locus").size().to_dict()
        elif "reg_id" in desc.columns:   # la tabla se escribe antes de formar los loci
            n_desc_contig = desc.groupby("reg_id").size().to_dict()
    run = {}
    if acc is not None:
        def norm(x):
            return str(x).strip().lower().replace("meta_", "")
        run = {norm(r.muestra): r.run_sra for r in acc.itertuples()}
    for r in l.sort_values("locus").itertuples():
        herr = ", ".join(NOMBRE.get(h, h) for h in str(r.herramientas).split(";"))
        vals = [r.locus, r.muestra, run.get(str(r.muestra).strip().lower(), ""), r.contig,
                int(r.inicio), int(r.fin), int(r.largo_nt), herr, int(r.n_herramientas),
                "yes" if bool(r.confirmado) else "no",
                NOMBRE.get(r.herramienta_representativa, r.herramienta_representativa),
                int(r.n_drs), int(r.n_espaciadores), int(r.largo_dr), r.dr_representativa,
                None if pd.isna(r.identidad_max) else float(r.identidad_max),
                int(n_desc.get(r.locus, n_desc_contig.get(r.contig, 0)))]
        escribir(ws, fila, vals, 4)
        ws.cell(row=fila, column=15).font = f()
        ws.cell(row=fila, column=16).number_format = "0.0000"
        fila += 1
    cerrar(ws, fila - 1, nc)
    notas(ws, fila + 1, [
        "Consensus loci group the arrays of different tools whose intervals overlap by at least one "
        "nucleotide on the same contig; the representative array is the array with the most DRs and the "
        "representative DR is the most frequent DR sequence of that array (Supplementary Methods S6).",
        "Maximum identity: highest normalized Levenshtein similarity of the representative DR to the "
        "588,804 DRs of the training and validation regions of the random partition, evaluated on both "
        "strands. In the analysis set: loci predicted by CRISPR-UNet and confirmed by at least one "
        "comparator tool.",
        "Arrays with a DR-count mismatch: arrays of the locus whose number of DRs recovered by coordinate "
        "differs from the number of copies reported by the tool; these arrays are reported with the number "
        "of DRs actually found.",
    ], nc)
    anchos(ws, [10, 11, 11, 26, 9, 9, 10, 34, 9, 11, 15, 7, 9, 11, 34, 11, 13])
    ws.freeze_panes = "B4"


def tabla_s6f(wb, l, cas, ac_locus, conc, criterio):
    ws = wb.create_sheet("Table S6f")
    cols = (["Locus", "Sample", "Contig", "cas context", "Genes to nearest cas locus",
             "Adjacent cas types", "cas anchor families", "Genes upstream", "Genes downstream",
             "Complete ten-gene window"]
            + [f"{n}: spacers" for _, n in HERR] + [f"{n}: protospacer hits" for _, n in HERR]
            + [f"{n}: protospacers shared with CRISPR-UNet" for _, n in HERR[1:]])
    nc = len(cols)
    titulo(ws, "Supplementary Table S6f. cas context of the consensus loci of the analysis set and "
               "spacer-protospacer hits against UHVDB species representatives, by tool.", nc)
    encabezado(ws, 3, cols, n_izq=3)
    analisis = l[l["confirmado"]].copy()
    c = cas.set_index("locus") if cas is not None else None
    esp_h, hit_h, comp_h = {}, {}, {}
    if ac_locus is not None:
        col = f"aciertos_{criterio}_real"
        for r in ac_locus.itertuples():
            esp_h[(r.locus, r.herramienta)] = int(r.espaciadores)
            hit_h[(r.locus, r.herramienta)] = int(getattr(r, col))
    if conc is not None:
        g = conc[conc["criterio"] == criterio]
        for r in g.itertuples():
            comp_h[(r.locus, r.herramienta)] = int(r.compartidos)
    fila = 4
    for r in analisis.sort_values("locus").itertuples():
        d = c.loc[r.locus] if c is not None and r.locus in c.index else None
        vals = [r.locus, r.muestra, r.contig,
                "" if d is None else CATEGORIA.get(d["categoria"], d["categoria"]),
                "" if d is None or pd.isna(d["genes_a_locus_cas"]) else int(d["genes_a_locus_cas"]),
                "" if d is None else ("" if pd.isna(d["tipos_locus_cas"]) else d["tipos_locus_cas"]),
                "" if d is None else ("" if pd.isna(d["familias_cas"]) else str(d["familias_cas"]).replace(";", ", ")),
                "" if d is None else int(d["genes_rio_arriba"]),
                "" if d is None else int(d["genes_rio_abajo"]),
                "" if d is None else ("yes" if bool(d["ventana_completa"]) else "no")]
        vals += [esp_h.get((r.locus, h), 0) for h, _ in HERR]
        vals += [hit_h.get((r.locus, h), 0) for h, _ in HERR]
        vals += [comp_h.get((r.locus, h), 0) for h, _ in HERR[1:]]
        escribir(ws, fila, vals, 3)
        fila += 1
    cerrar(ws, fila - 1, nc)
    notas(ws, fila + 1, [
        "cas context: cas-adjacent, a cas locus within ten genes of the CRISPR locus; orphan, no cas locus "
        "within ten genes with the ten-gene window complete on both sides; not assessable, the window is "
        "incomplete on at least one side because of contig length (Supplementary Methods S6).",
        f"Protospacer hits: spacers matching a UHVDB species representative under the {'strict' if criterio == 'estricto' else 'permissive'} "
        "criterion. Protospacers shared with CRISPR-UNet: protospacers recovered from the spacers of both "
        "tools within the same locus. UHVDB assigned hosts by combining PHIST with CRISPR spacer matching, "
        "so hits are reported as protospacer recovery and not as independent evidence of host assignment.",
    ], nc)
    anchos(ws, [10, 11, 26, 14, 12, 14, 24, 10, 11, 12] + [12] * (2 * len(HERR) + len(HERR) - 1))
    ws.freeze_panes = "B4"


def tabla_s6g(wb, fg, criterio):
    ws = wb.create_sheet("Table S6g")
    cols = ["Viral contig", "Sample of the contig", "Length (bp)", "Prokaryotic virus",
            "PhaMer confidence", "PhaMer score", "Deepest taxon", "Genus", "Species",
            "Spacers with a hit", "Unique spacer sequences", "Consensus loci",
            "Samples of the spacers", "Hit in the same sample"]
    nc = len(cols)
    titulo(ws, "Supplementary Table S6g. Viral contigs assembled from the same ten samples that "
               "carry a protospacer matching a spacer of the analysis set.", nc)
    encabezado(ws, 3, cols, n_izq=1)
    fila = 4

    def norm(x):
        x = str(x).strip().lower()
        return x[5:] if x.startswith("meta_") else x

    def col(r, nombre):
        v = getattr(r, nombre, None)
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else v

    for r in fg.sort_values(["espaciadores", "fago"], ascending=[False, True]).itertuples():
        muestras = [m for m in str(col(r, "muestras_del_espaciador")).split(";") if m]
        propia = norm(col(r, "sample"))
        vals = [r.fago, col(r, "sample"),
                "" if col(r, "length_bp") == "" else int(col(r, "length_bp")),
                col(r, "prokaryotic_virus"), col(r, "confidence"),
                "" if col(r, "phamer_score") == "" else float(col(r, "phamer_score")),
                col(r, "deepest_taxon"), col(r, "genus"), col(r, "species"),
                int(r.espaciadores), int(r.espaciadores_unicos), int(r.loci),
                ", ".join(muestras),
                "yes" if any(norm(m) == propia for m in muestras) else "no"]
        escribir(ws, fila, vals, 1)
        ws.cell(row=fila, column=6).number_format = "0.00"
        fila += 1
    cerrar(ws, fila - 1, nc)
    notas(ws, fila + 1, [
        "Viral contigs were predicted from the same ten metagenomes and annotated with PhaBOX; "
        "prokaryotic virus, PhaMer confidence, PhaMer score and the taxonomic assignment are the values "
        "reported by that annotation (Supplementary Methods S6).",
        f"Spacers with a hit: spacers of the analysis set matching the contig under the "
        f"{'strict' if criterio == 'estricto' else 'permissive'} criterion, counted once per tool and "
        "locus; unique spacer sequences and consensus loci count the distinct sequences and loci behind "
        "them. Hit in the same sample: at least one of those spacers comes from the sample the contig was "
        "assembled from.",
    ], nc)
    anchos(ws, [26, 18, 11, 14, 16, 12, 24, 18, 26, 11, 13, 9, 34, 12])
    ws.freeze_panes = "B4"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loci", required=True)
    ap.add_argument("--cas")
    ap.add_argument("--descuadre")
    ap.add_argument("--aciertos_locus")
    ap.add_argument("--concordancia")
    ap.add_argument("--accesiones")
    ap.add_argument("--fagos_virus")
    ap.add_argument("--criterio", default="estricto", choices=["estricto", "permisivo"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    l = leer(a.loci)
    cas = leer(a.cas, req=False)
    desc = leer(a.descuadre, req=False)
    ac_locus = leer(a.aciertos_locus, req=False)
    conc = leer(a.concordancia, req=False)
    acc = leer(a.accesiones, req=False)
    fg = leer(a.fagos_virus, req=False) if a.fagos_virus else None

    wb = Workbook()
    wb.remove(wb.active)
    tabla_s6e(wb, l, desc, acc)
    tabla_s6f(wb, l, cas, ac_locus, conc, a.criterio)
    if fg is not None:
        tabla_s6g(wb, fg, a.criterio)
    wb.save(a.out)
    n_an = int(l["confirmado"].sum())
    print(f"S6e: {len(l):,} loci consenso | S6f: {n_an:,} loci del conjunto de analisis")
    if cas is not None:
        print("  contexto cas: " + str(cas["categoria"].value_counts().to_dict()))
        print("    (en la tabla se escriben como cas-adjacent / orphan / not assessable)")
    if ac_locus is not None:
        print(f"  aciertos ({a.criterio}): "
              + str(ac_locus.groupby("herramienta")[f"aciertos_{a.criterio}_real"].sum().to_dict()))
    if fg is not None:
        print(f"  S6g: {len(fg):,} contigs virales alcanzados")
    print(f"Salida: {a.out}")


if __name__ == "__main__":
    main()
