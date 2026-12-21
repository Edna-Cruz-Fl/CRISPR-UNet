#!/usr/bin/env python3
"""
generar_tablas_suplementarias_recientes.py
Seccion 2.6 / 3.7: Tablas Suplementarias S6a, S6c y S6d (genomas bacterianos
recientes) en un libro de Excel con el formato de la Tabla S5
(Arial, encabezados en negrita, bordes horizontales, notas al pie).

ENTRADAS (salidas de loci_consenso_recientes.py, carpeta $F3/consenso)
  --tabla_s6a      tabla_S6a.tsv
  --loci           loci_consenso.tsv
  --loci_cas       loci_cas_adyacencia.tsv
SALIDA
  --out            Supplementary_Tables_S6a_S6c_S6d.xlsx

S6a  un renglon por genoma (20): metadatos, arreglos por herramienta, loci consenso.
S6c  un renglon por locus consenso (117).
S6d  un renglon por locus cas de la Fase 2 en los genomas seleccionados (32).
"""
import argparse

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

FUENTE = "Arial"
FINO = Side(style="thin", color="000000")
GRUESO = Side(style="medium", color="000000")
HERR = [("crisprdetect", "CRISPRDetect"), ("pilercr", "PILER-CR"), ("crispr_unet", "CRISPR-UNet"),
        ("crispridentify", "CRISPRidentify"), ("ccf", "CRISPRCasFinder")]
NOMBRE = dict(HERR)
CORRIDA = {"crispr_unet": "crispr_unet_s1"}
CLASE = {"cas+": "cas-positive", "cas-": "cas-negative"}


def f(bold=False, italic=False, size=9):
    return Font(name=FUENTE, size=size, bold=bold, italic=italic)


def titulo(ws, texto, ncol):
    ws.cell(row=1, column=1, value=texto).font = f(bold=True, size=10)
    ws.cell(row=1, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    ws.row_dimensions[1].height = 30


def encabezado(ws, fila, nombres, n_izq):
    for j, n in enumerate(nombres, start=1):
        c = ws.cell(row=fila, column=j, value=n)
        c.font = f(bold=True)
        c.alignment = Alignment(wrap_text=True, horizontal="center" if j > n_izq else "left",
                                vertical="bottom")
        c.border = Border(top=GRUESO, bottom=FINO)
    ws.row_dimensions[fila].height = 40


def notas(ws, fila, lineas, ncol):
    for k, t in enumerate(lineas):
        r = fila + k
        ws.cell(row=r, column=1, value=t).font = f(size=8)
        ws.cell(row=r, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
        ws.row_dimensions[r].height = 24 if len(t) > 150 else 13


def escribir(ws, fila, vals, n_izq, cursiva=()):
    for j, v in enumerate(vals, start=1):
        c = ws.cell(row=fila, column=j, value=v)
        c.font = f(italic=j in cursiva)
        c.alignment = Alignment(horizontal="left" if j <= n_izq else "right")


def cerrar(ws, fila, ncol):
    for j in range(1, ncol + 1):
        c = ws.cell(row=fila, column=j)
        c.border = Border(top=c.border.top, bottom=GRUESO)


def anchos(ws, lista):
    for j, w in enumerate(lista, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w


def tabla_s6a(wb, s):
    ws = wb.create_sheet("Table S6a")
    cols = (["Order", "Assembly accession", "Organism", "Phylum", "Genome class", "cas loci",
             "Assembly length (Mbp)", "Replicons", "Release date", "GC (%)"]
            + [n for _, n in HERR] + ["Consensus loci", "cas-adjacent consensus loci"])
    nc = len(cols)
    titulo(ws, "Supplementary Table S6a. Recently deposited bacterial genomes: assemblies and CRISPR-arrays "
               "(at least three DRs) predicted by each tool.", nc)
    encabezado(ws, 3, cols, n_izq=5)
    fila = 4
    for r in s.sort_values("orden").itertuples():
        vals = [int(r.orden), r.accession, r.organismo, r.filo, CLASE[r.clase], int(r.n_loci_cas),
                round(r.longitud_bp / 1e6, 3), int(r.n_secuencias), r.fecha_liberacion, float(r.gc_pct)]
        vals += [int(getattr(r, f"arreglos_{CORRIDA.get(h, h)}")) for h, _ in HERR]
        vals += [int(r.loci_consenso), int(r.loci_consenso_cas_adyacentes)]
        escribir(ws, fila, vals, 5, cursiva=(3,))
        ws.cell(row=fila, column=7).number_format = "0.000"
        ws.cell(row=fila, column=10).number_format = "0.0"
        fila += 1
    ws.cell(row=fila, column=1, value=f"Total ({len(s)} genomes)").font = f(bold=True)
    for j in [6, 7, 8] + list(range(11, nc + 1)):
        col = get_column_letter(j)
        c = ws.cell(row=fila, column=j, value=f"=SUM({col}4:{col}{fila - 1})")
        c.font = f(bold=True)
        c.number_format = "0.000" if j == 7 else "0"
    for j in range(1, nc + 1):
        ws.cell(row=fila, column=j).border = Border(top=FINO, bottom=GRUESO)
    notas(ws, fila + 2, [
        "Order: position of the genus in the random sampling order (seed 42); genomes were accepted "
        "in that order until the quotas of 15 cas-positive and 5 cas-negative genomes were filled, "
        "with at most four genomes per phylum (Supplementary Methods S6).",
        "CRISPR-arrays were counted when at least three DRs lay within the reported array interval (each with "
        "at least 50% of its length inside it); arrays duplicated across fragment overlaps were counted "
        "once. CRISPR-UNet: seed-1 model of the random partition. Consensus loci: Supplementary Table S6c; "
        "cas loci: Supplementary Table S6d.",
    ], nc)
    anchos(ws, [7, 17, 40, 24, 13, 7, 10, 9, 11, 7] + [13] * len(HERR) + [10, 12])
    ws.freeze_panes = "C4"


def tabla_s6c(wb, l, orden):
    ws = wb.create_sheet("Table S6c")
    cols = ["Locus", "Assembly accession", "Organism", "Genome class", "Replicon", "Start", "End",
            "Tools", "Number of tools", "Representative array", "DRs", "Spacers", "DR length (nt)",
            "Representative DR", "Maximum identity", "CRISPRCasFinder evidence level",
            "Genes to nearest cas locus", "cas-adjacent", "Adjacent cas types"]
    nc = len(cols)
    titulo(ws, "Supplementary Table S6c. Consensus CRISPR loci in recently deposited bacterial genomes.", nc)
    encabezado(ws, 3, cols, n_izq=5)
    l = l.assign(o=l["accession"].map(orden)).sort_values(["o", "contig", "inicio"])
    fila = 4
    for r in l.itertuples():
        herr = [NOMBRE[h] for h, _ in HERR if h in r.herramientas.split(";")]
        tipos = "" if pd.isna(r.tipos_locus_cas) else r.tipos_locus_cas.replace("sin tipo", "untyped").replace(",", ", ")
        vals = [r.locus, r.accession, r.organismo, CLASE[r.clase_genoma], r.contig, int(r.inicio), int(r.fin),
                "; ".join(herr), int(r.n_herramientas), NOMBRE[r.herramienta_representativa], int(r.n_drs),
                int(r.n_espaciadores), int(r.largo_dr), r.dr_representativa, float(r.identidad_max),
                None if pd.isna(r.nivel_evidencia_ccf) else int(r.nivel_evidencia_ccf),
                None if pd.isna(r.genes_a_locus_cas) else int(r.genes_a_locus_cas),
                "yes" if r.cas_adyacente else "no", tipos]
        escribir(ws, fila, vals, 5, cursiva=(3,))
        ws.cell(row=fila, column=14).font = Font(name="Courier New", size=8)
        ws.cell(row=fila, column=14).alignment = Alignment(horizontal="left")
        ws.cell(row=fila, column=15).number_format = "0.0000"
        fila += 1
    cerrar(ws, fila - 1, nc)
    notas(ws, fila + 1, [
        "Consensus loci: CRISPR-arrays (at least three DRs) from the five tools merged by single-linkage clustering "
        "of overlapping intervals on the same replicon. Start and end (1-based) span all arrays of the locus. "
        "DRs, spacers and DR length refer to the representative array (most DRs; ties resolved by the longest "
        "interval); the representative DR is its most frequent DR sequence.",
        "Maximum identity: normalized Levenshtein similarity of the representative DR to the 588,804 training "
        "and validation DRs of the random partition, in both orientations (Supplementary Methods S1).",
        "CRISPRCasFinder evidence level: highest level (1-4) among the CRISPRCasFinder arrays of the locus; "
        "empty when CRISPRCasFinder did not predict the locus.",
        "Genes to nearest cas locus: predicted genes lying entirely between the locus and the nearest cas locus "
        "on the same replicon (0 when they overlap); empty when the replicon has no cas locus. cas-adjacent: "
        "at most ten genes. Adjacent cas types: types of all cas loci within ten genes, inferred from the "
        "detected profiles without subtype assignment.",
    ], nc)
    anchos(ws, [7, 17, 34, 13, 15, 10, 10, 40, 8, 14, 6, 7, 8, 55, 9, 12, 10, 8, 12])
    ws.freeze_panes = "B4"


def tabla_s6d(wb, c, s, orden):
    ws = wb.create_sheet("Table S6d")
    cols = ["Assembly accession", "Organism", "Replicon", "Start", "End", "Cas families", "Type",
            "Genes to nearest consensus locus", "Nearest consensus locus", "Consensus locus within ten genes"]
    nc = len(cols)
    titulo(ws, "Supplementary Table S6d. cas loci in the 15 cas-positive recently deposited genomes.", nc)
    encabezado(ws, 3, cols, n_izq=3)
    org = s.set_index("accession")["organismo"]
    c = c.assign(o=c["accession"].map(orden)).sort_values(["o", "contig", "inicio_nt"])
    fila = 4
    for r in c.itertuples():
        tipo = "" if pd.isna(r.tipos_perfiles) else r.tipos_perfiles.replace(",", ", ")
        vals = [r.accession, org[r.accession], r.contig, int(r.inicio_nt), int(r.fin_nt),
                r.familias.replace(";", ", "), tipo or "untyped",
                None if pd.isna(r.genes_a_locus_crispr) else int(r.genes_a_locus_crispr),
                r.locus_crispr_mas_cercano if isinstance(r.locus_crispr_mas_cercano, str) else "",
                "yes" if r.con_arreglo_adyacente else "no"]
        escribir(ws, fila, vals, 3, cursiva=(2,))
        ws.cell(row=fila, column=6).alignment = Alignment(horizontal="left")
        fila += 1
    cerrar(ws, fila - 1, nc)
    notas(ws, fila + 1, [
        "cas locus: at least two distinct anchor families (Cas1, Cas2, Cas5, Cas7, Cas8/Cas10, Cas9 or Cas13) "
        "encoded by different genes within ten consecutive genes; Cas families from PSI-BLAST hits of the "
        "Makarova et al. (2025) profiles covering at least 50% of the profile (Supplementary Methods S6). "
        "Type: inferred from the detected profiles, without subtype assignment; untyped when no profile "
        "carried a type.",
        "Genes to nearest consensus locus: predicted genes lying entirely between the two intervals (0 when "
        "they overlap). Consensus locus identifiers refer to Supplementary Table S6c.",
    ], nc)
    anchos(ws, [17, 34, 15, 10, 10, 50, 8, 12, 11, 12])
    ws.freeze_panes = "B4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabla_s6a", required=True)
    ap.add_argument("--loci", required=True)
    ap.add_argument("--loci_cas", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = pd.read_csv(a.tabla_s6a, sep="\t")
    l = pd.read_csv(a.loci, sep="\t")
    c = pd.read_csv(a.loci_cas, sep="\t")
    orden = s.set_index("accession")["orden"]
    wb = Workbook()
    wb.remove(wb.active)
    tabla_s6a(wb, s)
    tabla_s6c(wb, l, orden)
    tabla_s6d(wb, c, s, orden)
    wb.save(a.out)
    print(f"S6a: {len(s)} genomas | S6c: {len(l)} loci consenso | S6d: {len(c)} loci cas")
    print(f"  S6a totales: arreglos " + ", ".join(
        f"{n} {int(s[f'arreglos_{CORRIDA.get(h, h)}'].sum())}" for h, n in HERR)
          + f"; loci consenso {int(s['loci_consenso'].sum())}; cas-adyacentes "
          f"{int(s['loci_consenso_cas_adyacentes'].sum())}; loci cas {int(s['n_loci_cas'].sum())}")
    print(f"  S6c: cas-adyacentes {int(l['cas_adyacente'].sum())}; S6d: con arreglo a <= 10 genes "
          f"{int(c['con_arreglo_adyacente'].sum())}")
    print(f"Salida: {a.out}")


if __name__ == "__main__":
    main()
