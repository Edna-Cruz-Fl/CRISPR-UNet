#!/usr/bin/env python3
"""
generar_tablas_suplementarias_negcontrol.py
Genera las Tablas Suplementarias S5 y S6 del panel biologico negativo en un libro
de Excel con formato de material suplementario de revista:
  - hoja "Contents" con la lista de tablas
  - una hoja por tabla: titulo, encabezados, datos, notas al pie
  - Arial, encabezados en negrita con bordes horizontales (estilo de tabla cientifica)
  - columnas derivadas como formulas (media de CRISPR-UNet, totales, concordancia),
    que Excel o LibreOffice calculan al abrir el archivo

ENTRADAS (rutas por defecto, relativas a script_resnet/)
  --por_genoma   figuras_datos/negcontrol/negcontrol_por_genoma.tsv     (resumir_negcontrol.py)
  --comparacion  figuras_datos/negcontrol/comparacion_36_vs_40/comparacion_resumen.tsv
                 (comparar_negcontrol_corridas.py)

SALIDA
  --out  figuras_datos/negcontrol/Supplementary_Tables_S5_S6.xlsx

Tabla S5: una fila por genoma (40), ordenada por grupo y longitud; arreglos con >= 3 DR
          por herramienta y por modelo de CRISPR-UNet, media de los tres modelos y totales
          por grupo y del panel.
Tabla S6: una fila por herramienta o modelo; arreglos sin fragmentar y fragmentado,
          compartidos, exclusivos, concordancia y discordantes.

Uso:  python generar_tablas_suplementarias_negcontrol.py
Autora: Edna Cruz | 2026-11-11
Actualizado: 2026-12-13 (organelos en ingles: mitochondrion, chloroplast; referencia a la Seccion 2.5)
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

FUENTE = "Arial"
GRUPOS = {
    "G1": "Ascomycota, yeasts", "G2": "Ascomycota, filamentous", "G3": "Basidiomycota",
    "G4": "Organelle genomes", "G5": "CPR bacteria (Ca. Woesebacteria)",
    "G6": "Host-restricted bacteria", "G7": "Mollicutes", "G8": "Plant nuclear genomes",
}
HERRAMIENTAS = [("crisprdetect", "CRISPRDetect"), ("pilercr", "PILER-CR"),
                ("crispridentify", "CRISPRidentify"), ("ccf", "CRISPRCasFinder")]
MODELOS = [("crispr_unet_s1", "CRISPR-UNet model 1"), ("crispr_unet_s2", "CRISPR-UNet model 2"),
           ("crispr_unet_s3", "CRISPR-UNet model 3")]
# Genomas con scaffolds en los que PILER-CR termino con error (Supplementary Methods)
PILERCR_FALLA = {"GCF_000188115.4", "GCF_000003745.3"}

FINO = Side(style="thin", color="000000")
GRUESO = Side(style="medium", color="000000")


def f(bold=False, italic=False, size=9):
    return Font(name=FUENTE, size=size, bold=bold, italic=italic)


def titulo(ws, texto, ncol):
    ws.cell(row=1, column=1, value=texto).font = f(bold=True, size=10)
    ws.cell(row=1, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    ws.row_dimensions[1].height = 30


def encabezado(ws, fila, nombres, n_izq=1):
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


def borde_inferior(ws, fila, ncol):
    for j in range(1, ncol + 1):
        c = ws.cell(row=fila, column=j)
        c.border = Border(top=c.border.top, bottom=GRUESO)


def tabla_s5(wb, pg):
    ws = wb.create_sheet("Table S5")
    cols = (["Group", "Organism", "Assembly accession", "Assembly length (Mbp)", "Sequences"]
            + [n for _, n in HERRAMIENTAS] + [n for _, n in MODELOS] + ["CRISPR-UNet mean"])
    nc = len(cols)
    titulo(ws, "Supplementary Table S5. Biological negative panel: assemblies and CRISPR arrays "
               "(at least three DRs) predicted by each tool and by each CRISPR-UNet model.", nc)
    encabezado(ws, 3, cols, n_izq=3)

    ancho = pg.pivot_table(index="assembly_id", columns="corrida", values="arreglos", aggfunc="sum")
    info = pg.drop_duplicates("assembly_id").set_index("assembly_id")
    faltan = [c for c, _ in HERRAMIENTAS + MODELOS if c not in ancho.columns]
    if faltan:
        raise SystemExit(f"ERROR: faltan corridas en la tabla por genoma: {faltan}")
    orden = info.sort_values(["grupo", "longitud_bp"]).index

    fila = 4
    c_mod = [5 + len(HERRAMIENTAS) + k for k in range(1, len(MODELOS) + 1)]   # columnas de modelos
    for g in sorted(info["grupo"].unique()):
        ids = [a for a in orden if info.at[a, "grupo"] == g]
        for k, acc in enumerate(ids):
            r = info.loc[acc]
            org = (str(r["organismo"]).replace(" mitocondria", " mitochondrion")
                   .replace(" cloroplasto", " chloroplast"))
            org += "\u1d43" if acc in PILERCR_FALLA else ""
            vals = [GRUPOS.get(g, g) if k == 0 else None, org, acc,
                    round(r["longitud_bp"] / 1e6, 3), int(r["secuencias"])]
            vals += [int(ancho.at[acc, c]) for c, _ in HERRAMIENTAS]
            vals += [int(ancho.at[acc, c]) for c, _ in MODELOS]
            for j, v in enumerate(vals, start=1):
                c = ws.cell(row=fila, column=j, value=v)
                c.font = f(italic=(j == 2))
                c.alignment = Alignment(horizontal="left" if j <= 3 else "right")
            ws.cell(row=fila, column=4).number_format = "0.000"
            m1, m3 = get_column_letter(c_mod[0]), get_column_letter(c_mod[-1])
            cm = ws.cell(row=fila, column=nc, value=f"=AVERAGE({m1}{fila}:{m3}{fila})")
            cm.number_format = "0.0"
            cm.font = f()
            fila += 1

    # Totales del panel (formulas)
    ws.cell(row=fila, column=1, value="Total (40 assemblies)").font = f(bold=True)
    for j in [4, 5] + list(range(6, nc + 1)):
        col = get_column_letter(j)
        frm = f"=SUM({col}4:{col}{fila-1})"
        c = ws.cell(row=fila, column=j, value=frm)
        c.font = f(bold=True)
        c.number_format = "0.000" if j == 4 else ("0.0" if j == nc else "0")
    for j in range(1, nc + 1):
        ws.cell(row=fila, column=j).border = Border(top=FINO, bottom=GRUESO)
    fila += 2

    notas(ws, fila, [
        "Arrays were counted when at least three DRs lay within the reported array interval "
        "(each with at least 50% of its length inside it); arrays duplicated across fragment "
        "overlaps were counted once. CRISPR-UNet models 1–3 are the three models trained on the "
        "random partition; the mean is their arithmetic mean.",
        "\u1d43 PILER-CR terminated with an error on one (S. lycopersicum) or two (V. vinifera) short "
        "unplaced scaffolds of this assembly, in which no other tool predicted arrays "
        "(Supplementary Methods).",
        "Assembly length excludes the 20-kb overlaps introduced by fragmentation. Organelle "
        "genomes are identified by their RefSeq sequence accession.",
    ], nc)

    anchos = [30, 56, 18, 11, 10] + [15] * (len(HERRAMIENTAS) + len(MODELOS)) + [12]
    for j, w in enumerate(anchos, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "D4"
    return ws


def tabla_s6(wb, cmp):
    ws = wb.create_sheet("Table S6")
    cols = ["Tool or model", "Arrays, unfragmented", "Arrays, fragmented", "Shared arrays",
            "Shared, identical coordinates", "Unfragmented only", "Fragmented only",
            "Concordance", "Discordant arrays in unfragmented sequences",
            "Discordant arrays within 20 kb of a fragment boundary"]
    nc = len(cols)
    titulo(ws, "Supplementary Table S6. Array-level comparison of fragmented and unfragmented "
               "analyses of 36 assemblies.", nc)
    encabezado(ws, 3, cols)
    c = cmp.set_index("corrida")
    orden = HERRAMIENTAS + MODELOS
    faltan = [k for k, _ in orden if k not in c.index]
    if faltan:
        raise SystemExit(f"ERROR: faltan corridas en la tabla de comparacion: {faltan}")
    fila = 4
    for k, nombre in orden:
        r = c.loc[k]
        vals = [nombre, int(r.arreglos_A), int(r.arreglos_B), int(r.comunes), int(r.identicos),
                int(r.solo_A), int(r.solo_B), None,
                int(r.discordantes_en_sec_no_fragmentada), int(r.discordantes_cerca_de_borde)]
        for j, v in enumerate(vals, start=1):
            cel = ws.cell(row=fila, column=j, value=v)
            cel.font = f()
            cel.alignment = Alignment(horizontal="left" if j == 1 else "right")
        cc = ws.cell(row=fila, column=8, value=f"=IFERROR(D{fila}/(B{fila}+C{fila}-D{fila}),\"\")")
        cc.number_format = "0.00"
        cc.font = f()
        cc.alignment = Alignment(horizontal="right")
        fila += 1
    borde_inferior(ws, fila - 1, nc)
    fila += 1
    notas(ws, fila, [
        "The 36 assemblies smaller than 200 Mbp (28 panel genomes and eight additional prokaryotic "
        "assemblies) were analysed with sequences longer than 1 Mb divided into 1-Mb fragments "
        "overlapping by 20 kb (fragmented) and without division (unfragmented).",
        "Arrays were matched between runs by interval overlap of at least 1 nt within each "
        "original sequence (one-to-one, largest overlap first). Concordance = shared arrays / "
        "(unfragmented + fragmented − shared).",
    ], nc)
    anchos = [22, 13, 13, 11, 13, 13, 12, 12, 16, 18]
    for j, w in enumerate(anchos, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "B4"
    return ws


def pagina(ws):
    """Impresion/PDF: horizontal, ajustada al ancho de una pagina."""
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_options.horizontalCentered = True
    ws.page_margins.left = ws.page_margins.right = 0.4


def contenido(wb):
    ws = wb.active
    ws.title = "Contents"
    ws.cell(row=1, column=1, value="Supplementary Tables — biological negative panel").font = f(bold=True, size=11)
    filas = [("Table S5", "Biological negative panel: assemblies and CRISPR arrays predicted by each "
                          "tool and by each CRISPR-UNet model (Section 2.5, Supplementary Methods S5 and Section 3.6)."),
             ("Table S6", "Array-level comparison of fragmented and unfragmented analyses of 36 "
                          "assemblies (Supplementary Methods).")]
    for k, (h, d) in enumerate(filas, start=3):
        ws.cell(row=k, column=1, value=h).font = f(bold=True, size=10)
        ws.cell(row=k, column=2, value=d).font = f(size=10)
        ws.cell(row=k, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[k].height = 28
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--por_genoma", default="figuras_datos/negcontrol/negcontrol_por_genoma.tsv")
    ap.add_argument("--comparacion",
                    default="figuras_datos/negcontrol/comparacion_36_vs_40/comparacion_resumen.tsv")
    ap.add_argument("--out", default="figuras_datos/negcontrol/Supplementary_Tables_S5_S6.xlsx")
    a = ap.parse_args()

    pg = pd.read_csv(a.por_genoma, sep="\t")
    cmp = pd.read_csv(a.comparacion, sep="\t")
    n = pg["assembly_id"].nunique()
    if n != 40:
        print(f"AVISO: la tabla por genoma tiene {n} ensamblajes (se esperaban 40)")

    wb = Workbook()
    contenido(wb)
    for ws in (wb["Contents"], tabla_s5(wb, pg), tabla_s6(wb, cmp)):
        pagina(ws)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    wb.save(a.out)
    print(f"Tablas suplementarias -> {a.out}")
    print("Las columnas de media, totales y concordancia son formulas: Excel o LibreOffice "
          "las calculan al abrir el archivo.")


if __name__ == "__main__":
    main()
