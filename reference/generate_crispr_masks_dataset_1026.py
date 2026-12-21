#!/usr/bin/env python3
"""
Genera mascaras por nucleotido para las regiones del dataset CRISPR-UNet.

Valores de la mascara:
  0 = fondo
  1 = repeticion directa (DR) validada
  2 = excluida: posicion de una DR de los arreglos de CRISPRCasFinder sin
      solapamiento con la referencia de Makarova et al. (2025). Se ignora en
      la funcion de perdida y en las metricas.

Cambios respecto a la version usada en el borrador (2026-03-23):
  - Correccion de coordenadas: las coordenadas del CSV son 1-based e
    inclusivas; la version anterior omitia el ultimo nucleotido de cada DR.
  - Valor 2 para las DR de los arreglos rechazados (comentario 2 del
    arbitraje); antes quedaban como 0.
  - Conteo de caracteres distintos de ACGT (totales y dentro de DR).

Solo se escriben las regiones con al menos una DR validada (igual que antes).

Input:  - crispr_repeats_validated.csv
        - rejected_repeats_with_subtype.csv y rejected_repeats_without_subtype.csv
        - extracted_regions.fasta (encabezado reg_id|assembly|contig|inicio-fin|...)
Output: - extracted_regions_oneline.fasta
        - crispr_masks.fasta
        - mask_generation_summary.txt

Autor: Edna Cruz
Fecha: 2026-03-23 (correccion: 2026-10-11)
"""

import argparse
import logging
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from Bio import SeqIO

BASES = "ACGT"
TABLA_SIN_ACGT = str.maketrans("", "", BASES)


def configurar_log(log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_dir / "mask_generation.log"),
                  logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def cargar_drs(rutas):
    """{(assembly_id, contig_id): [(start, end), ...]} con coordenadas 1-based inclusivas."""
    por_contig = defaultdict(list)
    total = 0
    for ruta in rutas:
        df = pd.read_csv(ruta, usecols=["assembly_id", "contig_id", "start", "end"])
        total += len(df)
        for a, c, s, e in df.itertuples(index=False):
            por_contig[(a, c)].append((int(s), int(e)))
    return por_contig, total


def parsear_encabezado(header):
    # reg_000001|GCA_000008085.1|AE017199.1|11653-22585|arrays_1
    partes = header.split("|")
    inicio, fin = partes[3].split("-")
    return partes[0], partes[1], partes[2], int(inicio), int(fin)


def intervalos_en_region(drs_contig, region_start, largo):
    """Convierte DR del contig a intervalos semiabiertos [i0, i1) de la region."""
    salida = []
    for s, e in drs_contig:
        i0 = s - region_start          # 0-based
        i1 = e - region_start + 1      # exclusivo: incluye el ultimo nucleotido
        if 0 <= i0 < largo and 0 < i1 <= largo:
            salida.append((i0, i1))
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats-csv", required=True,
                    help="crispr_repeats_validated.csv")
    ap.add_argument("--rejected-repeats", nargs="+", required=True,
                    help="rejected_repeats_with_subtype.csv rejected_repeats_without_subtype.csv")
    ap.add_argument("--regions-fasta", required=True,
                    help="extracted_regions.fasta")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = configurar_log(Path(args.log_dir))

    log.info("=" * 70)
    log.info("GENERACION DE MASCARAS (0 fondo, 1 DR, 2 excluida)")
    log.info("=" * 70)

    validadas, n_val = cargar_drs([args.repeats_csv])
    rechazadas, n_rech = cargar_drs(args.rejected_repeats)
    log.info(f"DR validadas en CSV:  {n_val:,}")
    log.info(f"DR rechazadas en CSV: {n_rech:,}")

    st = Counter()
    no_acgt_total = Counter()
    no_acgt_en_dr = Counter()

    with open(out / "extracted_regions_oneline.fasta", "w") as f_seq, \
         open(out / "crispr_masks.fasta", "w") as f_mask:
        for rec in SeqIO.parse(args.regions_fasta, "fasta"):
            st["regiones_inspeccionadas"] += 1
            reg_id, asm, contig, reg_start, _ = parsear_encabezado(rec.id)
            seq = str(rec.seq).upper()
            L = len(seq)

            iv_val = intervalos_en_region(validadas.get((asm, contig), []), reg_start, L)
            if not iv_val:
                st["regiones_sin_dr"] += 1
                continue
            iv_rech = intervalos_en_region(rechazadas.get((asm, contig), []), reg_start, L)

            mascara = bytearray(b"0" * L)
            for i0, i1 in iv_rech:                # primero las excluidas
                mascara[i0:i1] = b"2" * (i1 - i0)
            for i0, i1 in iv_val:                 # las validadas prevalecen
                mascara[i0:i1] = b"1" * (i1 - i0)

            st["regiones_escritas"] += 1
            st["dr_validadas_escritas"] += len(iv_val)
            st["dr_rechazadas_escritas"] += len(iv_rech)
            st["posiciones"] += L
            st["pos_1"] += mascara.count(b"1")
            st["pos_2"] += mascara.count(b"2")

            resto = seq.translate(TABLA_SIN_ACGT)
            if resto:
                no_acgt_total.update(resto)
                for i0, i1 in iv_val:
                    r = seq[i0:i1].translate(TABLA_SIN_ACGT)
                    if r:
                        no_acgt_en_dr.update(r)

            f_seq.write(f">{rec.description}\n{seq}\n")
            f_mask.write(f">{rec.description}\n{mascara.decode()}\n")

            if st["regiones_inspeccionadas"] % 2000 == 0:
                log.info(f"  inspeccionadas: {st['regiones_inspeccionadas']:,}")

    pos = st["posiciones"]
    lineas = [
        "=" * 70,
        "RESUMEN DE GENERACION DE MASCARAS",
        "=" * 70,
        "Convencion: coordenadas 1-based inclusivas; 0 fondo, 1 DR, 2 excluida",
        "",
        f"Regiones inspeccionadas:        {st['regiones_inspeccionadas']:,}",
        f"Regiones escritas (con DR):     {st['regiones_escritas']:,}   (esperado 21,617)",
        f"Regiones omitidas (sin DR):     {st['regiones_sin_dr']:,}",
        f"DR validadas escritas:          {st['dr_validadas_escritas']:,}   (esperado 734,838)",
        f"DR rechazadas escritas:         {st['dr_rechazadas_escritas']:,}",
        "",
        f"Posiciones totales:             {pos:,}   (esperado 444,532,179)",
        f"Posiciones DR (1):              {st['pos_1']:,} ({100 * st['pos_1'] / pos:.3f} %)"
        f"   (esperado 22,788,761)",
        f"Posiciones excluidas (2):       {st['pos_2']:,} ({100 * st['pos_2'] / pos:.4f} %)"
        f"   (esperado 17,620)",
        "",
        "CARACTERES DISTINTOS DE ACGT",
        f"  En todas las posiciones: {sum(no_acgt_total.values()):,} "
        f"({100 * sum(no_acgt_total.values()) / pos:.5f} %)",
    ]
    for c, n in no_acgt_total.most_common():
        lineas.append(f"    {c}: {n:,}")
    lineas.append(f"  Dentro de DR validadas: {sum(no_acgt_en_dr.values()):,}")
    for c, n in no_acgt_en_dr.most_common():
        lineas.append(f"    {c}: {n:,}")

    texto = "\n".join(lineas) + "\n"
    (out / "mask_generation_summary.txt").write_text(texto)
    for l in lineas:
        log.info(l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
