#!/usr/bin/env python3
"""
calcular_metricas_v4.py
Metricas a nivel de nucleotido (NT), repeticion directa (DR) y arreglo (ARR)
para el benchmark de CRISPR-UNet y las herramientas de referencia. El mismo
codigo se usa para todas las herramientas y lo importa
derivar_posprocesamiento.py, de modo que la seleccion de parametros en
validacion y la evaluacion en prueba usan exactamente las mismas metricas.

CAMBIOS RESPECTO A v3
  1. Solapamiento con coordenadas 1-based inclusivas: min(fin) - max(inicio) + 1.
     v3 omitia el +1, de modo que dos intervalos que comparten un solo
     nucleotido contaban como sin solapamiento.
  2. Criterio de arreglo reciproco estricto: el solapamiento debe cubrir al
     menos --umbral_arr de AMBOS arreglos (predicho y real). v3 dividia entre
     la longitud del mas corto, lo que permitia que un arreglo predicho que
     fusiona varios arreglos reales coincidiera con todos (comentario 8 del
     arbitraje). Se reportan tambien las cifras con el criterio de v3
     (columnas *_laxo) para comparar.
  3. Exclusiones: las posiciones con valor 2 en la mascara (DR de los arreglos
     de CRISPRCasFinder sin correspondencia en la referencia) no cuentan.
       NT : esas posiciones no son TP, FP, TN ni FN.
       DR : una DR predicha con >50 % de sus posiciones en valor 2 se ignora.
       ARR: un arreglo predicho se ignora si, entre las posiciones etiquetadas
            (1 o 2) que abarca, mas de la mitad tienen valor 2.
  4. Las mascaras se indexan por el primer campo del encabezado (reg_000006),
     de modo que sirven tanto las mascaras "clean" como las nuevas.
  5. Criterio unico de DR (comentario 8): emparejamiento uno a uno con
     solapamiento reciproco >= --umbral_dr (0.5 por defecto) sobre la DR
     predicha y la de referencia. Se reporta un analisis de sensibilidad con
     umbrales 1 nt, 0.25, 0.5, 0.75 y 0.9 (columnas f1_dr_s*).
  6. Emparejamiento de arreglos uno a uno (comentario 9): cada arreglo
     predicho coincide con a lo sumo un arreglo de referencia y viceversa,
     asignando primero los pares con mayor solapamiento reciproco.
  8. Criterio comun de arreglo reportable (--min_drs, 3 por defecto): antes
     del emparejamiento, para todas las herramientas se descartan los
     arreglos con menos de min_drs DR predichas dentro de su intervalo y las
     DR que no pertenecen a ningun arreglo conservado.
  9. Criterio simetrico para la referencia (--min_drs_ref, 3 por defecto): los
     arreglos de referencia con menos de min_drs_ref DR (CRISPRCasFinder
     reporta arreglos de 2 repeticiones) se tratan como excluidos, igual que
     los 211 arreglos sin correspondencia: no cuentan como FN y las
     predicciones sobre ellos no cuentan como FP. Asi la referencia y las
     predicciones usan el mismo criterio de arreglo reportable. Con
     --min_drs_ref 0 se evalua contra la referencia completa.
  7. Metrica a nivel de locus, independiente de los limites (comentario 9):
     un arreglo de referencia se recupera si alguna DR predicha lo toca
     (>= 1 nt); un arreglo predicho es correcto si toca algun arreglo de
     referencia.

ENTRADAS
  --extracted_dir  {herramienta}_drs.tsv y {herramienta}_arrays.tsv
                   (columnas reg_id, dr_start, dr_end / reg_id, arr_start, arr_end;
                   coordenadas 1-based locales a la region)
  --masks_fasta    mascaras 0/1/2 de las regiones evaluadas
  --id_mapping     reg_clean, assembly_id, contig_id, reg_start
  --repeats_csv    crispr_repeats_validated.csv
  --arrays_csv     crispr_arrays_validated.csv

Autora: Edna Cruz
Fecha: 2026-06-09 (v2) / 2026-08-31 (v3) / 2026-10-12 (v4)
"""

import argparse
import logging
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SENSIBILIDAD_DR = {"1nt": 0.0, "025": 0.25, "050": 0.5, "075": 0.75, "090": 0.9}

CLAVES_CONTEO = ["tp_nt", "tn_nt", "fp_nt", "fn_nt",
                 "match_dr", "fp_dr", "fn_dr", "excl_dr",
                 "tp_pred_arr", "tp_real_arr", "fp_arr", "fn_arr", "excl_arr",
                 "tp_pred_arr_laxo", "tp_real_arr_laxo", "fp_arr_laxo", "fn_arr_laxo",
                 "tp_pred_locus", "tp_real_locus", "arrs_ref_cortos",
                 "n_drs_pred", "n_drs_real", "n_arrs_pred", "n_arrs_real"] + \
                [f"match_dr_s{k}" for k in SENSIBILIDAD_DR]


# =============================================================================
# Carga
# =============================================================================

def clave_region(encabezado):
    return encabezado.strip().split()[0].split("|")[0]


def cargar_mascaras(ruta):
    mascaras, cid, partes = {}, None, []
    with open(ruta) as fh:
        for linea in fh:
            linea = linea.rstrip()
            if linea.startswith(">"):
                if cid is not None:
                    mascaras[cid] = np.frombuffer("".join(partes).encode(), np.uint8) - 48
                cid, partes = clave_region(linea[1:]), []
            else:
                partes.append(linea)
    if cid is not None:
        mascaras[cid] = np.frombuffer("".join(partes).encode(), np.uint8) - 48
    return mascaras


def cargar_gt_repeats(ruta):
    df = pd.read_csv(ruta, usecols=["contig_id", "start", "end"])
    gt = defaultdict(list)
    for c, s, e in df.itertuples(index=False):
        gt[str(c)].append((int(s), int(e)))
    return gt


def cargar_gt_arrays(ruta):
    df = pd.read_csv(ruta, usecols=["assembly_id", "contig_id", "start", "end"])
    gt = defaultdict(list)
    for a, c, s, e in df.itertuples(index=False):
        gt[(str(a), str(c))].append((int(s), int(e)))
    return gt


def cargar_predicciones(extracted_dir, herramienta):
    base = Path(extracted_dir)
    drs, arrs = defaultdict(list), defaultdict(list)
    p = base / f"{herramienta}_drs.tsv"
    if p.exists():
        df = pd.read_csv(p, sep="\t", usecols=["reg_id", "dr_start", "dr_end"])
        for r, s, e in df.itertuples(index=False):
            drs[str(r)].append((int(s), int(e)))
    p = base / f"{herramienta}_arrays.tsv"
    if p.exists():
        df = pd.read_csv(p, sep="\t", usecols=["reg_id", "arr_start", "arr_end"])
        for r, s, e in df.itertuples(index=False):
            arrs[str(r)].append((int(s), int(e)))
    return drs, arrs


def filtrar_reportables(drs, arrs, min_drs):
    """Conserva arreglos con >= min_drs DR dentro de su intervalo y solo esas DR."""
    if min_drs <= 0:
        return drs, arrs
    arrs_ok = [(a, b) for a, b in arrs if sum(a <= s and e <= b for s, e in drs) >= min_drs]
    drs_ok = [(s, e) for s, e in drs if any(a <= s and e <= b for a, b in arrs_ok)]
    return drs_ok, arrs_ok


def excluir_referencia_corta(drs_real, arrs_real, mask, min_drs_ref):
    """Arreglos de referencia con < min_drs_ref DR -> excluidos (valor 2)."""
    if min_drs_ref <= 0 or not arrs_real:
        return drs_real, arrs_real, mask, 0
    cortos = [(a, b) for a, b in arrs_real
              if sum(a <= s and e <= b for s, e in drs_real) < min_drs_ref]
    if not cortos:
        return drs_real, arrs_real, mask, 0
    mask = mask.copy()
    dentro = lambda s, e: any(a <= s and e <= b for a, b in cortos)
    for s, e in drs_real:
        if dentro(s, e):
            seg = mask[max(0, s - 1):e]
            seg[seg == 1] = 2
    drs_ok = [(s, e) for s, e in drs_real if not dentro(s, e)]
    arrs_ok = [x for x in arrs_real if x not in cortos]
    return drs_ok, arrs_ok, mask, len(cortos)


def gt_local(gt_lista, reg_start, L):
    """Coordenadas absolutas -> locales 1-based, solo las que inician en la region."""
    return [(s - reg_start + 1, e - reg_start + 1)
            for s, e in gt_lista if reg_start <= s < reg_start + L]


# =============================================================================
# Metricas por region
# =============================================================================

def solap(as_, ae, bs, be):
    """Solapamiento en nt entre intervalos 1-based inclusivos."""
    return max(0, min(ae, be) - max(as_, bs) + 1)


def dr_excluida(s, e, mask):
    seg = mask[max(0, s - 1):e]
    return len(seg) > 0 and np.count_nonzero(seg == 2) > 0.5 * len(seg)


def arreglo_excluido(s, e, mask):
    seg = mask[max(0, s - 1):e]
    etiq = np.count_nonzero(seg > 0)
    return etiq > 0 and np.count_nonzero(seg == 2) > 0.5 * etiq


def pares_reciprocos(pred, real, umbral):
    """Pares (puntaje, i, j) con solapamiento reciproco >= umbral.
    umbral = 0 equivale a solapamiento >= 1 nt. Puntaje = min de las dos fracciones."""
    pares = []
    for i, (ps, pe) in enumerate(pred):
        lp = pe - ps + 1
        for j, (rs, re_) in enumerate(real):
            ov = solap(ps, pe, rs, re_)
            if ov == 0:
                continue
            f = min(ov / lp, ov / (re_ - rs + 1))
            if f >= umbral:
                pares.append((f, i, j))
    return pares


def uno_a_uno(pares):
    """Asignacion voraz uno a uno, primero los pares con mayor puntaje."""
    usados_p, usados_r, n = set(), set(), 0
    for _, i, j in sorted(pares, reverse=True):
        if i not in usados_p and j not in usados_r:
            usados_p.add(i)
            usados_r.add(j)
            n += 1
    return n


def emparejar_drs(drs_pred, drs_real, umbral=0.5):
    return uno_a_uno(pares_reciprocos(drs_pred, drs_real, umbral))


def emparejar_arreglos_laxo(arrs_pred, arrs_real, umbral):
    """Criterio de v3: solapamiento / intervalo mas corto, muchos a muchos."""
    pred_ok, real_ok = set(), set()
    for i, (ps, pe) in enumerate(arrs_pred):
        for j, (rs, re_) in enumerate(arrs_real):
            ov = solap(ps, pe, rs, re_)
            if ov and ov / min(pe - ps + 1, re_ - rs + 1) >= umbral:
                pred_ok.add(i)
                real_ok.add(j)
    return len(pred_ok), len(real_ok)


def evaluar_region(drs_pred, arrs_pred, mask, drs_real, arrs_real, umbral_arr=0.5,
                   umbral_dr=0.5, min_drs_ref=3):
    """Conteos de una region. mask: 0 fondo, 1 DR, 2 excluida."""
    L = len(mask)
    c = dict.fromkeys(CLAVES_CONTEO, 0)
    drs_real, arrs_real, mask, c["arrs_ref_cortos"] = excluir_referencia_corta(
        drs_real, arrs_real, mask, min_drs_ref)

    drs_eval = [d for d in drs_pred if not dr_excluida(d[0], d[1], mask)]
    arrs_eval = [a for a in arrs_pred if not arreglo_excluido(a[0], a[1], mask)]
    c["excl_dr"] = len(drs_pred) - len(drs_eval)
    c["excl_arr"] = len(arrs_pred) - len(arrs_eval)

    # NT: todas las DR predichas (la mascara ya ignora las posiciones 2)
    pred = np.zeros(L, dtype=bool)
    for s, e in drs_pred:
        pred[max(0, s - 1):min(L, e)] = True
    real = mask == 1
    val = mask != 2
    c["tp_nt"] = int(np.count_nonzero(pred & real))
    c["fp_nt"] = int(np.count_nonzero(pred & ~real & val))
    c["fn_nt"] = int(np.count_nonzero(~pred & real))
    c["tn_nt"] = int(np.count_nonzero(~pred & ~real & val))

    m = emparejar_drs(drs_eval, drs_real, umbral_dr)
    c["match_dr"], c["fp_dr"], c["fn_dr"] = m, len(drs_eval) - m, len(drs_real) - m
    for k, u in SENSIBILIDAD_DR.items():
        c[f"match_dr_s{k}"] = emparejar_drs(drs_eval, drs_real, u)

    tp = uno_a_uno(pares_reciprocos(arrs_eval, arrs_real, umbral_arr))
    c["tp_pred_arr"] = c["tp_real_arr"] = tp
    c["fp_arr"], c["fn_arr"] = len(arrs_eval) - tp, len(arrs_real) - tp
    tp_p, tp_r = emparejar_arreglos_laxo(arrs_eval, arrs_real, umbral_arr)
    c["tp_pred_arr_laxo"], c["tp_real_arr_laxo"] = tp_p, tp_r
    c["fp_arr_laxo"], c["fn_arr_laxo"] = len(arrs_eval) - tp_p, len(arrs_real) - tp_r

    c["tp_real_locus"] = sum(any(solap(s, e, rs, re_) for s, e in drs_eval)
                             for rs, re_ in arrs_real)
    c["tp_pred_locus"] = sum(any(solap(s, e, rs, re_) for rs, re_ in arrs_real)
                             for s, e in arrs_eval)

    c["n_drs_pred"], c["n_drs_real"] = len(drs_eval), len(drs_real)
    c["n_arrs_pred"], c["n_arrs_real"] = len(arrs_eval), len(arrs_real)
    return c


def _sd(a, b):
    return a / b if b > 0 else 0.0


def resumir(c):
    """Metricas globales a partir de conteos sumados."""
    r = dict(c)
    tp, tn, fp, fn = c["tp_nt"], c["tn_nt"], c["fp_nt"], c["fn_nt"]
    r["prec_nt"], r["rec_nt"] = _sd(tp, tp + fp), _sd(tp, tp + fn)
    r["spec_nt"] = _sd(tn, tn + fp)
    r["f1_nt"] = _sd(2 * r["prec_nt"] * r["rec_nt"], r["prec_nt"] + r["rec_nt"])
    d = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    r["mcc_nt"] = (tp * tn - fp * fn) / d if d > 0 else 0.0
    m = c["match_dr"]
    r["prec_dr"], r["rec_dr"] = _sd(m, m + c["fp_dr"]), _sd(m, m + c["fn_dr"])
    r["f1_dr"] = _sd(2 * r["prec_dr"] * r["rec_dr"], r["prec_dr"] + r["rec_dr"])
    for k in SENSIBILIDAD_DR:
        mk = c[f"match_dr_s{k}"]
        p, rc = _sd(mk, c["n_drs_pred"]), _sd(mk, c["n_drs_real"])
        r[f"f1_dr_s{k}"] = _sd(2 * p * rc, p + rc)
    p, rc = _sd(c["tp_pred_locus"], c["n_arrs_pred"]), _sd(c["tp_real_locus"], c["n_arrs_real"])
    r["prec_locus"], r["rec_locus"], r["f1_locus"] = p, rc, _sd(2 * p * rc, p + rc)
    for suf in ["", "_laxo"]:
        tpp, tpr = c[f"tp_pred_arr{suf}"], c[f"tp_real_arr{suf}"]
        p = _sd(tpp, tpp + c[f"fp_arr{suf}"])
        rc = _sd(tpr, tpr + c[f"fn_arr{suf}"])
        r[f"prec_arr{suf}"], r[f"rec_arr{suf}"] = p, rc
        r[f"f1_arr{suf}"] = _sd(2 * p * rc, p + rc)
    return r


def evaluar_conjunto(drs_por_reg, arrs_por_reg, mascaras, id_map, gt_rep, gt_arr,
                     umbral_arr=0.5, por_region=False, umbral_dr=0.5, min_drs=3,
                     min_drs_ref=3):
    total = dict.fromkeys(CLAVES_CONTEO, 0)
    filas, sin_det = [], 0
    for reg_id, asm, contig, reg_start in id_map:
        mask = mascaras.get(reg_id)
        if mask is None:
            continue
        L = len(mask)
        dp, ap = filtrar_reportables(drs_por_reg.get(reg_id, []),
                                     arrs_por_reg.get(reg_id, []), min_drs)
        sin_det += int(not dp and not ap)
        c = evaluar_region(dp, ap, mask, gt_local(gt_rep.get(contig, []), reg_start, L),
                           gt_local(gt_arr.get((asm, contig), []), reg_start, L), umbral_arr,
                           umbral_dr, min_drs_ref)
        for k in CLAVES_CONTEO:
            total[k] += c[k]
        if por_region:
            filas.append(dict(reg_id=reg_id, assembly_id=asm, contig_id=contig, L=L, **c))
    r = resumir(total)
    r["regiones"] = len(id_map)
    r["regiones_sin_deteccion"] = sin_det
    return r, (pd.DataFrame(filas) if por_region else None)


def leer_id_mapping(ruta):
    df = pd.read_csv(ruta, sep="\t", dtype=str)
    return [(r, a, c, int(s)) for r, a, c, s in
            df[["reg_clean", "assembly_id", "contig_id", "reg_start"]].itertuples(index=False)]


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extracted_dir", required=True)
    ap.add_argument("--masks_fasta", required=True)
    ap.add_argument("--id_mapping", required=True)
    ap.add_argument("--repeats_csv", required=True)
    ap.add_argument("--arrays_csv", required=True)
    ap.add_argument("--out_dir", default="metricas_v4")
    ap.add_argument("--umbral_arr", type=float, default=0.5)
    ap.add_argument("--umbral_dr", type=float, default=0.5)
    ap.add_argument("--min_drs", type=int, default=3)
    ap.add_argument("--min_drs_ref", type=int, default=3,
                    help="0 = evaluar contra la referencia completa (incluye arreglos de 2 DR)")
    ap.add_argument("--tools", nargs="+",
                    default=["ccf", "crisprdetect", "pilercr", "crispridentify", "crispr_unet"])
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.FileHandler(out / "metricas_benchmark.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger(__name__)
    t0 = time.time()

    mascaras = cargar_mascaras(a.masks_fasta)
    id_map = leer_id_mapping(a.id_mapping)
    gt_rep, gt_arr = cargar_gt_repeats(a.repeats_csv), cargar_gt_arrays(a.arrays_csv)
    log.info(f"Mascaras {len(mascaras):,} | regiones {len(id_map):,} | "
             f"umbral DR {a.umbral_dr} | umbral ARR {a.umbral_arr}")

    resumenes = []
    for t in a.tools:
        drs, arrs = cargar_predicciones(a.extracted_dir, t)
        r, df = evaluar_conjunto(drs, arrs, mascaras, id_map, gt_rep, gt_arr,
                                 a.umbral_arr, por_region=True, umbral_dr=a.umbral_dr,
                                 min_drs=a.min_drs, min_drs_ref=a.min_drs_ref)
        r["herramienta"] = t
        resumenes.append(r)
        df.to_csv(out / f"{t}_por_region.tsv", sep="\t", index=False)
        log.info(f"{t:<15} NT F1 {r['f1_nt']:.4f} MCC {r['mcc_nt']:.4f} | "
                 f"DR P {r['prec_dr']:.4f} R {r['rec_dr']:.4f} F1 {r['f1_dr']:.4f} | "
                 f"DR F1 1nt {r['f1_dr_s1nt']:.4f} | LOCUS F1 {r['f1_locus']:.4f} | "
                 f"ARR F1 {r['f1_arr']:.4f} (laxo {r['f1_arr_laxo']:.4f}) | "
                 f"excluidas DR {r['excl_dr']:,} ARR {r['excl_arr']:,} | "
                 f"arreglos de referencia < {a.min_drs_ref} DR: {r['arrs_ref_cortos']:,}")
    cols = ["herramienta"] + [k for k in resumenes[0] if k != "herramienta"]
    pd.DataFrame(resumenes)[cols].to_csv(out / "resumen_benchmark.tsv", sep="\t",
                                         index=False, float_format="%.5f")
    log.info(f"Tiempo {time.time() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
