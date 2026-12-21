#!/usr/bin/env python3
"""
verificar_especificidad_barajado.py
Verificacion de especificidad de los umbrales de Jaccard con regiones de
VALIDACION barajadas (no se usa el conjunto de prueba ni el panel negativo).

El barajado conserva exactamente la composicion de dinucleotidos de cada
region (algoritmo de Altschul y Erickson 1985, via camino euleriano
aleatorio), pero destruye las repeticiones: cualquier arreglo predicho en
esas secuencias es un falso positivo.

Como el filtro de Jaccard se aplica a cada grupo despues del agrupamiento,
basta con correr la inferencia UNA vez con el filtro desactivado
(--sim_small 0 --sim_large 0) y aplicar despues cada par de umbrales sobre la
similitud registrada de cada arreglo. El resultado es identico a correr la
inferencia con cada umbral.

MODOS
  generar   Escribe una version barajada de un FASTA (misma cabecera).
  analizar  Para cada par de umbrales de Jaccard compara:
              - FP por Mbp en regiones barajadas (especificidad)
              - TP, FP, precision y exhaustividad de arreglos en las
                regiones de validacion reales (emparejamiento uno a uno,
                solapamiento reciproco >= 0.5; calcular_metricas_v4.py)

USO
  python verificar_especificidad_barajado.py generar \\
      --fasta particiones/genero/val_sequences.fasta \\
      --out   especificidad/genero_val_barajado.fasta --seed 42

  python verificar_especificidad_barajado.py analizar \\
      --particiones aleatoria genero \\
      --pred_barajado esp_pred/{p}_barajado --pred_real esp_pred/{p}_real \\
      --dir_particiones particiones --arrays_csv crispr_arrays_validated.csv \\
      --out_dir figuras_datos/especificidad_jaccard

Autora: Edna Cruz
Fecha: 2026-10-12
Actualizado 2026-12-08: la referencia de validacion usa el mismo criterio que
calcular_metricas_v4.py (--min_drs_ref, 3 por defecto; requiere --repeats_csv).
Con --min_drs_ref 0 se reproduce la version del 12-10-2026.
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from calcular_metricas_v4 import (arreglo_excluido, cargar_gt_arrays, cargar_gt_repeats,
                                  cargar_mascaras, excluir_referencia_corta, gt_local,
                                  pares_reciprocos, uno_a_uno)

PARES_PRINCIPALES = {
    "sin_filtro": (0.0, 0.0),
    "derivado_aleatoria": (0.19, 0.50),
    "derivado_genero": (0.26, 0.47),
    "borrador": (0.65, 0.50),
}
MALLA_CHICO = [0.0, 0.10, 0.15, 0.19, 0.26, 0.30, 0.40, 0.50, 0.65, 0.80]
N_CORTE = 6
MIN_DRS = 3


# =============================================================================
# Barajado de dinucleotidos
# =============================================================================

def barajar_dinucleotidos(seq, rng):
    """Permutacion aleatoria que conserva los conteos de cada dinucleotido.
    Camino euleriano en el grafo de transiciones (Altschul y Erickson 1985;
    Kandel et al. 1996)."""
    if len(seq) < 3:
        return seq
    sucesores = defaultdict(list)
    for a, b in zip(seq, seq[1:]):
        sucesores[a].append(b)
    ultimo = seq[-1]
    vertices = [v for v in sucesores if v != ultimo]
    # Arbol de "ultimas aristas" con raiz en el ultimo caracter
    while True:
        ultima = {v: rng.choice(sucesores[v]) for v in vertices}
        valido = True
        for v in vertices:
            visto, x = set(), v
            while x != ultimo:
                if x in visto:
                    valido = False
                    break
                visto.add(x)
                x = ultima[x]
            if not valido:
                break
        if valido:
            break
    pilas = {}
    for v, lista in sucesores.items():
        resto = list(lista)
        if v in ultima:
            resto.remove(ultima[v])
            rng.shuffle(resto)
            resto.append(ultima[v])
        else:
            rng.shuffle(resto)
        pilas[v] = resto[::-1]           # pop() toma desde el inicio barajado
    salida, x = [seq[0]], seq[0]
    for _ in range(len(seq) - 1):
        x = pilas[x].pop()
        salida.append(x)
    return "".join(salida)


def modo_generar(a):
    rng = random.Random(a.seed)
    n = 0
    with open(a.fasta) as fh, open(a.out, "w") as fo:
        cab, partes = None, []

        def volcar():
            nonlocal n
            if cab is not None:
                s = "".join(partes).upper()
                fo.write(f">{cab}\n{barajar_dinucleotidos(s, rng)}\n")
                n += 1

        for linea in fh:
            linea = linea.rstrip()
            if linea.startswith(">"):
                volcar()
                cab, partes = linea[1:], []
            else:
                partes.append(linea)
        volcar()
    print(f"{n:,} secuencias barajadas -> {a.out}")


# =============================================================================
# Analisis
# =============================================================================

def leer_arreglos(dir_pred):
    d = Path(dir_pred)
    arr = pd.read_csv(d / "arreglos_resumen.tsv", sep="\t")
    res = pd.read_csv(d / "resumen_por_genoma.tsv", sep="\t")
    arr = arr[arr["n_drs"] >= MIN_DRS].copy()
    arr["reg_id"] = arr["contig_id"].astype(str).str.split("|").str[0]
    return arr, float(res["long_total_nt"].sum()) / 1e6, int(res["n_bloques_brutos"].sum())


def pasa(arr, chico, grande):
    umbral = arr["n_drs"].le(N_CORTE).map({True: chico, False: grande})
    return arr[arr["sim_jaccard"] >= umbral]


def referencia_validacion(mascaras, gt_rep, gt_arr, encabezados, min_drs_ref):
    """Arreglos de referencia por region con el mismo criterio que calcular_metricas_v4.py:
    los de < min_drs_ref DR se excluyen y sus DR pasan a valor 2 en la mascara."""
    refs = {}
    for reg, (asm, contig, ini) in encabezados.items():
        m = mascaras.get(reg)
        if m is None:
            continue
        L = len(m)
        _, arrs, m2, _ = excluir_referencia_corta(gt_local(gt_rep.get(contig, []), ini, L),
                                                  gt_local(gt_arr.get((asm, contig), []), ini, L),
                                                  m, min_drs_ref)
        refs[reg], mascaras[reg] = arrs, m2
    return refs


def evaluar_real(arr, mascaras, refs, encabezados):
    """TP/FP de arreglos frente a la referencia, uno a uno, reciproco >= 0.5."""
    tp = fp = n_real = 0
    por_reg = defaultdict(list)
    for r, s, e in arr[["reg_id", "array_inicio", "array_fin"]].itertuples(index=False):
        por_reg[r].append((int(s), int(e)))
    for reg, (asm, contig, ini) in encabezados.items():
        m = mascaras.get(reg)
        if m is None:
            continue
        pred = [x for x in por_reg.get(reg, []) if not arreglo_excluido(x[0], x[1], m)]
        real = refs.get(reg, [])
        k = uno_a_uno(pares_reciprocos(pred, real, 0.5))
        tp += k
        fp += len(pred) - k
        n_real += len(real)
    return tp, fp, n_real


def etiquetar_real(arr, mascaras, refs, encabezados):
    """Marca cada arreglo predicho como TP o FP (para la distribucion de Jaccard)."""
    etiquetas = {}
    for reg, g in arr.groupby("reg_id"):
        m = mascaras[reg]
        real = refs.get(reg, [])
        pred = list(zip(g["array_inicio"].astype(int), g["array_fin"].astype(int)))
        pares = sorted(pares_reciprocos(pred, real, 0.5), reverse=True)
        usados_p, usados_r = set(), set()
        for _, i, j in pares:
            if i not in usados_p and j not in usados_r:
                usados_p.add(i)
                usados_r.add(j)
        for i, aid in enumerate(g["array_id"]):
            s, e = pred[i]
            etiquetas[aid] = ("excluido" if arreglo_excluido(s, e, m)
                              else "val_TP" if i in usados_p else "val_FP")
    return arr["array_id"].map(etiquetas)


def modo_analizar(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gt_arr = cargar_gt_arrays(a.arrays_csv)
    gt_rep = cargar_gt_repeats(a.repeats_csv)
    filas, dist, resumen = [], [], []

    def log(t=""):
        print(t)
        resumen.append(t)

    log("=" * 72)
    log(f"Referencia de validacion: arreglos con >= {a.min_drs_ref} DR (0 = completa)")
    log("ESPECIFICIDAD DE LOS UMBRALES DE JACCARD (validacion barajada)")
    log("=" * 72)
    for p in a.particiones:
        base = Path(a.dir_particiones) / p
        mascaras = cargar_mascaras(str(base / "val_masks.fasta"))
        encabezados = {}
        with open(base / "val_sequences.fasta") as fh:
            for linea in fh:
                if linea.startswith(">"):
                    c = linea[1:].strip().split()[0].split("|")
                    encabezados[c[0]] = (c[1], c[2], int(c[3].split("-")[0]))

        refs = referencia_validacion(mascaras, gt_rep, gt_arr, encabezados, a.min_drs_ref)
        barj, mbp_b, bloques_b = leer_arreglos(a.pred_barajado.format(p=p))
        real, mbp_r, _ = leer_arreglos(a.pred_real.format(p=p))
        log(f"\n--- {p} ---")
        log(f"Barajadas: {mbp_b:.1f} Mbp | bloques DR brutos {bloques_b:,} "
            f"({bloques_b / mbp_b:.2f} por Mbp) | arreglos >=3 DR sin filtro {len(barj):,}")

        real["origen"] = etiquetar_real(real, mascaras, refs, encabezados)
        barj["origen"] = "barajado"
        for df in (real, barj):
            dist.append(df.assign(particion=p)[["particion", "origen", "n_drs", "sim_jaccard"]])

        combos = [(n, c, g) for n, (c, g) in PARES_PRINCIPALES.items()]
        combos += [(f"malla_{c:.2f}_0.50", c, 0.50) for c in MALLA_CHICO]
        log(f"{'umbrales':<22}{'FP/Mbp barajado':>16}{'TP val':>8}{'FP val':>8}"
            f"{'Prec':>8}{'Rec':>8}")
        for nombre, c, g in combos:
            fb = pasa(barj, c, g)
            fr = pasa(real, c, g)
            tp, fp, n_real = evaluar_real(fr, mascaras, refs, encabezados)
            fila = dict(particion=p, umbrales=nombre, sim_small=c, sim_large=g,
                        fp_barajado=len(fb), fp_barajado_por_mbp=len(fb) / mbp_b,
                        fp_barajado_chicos=int((fb["n_drs"] <= N_CORTE).sum()),
                        tp_val=tp, fp_val=fp, n_real_val=n_real,
                        prec_arr_val=tp / max(tp + fp, 1), rec_arr_val=tp / max(n_real, 1))
            filas.append(fila)
            if not nombre.startswith("malla"):
                log(f"{nombre:<22}{fila['fp_barajado_por_mbp']:>16.3f}{tp:>8,}{fp:>8,}"
                    f"{fila['prec_arr_val']:>8.4f}{fila['rec_arr_val']:>8.4f}")

    pd.DataFrame(filas).to_csv(out / "especificidad_umbral_jaccard.tsv", sep="\t",
                               index=False, float_format="%.5f")
    pd.concat(dist).to_csv(out / "jaccard_distribucion.tsv", sep="\t", index=False,
                           float_format="%.5f")
    (out / "resumen.txt").write_text("\n".join(resumen) + "\n")
    print(f"\nResultados en {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="modo", required=True)
    g = sub.add_parser("generar")
    g.add_argument("--fasta", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=42)
    z = sub.add_parser("analizar")
    z.add_argument("--particiones", nargs="+", default=["aleatoria", "genero"])
    z.add_argument("--pred_barajado", required=True, help="Ruta con {p} para la particion")
    z.add_argument("--pred_real", required=True, help="Ruta con {p} para la particion")
    z.add_argument("--dir_particiones", required=True)
    z.add_argument("--arrays_csv", required=True)
    z.add_argument("--repeats_csv", required=True)
    z.add_argument("--min_drs_ref", type=int, default=3,
                   help="Arreglos de referencia con menos DR se excluyen (0 = referencia completa)")
    z.add_argument("--out_dir", default="figuras_datos/especificidad_jaccard")
    a = ap.parse_args()
    modo_generar(a) if a.modo == "generar" else modo_analizar(a)


if __name__ == "__main__":
    sys.exit(main())
