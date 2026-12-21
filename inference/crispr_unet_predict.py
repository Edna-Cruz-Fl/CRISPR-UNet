#!/usr/bin/env python3
"""
crispr_unet_predict.py
Motor unico de inferencia y posprocesamiento de CRISPR-UNet.

Reemplaza a batch_eval_sequnet_v6.py, predict_crispr_arrays_general_upgrade.py
y run_sequnet_metagenomica_upgrade.py. Acepta cualquier FASTA (regiones de
validacion o prueba, genomas completos, controles negativos, metagenomas);
el algoritmo es el mismo para todos. Las metricas se calculan aparte con
calcular_metricas_v3.py, el mismo codigo usado para las demas herramientas.

FLUJO
  1. Ventanas de max_len nt (el tamano de entrenamiento, leido del checkpoint)
     con paso max_len/2; la ultima ventana se alinea al extremo del contig,
     igual que en el entrenamiento. Contigs mas cortos que la ventana se
     rellenan con vectores cero. No se usa una sola pasada por contig porque
     GroupNorm normaliza sobre la longitud de la entrada.
  2. Inferencia por lotes que combinan ventanas de varios contigs (util con
     muchos contigs cortos). Codificacion IUPAC fraccional en GPU.
     Opcional: --tta_rc promedia la prediccion directa y la del complemento
     reverso (el modelo se entreno con aumento por complemento reverso).
  3. Combinacion de ventanas solapadas (--combinar):
       promedio : media de las probabilidades de las ventanas que cubren cada
                  posicion (borrador).
       centro   : cada posicion toma la prediccion de la ventana cuyo centro
                  esta mas cerca (estrategia overlap-tile de la U-Net); evita
                  los bordes de ventana, donde el relleno degrada la salida.
  4. Suavizado gaussiano (--sigma), umbral, eliminacion de tramos de 1 mas
     cortos que --min_one_run y relleno de huecos de 0 mas cortos que
     --min_zero_run (por defecto 1 = sin efecto, que era el comportamiento
     real del borrador; los valores se eligen en validacion).
  5. Bloques candidatos >= --min_dr_len; se descartan los que tienen mas de
     --max_n_frac de bases ambiguas (cualquier codigo distinto de ACGT).
  6. Agrupamiento greedy en arreglos (espaciador y longitud relativa) y
     filtro de similitud Jaccard de k-mers contra el centroide del grupo.

Los pasos 1-3 y la extraccion de bloques son vectorizados; producen las
mismas predicciones que la implementacion anterior con --combinar promedio
(salvo redondeo de punto flotante).

SALIDAS (en --out_dir)
  predicciones_por_contig.tsv, drs_predichos.tsv/.fasta, drs_filtrados_N.tsv,
  arreglos_candidatos.tsv, arreglos_resumen.tsv, singletons.tsv,
  resumen_por_genoma.tsv (tiempos de inferencia y posprocesamiento, tiempo de
  CPU, RSS pico y VRAM pico por archivo), reporte_final.txt,
  config_inferencia.json.
  Con --formato_benchmark: {herramienta}_drs.tsv y {herramienta}_arrays.tsv
  en el formato que lee calcular_metricas_v3.py (reg_id = primer campo del
  encabezado; coordenadas 1-based locales a la region) e id_mapping.tsv
  construido desde los encabezados reg_id|assembly|contig|inicio-fin|tag.
  Con --guardar_prob: probabilidades por posicion (float16, antes del
  suavizado) en prob_<archivo>.npz, para PR-AUC y calibracion.

USO
  # Regiones de validacion o prueba
  python crispr_unet_predict.py --fasta particiones/genero/test_sequences.fasta \\
      --ckpt runs/final/genero_s1/best.pth --out_dir pred/genero_test_s1 \\
      --formato_benchmark --guardar_prob

  # Genomas completos o metagenomas (lista de archivos)
  python crispr_unet_predict.py --lista lista.txt --dir_fasta /ruta/genomas/ \\
      --ckpt runs/final/aleatoria_s1/best.pth --out_dir pred/genomas_s1 --min_drs 3

Autora: Edna Cruz
Fecha: 2026-10-11
"""

import argparse
import gzip
import json
import os
import re
import resource
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from crispr_unet_model import TABLA_ONEHOT, cargar_modelo, codificar_secuencia

COD_PAD = len(TABLA_ONEHOT)          # indice de relleno -> vector cero
ACGT_MAX = 3                         # indices 0-3 = A, C, G, T


# =============================================================================
# Entrada
# =============================================================================

def leer_fasta(ruta):
    """Generador (id, descripcion, secuencia_mayusculas). Acepta .gz."""
    abrir = gzip.open if ruta.endswith(".gz") else open
    cid, desc, partes = None, "", []
    with abrir(ruta, "rt") as fh:
        for linea in fh:
            linea = linea.rstrip()
            if linea.startswith(">"):
                if cid is not None:
                    yield cid, desc, "".join(partes).upper()
                desc = linea[1:].strip()
                cid = desc.split()[0] if desc else ""
                partes = []
            elif linea:
                partes.append(linea)
    if cid is not None:
        yield cid, desc, "".join(partes).upper()


_NOMBRE_RE = re.compile(r"^G(\d+)_(.+)\.(fasta|fna|fa)(\.gz)?$", re.IGNORECASE)


def grupo_desde_nombre(nombre):
    m = _NOMBRE_RE.match(os.path.basename(nombre))
    return int(m.group(1)) if m else 0


def inicios_ventanas(L, W, paso):
    if L <= W:
        return np.array([0], dtype=np.int64)
    ini = np.arange(0, L - W + 1, paso, dtype=np.int64)
    if ini[-1] != L - W:
        ini = np.append(ini, L - W)
    return ini


# =============================================================================
# Inferencia por lotes entre contigs
# =============================================================================

class Inferidor:
    def __init__(self, modelo, W, device, batch, tta_rc=False, amp=False):
        self.modelo, self.W, self.device = modelo, W, device
        self.batch, self.tta_rc, self.amp = batch, tta_rc, amp
        tabla = np.vstack([TABLA_ONEHOT, np.zeros((1, 4), np.float32)])
        self.tabla = torch.from_numpy(tabla).to(device)
        self.rango = torch.arange(W, device=device)

    @torch.inference_mode()
    def predecir_ventanas(self, codigos_concat, offsets):
        """codigos_concat: uint8 (N,), offsets: inicio de cada ventana en el arreglo.
        Devuelve probabilidades float32 (n_ventanas, W) en CPU."""
        cod = torch.from_numpy(codigos_concat).to(self.device).long()
        off = torch.from_numpy(offsets).to(self.device)
        salida = np.empty((len(offsets), self.W), dtype=np.float32)
        for i in range(0, len(offsets), self.batch):
            idx = off[i:i + self.batch, None] + self.rango[None, :]
            x = self.tabla[cod[idx]].permute(0, 2, 1).contiguous()     # (B,4,W)
            with torch.autocast(device_type=self.device.type, enabled=self.amp):
                p = torch.sigmoid(self.modelo(x).float()).squeeze(1)
                if self.tta_rc:
                    xr = torch.flip(x, dims=[1, 2])
                    pr = torch.sigmoid(self.modelo(xr).float()).squeeze(1)
                    p = 0.5 * (p + torch.flip(pr, dims=[1]))
            salida[i:i + len(idx)] = p.cpu().numpy()
        return salida


def combinar_ventanas(probs, inicios, L, W, modo):
    """Probabilidad por posicion a partir de ventanas solapadas."""
    if L <= W:
        return probs[0, :L].copy()
    if modo == "promedio":
        acum = np.zeros(L, dtype=np.float64)
        cnt = np.zeros(L, dtype=np.int32)
        for k, s in enumerate(inicios):
            acum[s:s + W] += probs[k]
            cnt[s:s + W] += 1
        return (acum / cnt).astype(np.float32)
    if modo == "centro":
        centros = inicios + (W - 1) / 2.0
        p = np.arange(L)
        k = np.clip(np.searchsorted(centros, p), 1, len(centros) - 1)
        izq = np.abs(p - centros[k - 1]) <= np.abs(centros[k] - p)
        k = np.where(izq, k - 1, k)
        return probs[k, p - inicios[k]]
    raise ValueError(modo)


# =============================================================================
# Posprocesamiento
# =============================================================================

def tramos(binario):
    """Inicios y fines (exclusivos) de los tramos de 1."""
    d = np.diff(np.concatenate([[0], binario.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def filtrar_tramos(pred, min_one_run, min_zero_run):
    """Elimina tramos de 1 cortos y rellena huecos de 0 cortos.

    Nota: smooth_binary_sequence del borrador calculaba np.diff sobre uint8,
    donde 0 - 1 = 255 y no -1; nunca encontraba fines de tramo y el filtro no
    tenia efecto. Con min_one_run = min_zero_run = 1 esta funcion reproduce
    ese comportamiento efectivo.
    """
    pred = pred.astype(np.uint8).copy()
    s, e = tramos(pred)
    for a, b in zip(s[(e - s) < min_one_run], e[(e - s) < min_one_run]):
        pred[a:b] = 0
    inv = 1 - pred
    s, e = tramos(inv)
    for a, b in zip(s[(e - s) < min_zero_run], e[(e - s) < min_zero_run]):
        inv[a:b] = 0
    return 1 - inv


def bloques_desde_prediccion(pred, codigos, seq, min_dr_len):
    s, e = tramos(pred)
    ok = (e - s) >= min_dr_len
    bloques = []
    for a, b in zip(s[ok], e[ok]):
        amb = int(np.count_nonzero(codigos[a:b] > ACGT_MAX))
        bloques.append({"inicio": int(a), "fin": int(b - 1), "largo": int(b - a),
                        "seq": seq[a:b], "frac_n": amb / (b - a)})
    return bloques


@lru_cache(maxsize=200000)
def kmers(seq, k):
    if len(seq) < k:
        return frozenset()
    return frozenset(seq[i:i + k] for i in range(len(seq) - k + 1))


def centroide_kmers(seqs, k):
    umbral = (len(seqs) + 1) // 2
    conteo = Counter()
    for s in seqs:
        conteo.update(kmers(s, k))
    return frozenset(km for km, c in conteo.items() if c >= umbral)


def jaccard_vs(ka, centro):
    u = ka | centro
    return len(ka & centro) / len(u) if u else 0.0


def similitud_grupo(seqs, k):
    if len(seqs) <= 1:
        return 1.0, kmers(seqs[0], k) if seqs else frozenset()
    centro = centroide_kmers(seqs, k)
    if not centro:
        return 0.0, frozenset()
    return float(np.mean([jaccard_vs(kmers(s, k), centro) for s in seqs])), centro


def agrupar_en_arreglos(bloques, a):
    """Agrupamiento greedy + filtro Jaccard (mismo criterio que el borrador)."""
    if not bloques:
        return [], [], []
    grupos, actual, semilla = [], [bloques[0]], bloques[0]["largo"]
    for curr in bloques[1:]:
        prev = actual[-1]
        esp = curr["inicio"] - prev["fin"] - 1
        tol = max(1, int(semilla * a.dr_len_tol_pct))
        if a.spacer_min <= esp <= a.spacer_max and abs(curr["largo"] - semilla) <= tol:
            actual.append(curr)
        else:
            grupos.append(actual)
            actual, semilla = [curr], curr["largo"]
    grupos.append(actual)

    validos, sing_dist, sing_sim = [], [], []
    for g in grupos:
        if len(g) < a.min_drs:
            sing_dist.extend((b, "distancia_o_longitud") for b in g)
            continue
        umbral = a.sim_small if len(g) <= a.n_drs_corte else a.sim_large
        sim, centro = similitud_grupo([b["seq"] for b in g], a.kmer_k)
        if sim >= umbral:
            validos.append((g, sim, centro))
        else:
            sing_sim.extend((b, f"baja_similitud_jaccard={sim:.3f}_umbral={umbral}_n={len(g)}drs")
                            for b in g)
    return validos, sing_dist, sing_sim


def confianza(n):
    return "ALTA" if n >= 4 else ("MEDIA" if n == 3 else "BAJA")


# =============================================================================
# Salidas
# =============================================================================

CABECERAS = {
    "predicciones_por_contig.tsv": "archivo\tgrupo\tcontig_id\tlong_contig\tn_bloques_brutos\t"
        "n_filtrados_N\tn_bloques_limpios\tn_arreglos\tn_drs_en_arreglos\tn_singletons",
    "drs_predichos.tsv": "archivo\tgrupo\tcontig_id\tdr_global_id\tpred_inicio\tpred_fin\t"
        "pred_largo\tfrac_N\tpred_seq",
    "drs_filtrados_N.tsv": "archivo\tgrupo\tcontig_id\tdr_global_id\tpred_inicio\tpred_fin\t"
        "pred_largo\tfrac_N\tpred_seq",
    "arreglos_candidatos.tsv": "array_id\tarchivo\tgrupo\tcontig_id\tdr_num_en_arreglo\t"
        "dr_global_id\tconfianza\tpred_inicio\tpred_fin\tpred_largo\tpred_seq\t"
        "spacer_siguiente_nt\tjaccard_vs_centroide",
    "arreglos_resumen.tsv": "array_id\tarchivo\tgrupo\tcontig_id\tconfianza\tn_drs\t"
        "array_inicio\tarray_fin\tarray_largo_nt\tdr_len_media\tdr_len_min\tdr_len_max\t"
        "spacer_media\tspacer_min\tspacer_max\tsim_jaccard\tseq_dr_semilla",
    "singletons.tsv": "archivo\tgrupo\tcontig_id\tdr_global_id\tpred_inicio\tpred_fin\t"
        "pred_largo\tpred_seq\trazon_singleton",
    "resumen_por_genoma.tsv": "archivo\tgrupo\tn_contigs\tlong_total_nt\tn_ventanas\t"
        "n_bloques_brutos\tn_filtrados_N\tn_bloques_limpios\tn_arreglos\tn_drs_en_arreglos\t"
        "n_singletons\tt_lectura_seg\tt_inferencia_seg\tt_posproceso_seg\ttiempo_seg\t"
        "nt_por_seg\tdispositivo\thilos_cpu\tcpu_seg\trss_pico_mb\tvram_pico_mb",
}


class Escritor:
    def __init__(self, out_dir, herramienta, benchmark):
        self.f = {}
        for nombre, cab in CABECERAS.items():
            self.f[nombre] = open(os.path.join(out_dir, nombre), "w")
            self.f[nombre].write(cab + "\n")
        self.fa = open(os.path.join(out_dir, "drs_predichos.fasta"), "w")
        self.bench = None
        if benchmark:
            self.bench = (open(os.path.join(out_dir, f"{herramienta}_drs.tsv"), "w"),
                          open(os.path.join(out_dir, f"{herramienta}_arrays.tsv"), "w"))
            self.bench[0].write("reg_id\tarray_id\tdr_start\tdr_end\tdr_len\tdr_seq\n")
            self.bench[1].write("reg_id\tarray_id\tarr_start\tarr_end\tn_drs\n")
            self.mapa = open(os.path.join(out_dir, "id_mapping.tsv"), "w")
            self.mapa.write("reg_clean\treg_original\tassembly_id\tcontig_id\treg_start\t"
                            "reg_end\tarrays_tag\tcoords\tlargo_bp\n")
        self.dr_id = 0
        self.arr_id = 0

    def w(self, nombre, *campos):
        self.f[nombre].write("\t".join(str(c) for c in campos) + "\n")

    def contig(self, archivo, grupo, cid, L, brutos, filt_n, limpios, validos, sing):
        for b in brutos:
            self.dr_id += 1
            b["gid"] = f"DR_{self.dr_id:08d}"
            self.w("drs_predichos.tsv", archivo, grupo, cid, b["gid"], b["inicio"] + 1,
                   b["fin"] + 1, b["largo"], f"{b['frac_n']:.3f}", b["seq"])
            self.fa.write(f">{b['gid']}|{cid}|{b['inicio'] + 1}-{b['fin'] + 1}|"
                          f"len={b['largo']}|N={b['frac_n']:.2f}\n{b['seq']}\n")
        for b in filt_n:
            self.w("drs_filtrados_N.tsv", archivo, grupo, cid, b["gid"], b["inicio"] + 1,
                   b["fin"] + 1, b["largo"], f"{b['frac_n']:.3f}", b["seq"])
        n_drs_arr = 0
        for g, sim, centro in validos:
            self.arr_id += 1
            aid = f"ARR_{self.arr_id:07d}"
            conf = confianza(len(g))
            n_drs_arr += len(g)
            esp = [g[i]["inicio"] - g[i - 1]["fin"] - 1 for i in range(1, len(g))]
            for j, b in enumerate(g):
                sig = esp[j] if j < len(esp) else ""
                self.w("arreglos_candidatos.tsv", aid, archivo, grupo, cid, j + 1, b["gid"],
                       conf, b["inicio"] + 1, b["fin"] + 1, b["largo"], b["seq"], sig,
                       f"{jaccard_vs(kmers(b['seq'], ARGS.kmer_k), centro):.4f}")
            lon = [b["largo"] for b in g]
            self.w("arreglos_resumen.tsv", aid, archivo, grupo, cid, conf, len(g),
                   g[0]["inicio"] + 1, g[-1]["fin"] + 1, g[-1]["fin"] - g[0]["inicio"] + 1,
                   f"{np.mean(lon):.2f}", min(lon), max(lon),
                   f"{np.mean(esp):.2f}" if esp else 0, min(esp) if esp else 0,
                   max(esp) if esp else 0, f"{sim:.4f}", g[0]["seq"])
            if self.bench:
                rid = cid.split("|")[0]
                self.bench[1].write(f"{rid}\t{aid}\t{g[0]['inicio'] + 1}\t"
                                    f"{g[-1]['fin'] + 1}\t{len(g)}\n")
                for b in g:
                    self.bench[0].write(f"{rid}\t{aid}\t{b['inicio'] + 1}\t{b['fin'] + 1}\t"
                                        f"{b['largo']}\t{b['seq']}\n")
        for b, razon in sing:
            self.w("singletons.tsv", archivo, grupo, cid, b["gid"], b["inicio"] + 1,
                   b["fin"] + 1, b["largo"], b["seq"], razon)
        if self.bench:
            p = cid.split("|")
            if len(p) >= 4 and "-" in p[3]:       # encabezado de region del dataset
                ini, fin = p[3].split("-")
                self.mapa.write(f"{p[0]}\t{cid}\t{p[1]}\t{p[2]}\t{ini}\t{fin}\t"
                                f"{p[4] if len(p) > 4 else ''}\t{p[3]}\t{L}\n")
        self.w("predicciones_por_contig.tsv", archivo, grupo, cid, L, len(brutos),
               len(filt_n), len(limpios), len(validos), n_drs_arr, len(sing))
        return n_drs_arr

    def cerrar(self):
        for f in self.f.values():
            f.close()
        self.fa.close()
        if self.bench:
            for f in self.bench:
                f.close()
            self.mapa.close()


# =============================================================================
# Principal
# =============================================================================

def procesar_archivo(ruta, inferidor, esc, a, W, paso, device):
    nombre = os.path.basename(ruta)
    grupo = grupo_desde_nombre(nombre)
    t0 = time.time()
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    st = Counter()
    t_inf = t_pos = t_lec = 0.0
    probs_guardar = {}

    def procesar_lote(lote):
        nonlocal t_inf, t_pos
        # Arreglo concatenado de codigos (contigs cortos rellenados) y offsets
        partes, offsets, pos = [], [], 0
        for cid, seq, cod in lote:
            L = len(cod)
            c = cod if L >= W else np.concatenate([cod, np.full(W - L, COD_PAD, np.uint8)])
            ini = inicios_ventanas(L, W, paso)
            partes.append(c)
            offsets.append(ini + pos)
            pos += len(c)
        offs = np.concatenate(offsets)
        st["ventanas"] += len(offs)
        t1 = time.time()
        probs = inferidor.predecir_ventanas(np.concatenate(partes), offs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf += time.time() - t1

        t1 = time.time()
        k0 = 0
        for cid, seq, cod in lote:
            L = len(cod)
            ini = inicios_ventanas(L, W, paso)
            pw = probs[k0:k0 + len(ini)]
            k0 += len(ini)
            prob = combinar_ventanas(pw, ini, L, W, a.combinar)
            if a.guardar_prob:
                probs_guardar[cid] = prob.astype(np.float16)
            if a.sigma > 0:
                prob = gaussian_filter1d(prob, sigma=a.sigma)
            pred = filtrar_tramos(prob >= a.threshold, a.min_one_run, a.min_zero_run)
            brutos = bloques_desde_prediccion(pred, cod, seq, a.min_dr_len)
            limpios = [b for b in brutos if b["frac_n"] <= a.max_n_frac]
            filt_n = [b for b in brutos if b["frac_n"] > a.max_n_frac]
            validos, s_dist, s_sim = agrupar_en_arreglos(limpios, a)
            n_drs_arr = esc.contig(nombre, grupo, cid, L, brutos, filt_n, limpios,
                                   validos, s_dist + s_sim)
            st["contigs"] += 1
            st["nt"] += L
            st["brutos"] += len(brutos)
            st["filt_n"] += len(filt_n)
            st["limpios"] += len(limpios)
            st["arreglos"] += len(validos)
            st["drs_arr"] += n_drs_arr
            st["sing"] += len(s_dist) + len(s_sim)
        t_pos += time.time() - t1

    lote, n_vent = [], 0
    t1 = time.time()
    for cid, _, seq in leer_fasta(ruta):
        if not seq:
            continue
        cod = codificar_secuencia(seq)
        lote.append((cid, seq, cod))
        n_vent += len(inicios_ventanas(len(cod), W, paso))
        if n_vent >= a.ventanas_por_lote:
            t_lec += time.time() - t1
            procesar_lote(lote)
            lote, n_vent = [], 0
            t1 = time.time()
    t_lec += time.time() - t1
    if lote:
        procesar_lote(lote)

    if a.guardar_prob and probs_guardar:
        base = re.sub(r"\.(fasta|fna|fa)(\.gz)?$", "", nombre, flags=re.I)
        np.savez_compressed(os.path.join(a.out_dir, f"prob_{base}.npz"), **probs_guardar)

    total = time.time() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    vram = (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else 0.0
    esc.w("resumen_por_genoma.tsv", nombre, grupo, st["contigs"], st["nt"], st["ventanas"],
          st["brutos"], st["filt_n"], st["limpios"], st["arreglos"], st["drs_arr"], st["sing"],
          f"{t_lec:.2f}", f"{t_inf:.2f}", f"{t_pos:.2f}", f"{total:.2f}",
          f"{st['nt'] / max(total, 1e-9):.0f}", device.type, torch.get_num_threads(),
          f"{cpu:.2f}", f"{ru1.ru_maxrss / 1024:.0f}", f"{vram:.0f}")
    print(f"  {nombre}: {st['contigs']:,} contigs | {st['nt']:,} nt | "
          f"{st['arreglos']:,} arreglos | inferencia {t_inf:.1f} s | "
          f"posproceso {t_pos:.1f} s | total {total:.1f} s")
    return st, total


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ent = ap.add_argument_group("entrada")
    ent.add_argument("--fasta", nargs="+", help="Uno o mas archivos FASTA (.gz aceptado)")
    ent.add_argument("--lista", help="Archivo con nombres de FASTA (uno por linea)")
    ent.add_argument("--dir_fasta", help="Directorio de los FASTA de --lista")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default=None, help="cuda | cpu (por defecto cuda si existe)")
    ap.add_argument("--threads", type=int, default=None,
                    help="Hilos de CPU para PyTorch (comparacion con presupuesto de nucleos fijo)")

    inf = ap.add_argument_group("inferencia")
    inf.add_argument("--stride", type=int, default=None, help="Por defecto max_len/2")
    inf.add_argument("--batch_size", type=int, default=512)
    inf.add_argument("--ventanas_por_lote", type=int, default=65536,
                     help="Ventanas acumuladas (entre contigs) antes de inferir")
    inf.add_argument("--combinar", choices=["promedio", "centro"], default="promedio")
    inf.add_argument("--tta_rc", action="store_true")
    inf.add_argument("--amp", action="store_true", help="Precision mixta (verificar antes)")

    pp = ap.add_argument_group("posprocesamiento")
    pp.add_argument("--threshold", type=float, default=0.5)
    pp.add_argument("--sigma", type=float, default=1.0)
    # Por defecto 1 (sin efecto): en el borrador estos filtros no se aplicaban
    # en la practica (ver filtrar_tramos). Su valor se decide en validacion.
    pp.add_argument("--min_one_run", type=int, default=1)
    pp.add_argument("--min_zero_run", type=int, default=1)
    pp.add_argument("--min_dr_len", type=int, default=20)
    pp.add_argument("--max_n_frac", type=float, default=0.10)
    pp.add_argument("--spacer_min", type=int, default=20)
    pp.add_argument("--spacer_max", type=int, default=120)
    pp.add_argument("--dr_len_tol_pct", type=float, default=0.15)
    pp.add_argument("--min_drs", type=int, default=2)
    pp.add_argument("--kmer_k", type=int, default=7)
    pp.add_argument("--sim_small", type=float, default=0.65)
    pp.add_argument("--sim_large", type=float, default=0.50)
    pp.add_argument("--n_drs_corte", type=int, default=6,
                    help="Arreglos con <= este numero de DR usan sim_small")

    sal = ap.add_argument_group("salida")
    sal.add_argument("--formato_benchmark", action="store_true")
    sal.add_argument("--herramienta", default="crispr_unet")
    sal.add_argument("--guardar_prob", action="store_true")
    a = ap.parse_args()
    ARGS = a

    if a.fasta:
        rutas = a.fasta
    elif a.lista and a.dir_fasta:
        with open(a.lista) as fh:
            rutas = [os.path.join(a.dir_fasta, l.strip()) for l in fh if l.strip()]
    else:
        ap.error("Indique --fasta o --lista con --dir_fasta")

    os.makedirs(a.out_dir, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    modelo, cfg = cargar_modelo(a.ckpt, device)
    W = cfg["max_len"]
    paso = a.stride or W // 2

    conf = dict(vars(a), ventana=W, paso=paso, modelo=cfg, dispositivo=str(device),
                inicio=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(a.out_dir, "config_inferencia.json"), "w") as fh:
        json.dump(conf, fh, indent=2, default=list)

    print("=" * 70)
    print(f"  CRISPR-UNet | inferencia | {device} | ventana {W} | paso {paso} | "
          f"combinar={a.combinar} | tta_rc={a.tta_rc}")
    print(f"  Checkpoint: {a.ckpt}")
    print(f"  Archivos: {len(rutas)}")
    print("=" * 70)

    inferidor = Inferidor(modelo, W, device, a.batch_size, a.tta_rc, a.amp)
    esc = Escritor(a.out_dir, a.herramienta, a.formato_benchmark)
    tot, t_total = Counter(), 0.0
    for i, ruta in enumerate(rutas, 1):
        if not os.path.exists(ruta):
            print(f"  AVISO: no existe {ruta}; se omite")
            continue
        print(f"[{i}/{len(rutas)}]", end="")
        st, t = procesar_archivo(ruta, inferidor, esc, a, W, paso, device)
        tot.update(st)
        t_total += t
    esc.cerrar()

    lineas = [
        "=" * 70, "REPORTE FINAL CRISPR-UNet", "=" * 70,
        f"Checkpoint: {a.ckpt}", f"Ventana {W} | paso {paso} | combinar {a.combinar} | "
        f"tta_rc {a.tta_rc} | sigma {a.sigma} | umbral {a.threshold}",
        f"Archivos: {len(rutas)} | contigs: {tot['contigs']:,} | nt: {tot['nt']:,}",
        f"Bloques brutos: {tot['brutos']:,} | filtrados por N: {tot['filt_n']:,} | "
        f"limpios: {tot['limpios']:,}",
        f"Arreglos: {tot['arreglos']:,} | DR en arreglos: {tot['drs_arr']:,} | "
        f"singletons: {tot['sing']:,}",
        f"Tiempo total: {t_total:.1f} s | {tot['nt'] / max(t_total, 1e-9):,.0f} nt/s",
    ]
    with open(os.path.join(a.out_dir, "reporte_final.txt"), "w") as fh:
        fh.write("\n".join(lineas) + "\n")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
