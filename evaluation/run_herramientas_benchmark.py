#!/usr/bin/env python3
"""
run_herramientas_benchmark.py
Ejecuta las herramientas de referencia sobre un FASTA de prueba con el MISMO
presupuesto de nucleos para todas (comentario 10 del arbitraje), mide los
recursos usados y deja las predicciones en el formato estandar que lee
calcular_metricas_v4.py ({herramienta}_drs.tsv y {herramienta}_arrays.tsv).

COMO USA CADA HERRAMIENTA EL PRESUPUESTO (--n_cpu)
  crisprdetect   por defecto (--crisprdetect_modo secuencia) cada region en su
                 propio proceso con -T 1 y n_cpu procesos simultaneos, igual que
                 PILER-CR: escala mejor que -T (en 16 regiones, -T 8 solo redujo el
                 tiempo 1.9 veces) y garantiza que cada region se analiza de forma
                 independiente. Con --crisprdetect_modo nativo usa -T n_cpu sobre el
                 multifasta completo. Con --crisprdetect_modo partes divide el FASTA
                 en n_cpu partes procesadas simultaneamente con -T 1 (como CCF);
                 pensado para metagenomas con cientos de miles de contigs, donde
                 lanzar un proceso por contig tiene un costo de arranque excesivo.
                 Debe verificarse con --verificar antes de usarse.
  crispridentify por defecto (--crispridentify_modo secuencia) los archivos por
                 secuencia se reparten en n_cpu grupos y cada grupo se procesa con una
                 instancia de un solo nucleo (--cpu 1) en su propio directorio de
                 trabajo (CRISPRidentify crea temporales en su directorio), igual que
                 las demas herramientas. En la verificacion con 16 regiones, 1 grupo,
                 8 grupos y el modo paralelo interno (--parallel True --cpu 8) dieron
                 las mismas 674 DR; la combinacion --parallel True --cpu 1 dio 714 DR
                 y no se usa. Con --crispridentify_modo nativo se usa el modo interno. El modo
                 --file de CRISPRidentify divide el multifasta internamente con
                 comandos de shell que fallan con los encabezados; la division
                 previa en Python reproduce lo que hace --file sin ese error.
  ccf            de un solo hilo: el FASTA se divide en n_cpu partes
                 balanceadas por longitud, cada una en su propio directorio de
                 trabajo (CRISPRCasFinder escribe temporales con nombre fijo en
                 su directorio de trabajo; con directorios separados las
                 corridas simultaneas no se pisan).
  pilercr        de un solo hilo y, a diferencia de CCF, sus predicciones dependen
                 de las demas secuencias del archivo de entrada (busca familias de
                 repeticiones sobre todo el archivo): la verificacion con 64 regiones
                 dio resultados distintos al dividir el FASTA. Por eso cada region se
                 analiza en su propio proceso (--pilercr_modo secuencia, por defecto),
                 con n_cpu procesos simultaneos; asi la prediccion de una region no
                 depende de que otras secuencias haya en el lote. Con
                 --pilercr_modo archivo se corre el archivo completo en un solo
                 proceso (uso nativo; adecuado para una muestra metagenomica).

PARAMETROS (minimo de 3 repeticiones en todas)
  ccf            -keep -minDR 20            (CRT interno: minimo 3 repeticiones)
  crisprdetect   -array_quality_score_cutoff 3 -minimum_no_of_repeats 3
  crispridentify --min_repeats 3 --cas False --is_element False --fasta_report True
  pilercr        -noinfo -minarray 3

LIMITE ESTRICTO DE NUCLEOS
  Algunas herramientas lanzan hilos internos (bibliotecas numericas, programas
  auxiliares) aunque se les pida un solo nucleo; en la primera corrida CCF y
  CRISPRidentify usaron ~125 nucleos efectivos con un presupuesto de 32. Por eso
  el proceso fija su afinidad a n_cpu nucleos (os.sched_setaffinity; todos los
  procesos hijos la heredan) y define OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1.
  La utilizacion registrada no puede superar 1.0.

RECURSOS REGISTRADOS (recursos_<herramienta>.json)
  tiempo de pared, tiempo de CPU (usuario + sistema de todos los procesos
  hijos), memoria residente pico del mayor proceso, Mbp/h y Mbp/(nucleo*h).

VERIFICACION DE LA PARALELIZACION (--verificar)
  Corre la herramienta sobre las primeras --verificar secuencias con 1 parte y
  con n_cpu partes y compara las DR predichas. La division del FASTA no debe
  cambiar ninguna prediccion; si cambia, el script lo reporta.

USO
  python run_herramientas_benchmark.py --tool ccf --fasta test_sequences_clean.fasta \\
      --n_cpu 32 --out_dir bench/aleatoria/ccf [--verificar 64]

  Cada herramienta requiere su ambiente conda activo (ccf -> crispr,
  crisprdetect -> crisprdetect, crispridentify -> CRISPRidentify, pilercr -> piler).
  Debe estar en la misma carpeta que extraer_predicciones_benchmark.py.

Autora: Edna Cruz
Fecha: 2026-10-12
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import resource
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

import extraer_predicciones_benchmark as EX

RUTAS = {
    "ccf_dir": "/home/ecruzf/CRISPRCasFinder/CRISPRCasFinder",
    "crisprdetect_pl": "/home/ecruzf/CRISPRDetect/CRISPRDetect_2.2/CRISPRDetect.pl",
    "ci_dir": "/home/ecruzf/CRISPRidentify",
}
PARAMS = {
    "ccf": "-keep -minDR 20",
    "crisprdetect": "-array_quality_score_cutoff 3 -minimum_no_of_repeats 3",
    "crispridentify": "--min_repeats 3 --cas False --is_element False --fasta_report True",
    "pilercr": "-noinfo -minarray 3",
}


# =============================================================================
# Utilidades
# =============================================================================

def leer_fasta(ruta, limite=None):
    regs, cab, partes = [], None, []
    with open(ruta) as fh:
        for linea in fh:
            linea = linea.rstrip()
            if linea.startswith(">"):
                if cab is not None:
                    regs.append((cab, "".join(partes)))
                    if limite and len(regs) >= limite:
                        return regs
                cab, partes = linea[1:].split()[0], []
            else:
                partes.append(linea)
    if cab is not None and not (limite and len(regs) >= limite):
        regs.append((cab, "".join(partes)))
    return regs


def escribir_fasta(regs, ruta):
    with open(ruta, "w") as fo:
        for cab, s in regs:
            fo.write(f">{cab}\n{s}\n")


def dividir_balanceado(regs, k):
    """Asigna cada secuencia a la parte con menos nucleotidos (mayor primero)."""
    k = max(1, min(k, len(regs)))
    partes, carga = [[] for _ in range(k)], [0] * k
    for reg in sorted(regs, key=lambda r: -len(r[1])):
        i = carga.index(min(carga))
        partes[i].append(reg)
        carga[i] += len(reg[1])
    return partes


def ejecutar_paralelo(trabajos, log):
    """trabajos: lista de (comando, cwd, archivo_log). Todos simultaneos."""
    procs = []
    for cmd, cwd, flog in trabajos:
        fh = open(flog, "w")
        procs.append((subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=fh,
                                       stderr=subprocess.STDOUT, env=ENTORNO), fh, cmd))
    codigos = []
    for p, fh, cmd in procs:
        codigos.append(p.wait())
        fh.close()
        if codigos[-1] != 0:
            log.warning(f"  codigo {codigos[-1]}: {cmd}")
    return codigos


def ejecutar_con_limite(trabajos, k, log):
    """Como ejecutar_paralelo, pero con a lo sumo k procesos simultaneos."""
    def uno(t):
        cmd, cwd, flog = t
        with open(flog, "w") as fh:
            return subprocess.run(cmd, shell=True, cwd=cwd, stdout=fh,
                                  stderr=subprocess.STDOUT, env=ENTORNO).returncode
    with ThreadPoolExecutor(max_workers=k) as ex:
        codigos = list(ex.map(uno, trabajos))
    malos = sum(c != 0 for c in codigos)
    if malos:
        log.warning(f"  {malos} procesos terminaron con codigo distinto de 0")
    return codigos


def cargar_json_ccf(ruta):
    """result.json de CCF; si esta mal formado aplica la reparacion de
    repair_strong_json.py (llave faltante tras "Cas":[])."""
    texto = Path(ruta).read_text()
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        lineas, salida, i = texto.splitlines(keepends=True), [], 0
        while i < len(lineas):
            if (i + 2 < len(lineas) and lineas[i].strip() == "," and
                    '"Cas":[],' in lineas[i + 1] and lineas[i + 2].strip() == "{"):
                salida += [lineas[i], lineas[i + 1].rstrip()[:-1] + "}\n", ",\n"]
                i += 2
                continue
            salida.append(lineas[i])
            i += 1
        return json.loads("".join(salida))


# =============================================================================
# Herramientas
# =============================================================================

def correr_ccf(regs, k, trabajo, log):
    ccf_dir = Path(RUTAS["ccf_dir"])
    trabajos, dirs = [], []
    for i, parte in enumerate(dividir_balanceado(regs, k)):
        wd = trabajo / f"ccf_{i:03d}"
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        for item in ccf_dir.iterdir():                  # instalacion via enlaces
            if not item.name.startswith(("results", "Result")) and item.suffix not in (".fasta", ".fa", ".fna"):
                (wd / item.name).symlink_to(item)
        escribir_fasta(parte, wd / "parte.fasta")
        trabajos.append((f"perl CRISPRCasFinder.pl -in parte.fasta -out res {PARAMS['ccf']}",
                         wd, wd / "ccf.log"))
        dirs.append(wd)
    ejecutar_paralelo(trabajos, log)
    drs, arrs = [], []
    for i, wd in enumerate(dirs):
        rj = wd / "res" / "result.json"
        if not rj.exists():
            log.error(f"  sin result.json en {wd}")
            continue
        fijo = wd / "result_ok.json"
        fijo.write_text(json.dumps(cargar_json_ccf(rj)))
        d, a = EX.extraer_ccf(str(fijo), log)
        drs.append(d.assign(parte=i))
        arrs.append(a.assign(parte=i))
    return pd.concat(drs, ignore_index=True), pd.concat(arrs, ignore_index=True)


UN_HILO = {v: "1" for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}
ENTORNO = dict(os.environ, **UN_HILO)

PILERCR_MODO = "secuencia"
CRISPRDETECT_MODO = "secuencia"
CRISPRIDENTIFY_MODO = "secuencia"
PYTHON_CI = "python"


def correr_pilercr(regs, k, trabajo, log):
    if PILERCR_MODO == "archivo":
        grupos = [regs]                              # un solo proceso, archivo completo
    else:
        grupos = [[r] for r in regs]                 # una region por proceso
    trabajos, salidas = [], []
    for i, grupo in enumerate(grupos):
        fa, txt = trabajo / f"pilercr_{i:05d}.fasta", trabajo / f"pilercr_{i:05d}.txt"
        escribir_fasta(grupo, fa)
        trabajos.append((f"pilercr -in {fa} -out {txt} {PARAMS['pilercr']}", trabajo,
                         trabajo / f"pilercr_{i:05d}.log"))
        salidas.append(txt)
    ejecutar_con_limite(trabajos, k, log)
    silencioso = logging.getLogger("silencioso")
    silencioso.setLevel(logging.WARNING)
    drs, arrs = [], []
    for i, txt in enumerate(salidas):
        if txt.exists() and txt.stat().st_size:
            d, a = EX.extraer_pilercr(str(txt), silencioso)
            if len(d):
                d["array_id"] = f"P{i:03d}_" + d["array_id"]
            if len(a):
                a["array_id"] = f"P{i:03d}_" + a["array_id"]
            drs.append(d)
            arrs.append(a)
    return pd.concat(drs, ignore_index=True), pd.concat(arrs, ignore_index=True)


def correr_crisprdetect(regs, k, trabajo, log):
    if CRISPRDETECT_MODO in ("secuencia", "partes"):
        grupos = ([[r] for r in regs] if CRISPRDETECT_MODO == "secuencia"
                  else dividir_balanceado(regs, k))
        trabajos, bases = [], []
        for i, reg in enumerate(grupos):
            fa, base = trabajo / f"cd_{i:05d}.fasta", trabajo / f"cd_{i:05d}"
            escribir_fasta(reg, fa)
            for ext in ["", ".fp", ".gff"]:
                Path(f"{base}{ext}").unlink(missing_ok=True)
            trabajos.append((f"perl {RUTAS['crisprdetect_pl']} -f {fa} -o {base} "
                             f"{PARAMS['crisprdetect']} -T 1", trabajo, trabajo / f"cd_{i:05d}.log"))
            bases.append(base)
        ejecutar_con_limite(trabajos, k, log)
        silencioso = logging.getLogger("silencioso")
        silencioso.setLevel(logging.WARNING)
        drs, arrs = [], []
        for base in bases:
            gff = Path(f"{base}.gff")
            if gff.exists() and gff.stat().st_size:
                d, a = EX.extraer_crisprdetect(str(gff), silencioso)
                drs.append(d)
                arrs.append(a)
        if not drs:
            return pd.DataFrame(columns=["reg_id", "dr_start", "dr_end"]), pd.DataFrame()
        return pd.concat(drs, ignore_index=True), pd.concat(arrs, ignore_index=True)
    fa, base = trabajo / "entrada.fasta", trabajo / "crisprdetect"
    escribir_fasta(regs, fa)
    for ext in ["", ".fp", ".gff"]:
        Path(f"{base}{ext}").unlink(missing_ok=True)
    cmd = (f"perl {RUTAS['crisprdetect_pl']} -f {fa} -o {base} "
           f"{PARAMS['crisprdetect']} -T {k}")
    ejecutar_paralelo([(cmd, trabajo, trabajo / "crisprdetect.log")], log)
    return EX.extraer_crisprdetect(f"{base}.gff", log)


def correr_crispridentify(regs, k, trabajo, log):
    ci = Path(RUTAS["ci_dir"])
    etiqueta = f"bench_{trabajo.parent.name}_{trabajo.name}_{int(time.time())}"
    carpeta = ci / f"{etiqueta}_individual"
    if carpeta.exists():
        shutil.rmtree(carpeta)
    carpeta.mkdir()
    for cab, s in regs:
        (carpeta / f"{cab}.fa").write_text(f">{cab}\n{s}\n")
    destino = trabajo / "resultados"
    if destino.exists():
        shutil.rmtree(destino)

    if CRISPRIDENTIFY_MODO == "nativo":
        rel = f"Results_{etiqueta}"
        cmd = (f"{PYTHON_CI} CRISPRidentify.py --input_folder {carpeta} --result_folder {rel} "
               f"{PARAMS['crispridentify']} --parallel True --cpu {k}")
        flog = trabajo / "crispridentify.log"
        codigo = ejecutar_paralelo([(cmd, ci, flog)], log)[0]
        if codigo != 0 or not (ci / rel).exists():
            cola = "".join(open(flog).readlines()[-25:]) if flog.exists() else "(sin log)"
            raise RuntimeError(f"CRISPRidentify termino con codigo {codigo}. Ultimas lineas de "
                               f"{flog}:\n{cola}")
        shutil.move(str(ci / rel), destino)
    else:
        # k grupos de archivos; cada uno en su directorio de trabajo con enlaces a la instalacion
        archivos = sorted(carpeta.glob("*.fa"), key=lambda f: -f.stat().st_size)
        grupos = [[] for _ in range(min(k, len(archivos)))]
        for i, f in enumerate(archivos):
            grupos[i % len(grupos)].append(f)
        trabajos, dirs = [], []
        for g, lista in enumerate(grupos):
            wd = trabajo / f"ci_{g:03d}"
            if wd.exists():
                shutil.rmtree(wd)
            wd.mkdir(parents=True)
            for item in ci.iterdir():
                if not item.name.startswith(("Results", "Identify_Temp", "bench_")):
                    (wd / item.name).symlink_to(item)
            entrada = wd / "entrada"
            entrada.mkdir()
            for f in lista:
                shutil.move(str(f), entrada / f.name)
            cmd = (f"sleep {g % 10}; {PYTHON_CI} CRISPRidentify.py --input_folder {entrada} "
                   f"--result_folder resultados_grupo {PARAMS['crispridentify']} --cpu 1")
            trabajos.append((cmd, wd, wd / "crispridentify.log"))
            dirs.append(wd)
        codigos = ejecutar_paralelo(trabajos, log)
        destino.mkdir(parents=True)
        for wd, codigo in zip(dirs, codigos):
            res = wd / "resultados_grupo"
            if codigo != 0 or not res.exists():
                flog = wd / "crispridentify.log"
                cola = "".join(open(flog).readlines()[-25:]) if flog.exists() else "(sin log)"
                raise RuntimeError(f"CRISPRidentify fallo en {wd} (codigo {codigo}):\n{cola}")
            for sub in res.iterdir():
                shutil.move(str(sub), destino / sub.name)
    shutil.rmtree(carpeta, ignore_errors=True)
    return EX.extraer_crispridentify(str(destino), log)


CORRER = {"ccf": correr_ccf, "pilercr": correr_pilercr,
          "crisprdetect": correr_crisprdetect, "crispridentify": correr_crispridentify}


def medir(fn, regs, k, trabajo, log):
    trabajo.mkdir(parents=True, exist_ok=True)
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    drs, arrs = fn(regs, k, trabajo, log)
    pared = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
    return drs, arrs, pared, cpu, r1.ru_maxrss / 1024


# =============================================================================
# Principal
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, choices=list(CORRER))
    ap.add_argument("--fasta", required=True, help="FASTA con encabezados limpios (reg_XXXXXX)")
    ap.add_argument("--n_cpu", type=int, default=32)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--verificar", type=int, default=0,
                    help="Solo verificar: compara 1 parte frente a n_cpu partes en N secuencias")
    ap.add_argument("--pilercr_modo", choices=["secuencia", "archivo"], default="secuencia")
    ap.add_argument("--crisprdetect_modo", choices=["secuencia", "partes", "nativo"],
                    default="secuencia")
    ap.add_argument("--crispridentify_modo", choices=["secuencia", "nativo"], default="secuencia")
    ap.add_argument("--primer_nucleo", type=int, default=0,
                    help="Los n_cpu nucleos asignados son primer_nucleo .. primer_nucleo+n_cpu-1")
    ap.add_argument("--python_ci", default="python",
                    help="Interprete de Python del ambiente de CRISPRidentify "
                         "(p. ej. /home/ecruzf/miniconda3/envs/CRISPRidentify/bin/python)")
    a = ap.parse_args()
    global PILERCR_MODO, CRISPRDETECT_MODO, CRISPRIDENTIFY_MODO, PYTHON_CI
    PILERCR_MODO, CRISPRDETECT_MODO, PYTHON_CI = a.pilercr_modo, a.crisprdetect_modo, a.python_ci
    CRISPRIDENTIFY_MODO = a.crispridentify_modo
    if a.tool == "crispridentify":
        ruta_py = shutil.which(os.path.expanduser(PYTHON_CI))
        if ruta_py is None:
            raise SystemExit(f"No se encuentra el interprete de CRISPRidentify: {PYTHON_CI}\n"
                             "Activa su ambiente y usa la salida de `which python` en --python_ci.")
        prueba = subprocess.run(f"{ruta_py} -c 'import sklearn, Bio'", shell=True,
                                capture_output=True, text=True)
        if prueba.returncode != 0:
            raise SystemExit(f"El interprete {ruta_py} no tiene las dependencias de "
                             f"CRISPRidentify:\n{prueba.stderr[-800:]}")
        PYTHON_CI = ruta_py

    nucleos = set(range(a.primer_nucleo, a.primer_nucleo + a.n_cpu))
    os.sched_setaffinity(0, nucleos)                 # limite estricto, heredado por los hijos
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s",
                        handlers=[logging.FileHandler(out / f"{a.tool}.log"),
                                  logging.StreamHandler()])
    log = logging.getLogger(__name__)
    fn = CORRER[a.tool]

    if a.verificar:
        regs = leer_fasta(a.fasta, a.verificar)
        log.info(f"VERIFICACION {a.tool}: {len(regs)} secuencias, 1 parte frente a {a.n_cpu}")
        d1, _, t1, _, _ = medir(fn, regs, 1, out / "verif_1", log)
        dk, _, tk, _, _ = medir(fn, regs, a.n_cpu, out / f"verif_{a.n_cpu}", log)
        clave = lambda d: set(zip(d["reg_id"], d["dr_start"], d["dr_end"])) if len(d) else set()
        s1, sk = clave(d1), clave(dk)
        log.info(f"  DR con 1 parte: {len(s1):,} ({t1:.0f} s) | con {a.n_cpu}: {len(sk):,} ({tk:.0f} s)")
        log.info(f"  Solo en 1 parte: {len(s1 - sk):,} | solo en {a.n_cpu}: {len(sk - s1):,}")
        log.info("  RESULTADO: " + ("IDENTICAS" if s1 == sk else "DIFERENTES - revisar"))
        if a.tool == "pilercr":
            # Para documentar la dependencia del lote: modo archivo frente a modo secuencia
            global_modo = PILERCR_MODO
            PILERCR_MODO = "archivo"
            da, _, ta, _, _ = medir(fn, regs, 1, out / "verif_archivo", log)
            PILERCR_MODO = global_modo
            sa = clave(da)
            log.info(f"  Modo archivo completo: {len(sa):,} DR ({ta:.0f} s) | "
                     f"solo en archivo: {len(sa - s1):,} | solo por secuencia: {len(s1 - sa):,}")
            dif = pd.DataFrame(sorted(sa ^ s1), columns=["reg_id", "dr_start", "dr_end"])
            dif["presente_en"] = ["archivo" if t in sa else "secuencia" for t in
                                  map(tuple, dif[["reg_id", "dr_start", "dr_end"]].values)]
            dif.to_csv(out / "pilercr_diferencias_archivo_vs_secuencia.tsv", sep="\t", index=False)
            log.info(f"  Regiones afectadas: {dif['reg_id'].nunique():,} de {len(regs)}")
        if a.tool == "crisprdetect" and CRISPRDETECT_MODO == "partes":
            CRISPRDETECT_MODO = "secuencia"
            ds, _, ts, _, _ = medir(fn, regs, a.n_cpu, out / "verif_secuencia", log)
            CRISPRDETECT_MODO = "partes"
            ss = clave(ds)
            log.info(f"  Modo por secuencia: {len(ss):,} DR ({ts:.0f} s) | "
                     f"solo por secuencia: {len(ss - s1):,} | solo por partes: {len(s1 - ss):,}")
        if a.tool == "crisprdetect" and CRISPRDETECT_MODO == "secuencia":
            CRISPRDETECT_MODO = "nativo"
            dn, _, tn, _, _ = medir(fn, regs, a.n_cpu, out / "verif_nativo", log)
            CRISPRDETECT_MODO = "secuencia"
            sn = clave(dn)
            log.info(f"  Modo nativo (-T {a.n_cpu}, multifasta): {len(sn):,} DR ({tn:.0f} s) | "
                     f"solo en nativo: {len(sn - s1):,} | solo por secuencia: {len(s1 - sn):,}")
            dif = pd.DataFrame(sorted(sn ^ s1), columns=["reg_id", "dr_start", "dr_end"])
            dif["presente_en"] = ["nativo" if t in sn else "secuencia" for t in
                                  map(tuple, dif[["reg_id", "dr_start", "dr_end"]].values)]
            dif.to_csv(out / "crisprdetect_diferencias_nativo_vs_secuencia.tsv", sep="\t", index=False)
        if a.tool == "crispridentify" and CRISPRIDENTIFY_MODO == "secuencia":
            CRISPRIDENTIFY_MODO = "nativo"
            dn, _, tn, _, _ = medir(fn, regs, a.n_cpu, out / "verif_nativo", log)
            CRISPRIDENTIFY_MODO = "secuencia"
            sn = clave(dn)
            log.info(f"  Modo nativo (--parallel True --cpu {a.n_cpu}): {len(sn):,} DR ({tn:.0f} s) | "
                     f"solo en nativo: {len(sn - s1):,} | solo por grupos: {len(s1 - sn):,}")
            dif = pd.DataFrame(sorted(sn ^ s1), columns=["reg_id", "dr_start", "dr_end"])
            dif["presente_en"] = ["nativo" if t in sn else "grupos" for t in
                                  map(tuple, dif[["reg_id", "dr_start", "dr_end"]].values)]
            dif.to_csv(out / "crispridentify_diferencias_nativo_vs_grupos.tsv", sep="\t", index=False)
        return

    regs = leer_fasta(a.fasta)
    nt = sum(len(s) for _, s in regs)
    log.info(f"{a.tool}: {len(regs):,} secuencias | {nt / 1e6:.1f} Mbp | {a.n_cpu} nucleos "
             f"(afinidad {min(nucleos)}-{max(nucleos)})")
    drs, arrs, pared, cpu, rss = medir(fn, regs, a.n_cpu, out / "trabajo", log)
    nombre = a.tool
    drs.drop(columns=["parte"], errors="ignore").to_csv(out / f"{nombre}_drs.tsv", sep="\t", index=False)
    arrs.drop(columns=["parte"], errors="ignore").to_csv(out / f"{nombre}_arrays.tsv", sep="\t", index=False)
    rec = dict(herramienta=nombre, n_cpu=a.n_cpu, secuencias=len(regs), mbp=nt / 1e6,
               pared_s=round(pared, 1), cpu_s=round(cpu, 1), rss_pico_mb=round(rss),
               mbp_por_h=round(nt / 1e6 / (pared / 3600), 2),
               mbp_por_nucleo_h=round(nt / 1e6 / (pared / 3600) / a.n_cpu, 3),
               utilizacion_cpu=round(cpu / (pared * a.n_cpu), 3),
               nucleos_asignados=f"{min(nucleos)}-{max(nucleos)}",
               parametros=PARAMS[a.tool], fasta=str(Path(a.fasta).resolve()),
               fecha=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / f"recursos_{nombre}.json").write_text(json.dumps(rec, indent=2))
    log.info(f"  DR {len(drs):,} | arreglos {len(arrs):,} | pared {pared / 60:.1f} min | "
             f"CPU {cpu / 3600:.2f} h | utilizacion {rec['utilizacion_cpu']:.2f} | RSS {rss:.0f} MB")


if __name__ == "__main__":
    main()
