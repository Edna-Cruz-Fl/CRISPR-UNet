#!/usr/bin/env python3
"""
descargar_verificar_genomas.py
Seccion 3.7 - Fase 1, paso 1.6: descarga un lote de ensamblajes de
lista_ordenada.tsv (por su orden de muestreo) y verifica su identidad antes
de dejarlos disponibles para el analisis.

Solo usa la biblioteca estandar (corre en el ambiente donde esta 'datasets').

COMPROBACIONES (por ensamblaje; cualquier falla deja el lote sin aceptar)
  A  Accesiones: el paquete contiene exactamente las accesiones solicitadas.
  B  Integridad: cada archivo listado en md5sum.txt del paquete coincide.
  C  Tamano: numero de secuencias y longitud total del FASTA iguales a los
     de lista_ordenada.tsv (metadatos de NCBI del paso 1.2).
  D  Secuencias: los identificadores de los encabezados del FASTA son
     exactamente las accesiones RefSeq del sequence_report.jsonl.
  E  Organismo: cada encabezado del FASTA contiene las dos primeras palabras
     del nombre del organismo de la tabla (genero y especie o 'sp.').
     Si no las contiene (encabezados con el nombre con que se deposito la
     cepa, antes de reclasificarla), E = 'OK_NOMBRE_ANTERIOR' solo cuando
     C, D y F estan OK (las secuencias y el taxid son los del ensamblaje) y
     el genero del encabezado NO esta en la referencia. Si ese genero esta en
     la referencia, E = 'GENERO_ANTERIOR_EN_REFERENCIA': el genoma no es
     independiente del entrenamiento y se excluye (el lote se acepta sin el).
  F  Reporte: accesion, nombre del organismo y taxid del
     assembly_data_report.jsonl iguales a los de la tabla.

NOMBRES: el FASTA verificado se copia como genomas/<accesion>.fna, con la
accesion tomada de la carpeta del paquete (comprobada contra el reporte),
nunca por la posicion en la lista.

SALIDAS (en --out_dir)
  lotes/lote_<desde>_<hasta>/      paquete descargado y descomprimido
  genomas/<accesion>.fna           solo los ensamblajes que pasan A-F
  verificacion_descarga.tsv        una fila por ensamblaje (se agrega por lote)
  descarga_lote_<desde>_<hasta>.log

Uso:
  python descargar_verificar_genomas.py --lista lista_ordenada.tsv \
      --generos_ref generos_referencia.txt --desde 1 --hasta 30 --out_dir .

Autor: Edna Cruz
Fecha: 2026-12-02
"""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

registro = []


def log(t=""):
    print(t, flush=True)
    registro.append(t)


def detener(msj, ruta_log=None):
    log(f"ERROR: {msj}")
    if ruta_log:
        ruta_log.write_text("\n".join(registro) + "\n")
    sys.exit(1)


def obtener(d, *claves):
    """Primer campo existente entre varias grafias (camelCase / snake_case)."""
    for c in claves:
        if c in d:
            return d[c]
    raise KeyError(f"faltan {claves}; claves disponibles: {list(d.keys())}")


def limpiar(t):
    return t.replace("[", "").replace("]", "").replace("'", "").strip()


def norm(g):
    """Igual que en seleccionar_genomas_recientes.py."""
    return g.replace("Candidatus ", "").replace(" (SeqCode)", "").strip()


def genero_encabezado(enc):
    """Genero del organismo en un encabezado '>ID Genero especie ...'."""
    p = limpiar(enc).split()[1:]
    if not p:
        return ""
    if p[0] == "Candidatus" and len(p) > 1:
        return f"Candidatus {p[1]}"
    return p[0]


def leer_fasta(ruta):
    """Devuelve lista de (id, encabezado completo, longitud)."""
    secs, sid, enc, n = [], None, None, 0
    with open(ruta) as fh:
        for linea in fh:
            if linea.startswith(">"):
                if sid is not None:
                    secs.append((sid, enc, n))
                enc = linea[1:].strip()
                sid, n = enc.split()[0], 0
            else:
                n += len(linea.strip())
    if sid is not None:
        secs.append((sid, enc, n))
    return secs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lista", required=True)
    ap.add_argument("--desde", type=int, required=True)
    ap.add_argument("--hasta", type=int, required=True)
    ap.add_argument("--generos_ref", required=True,
                    help="generos_referencia.txt del paso 1.1")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    gen_ref = {norm(g) for g in Path(a.generos_ref).read_text().split("\n") if g.strip()}

    out = Path(a.out_dir)
    nombre = f"lote_{a.desde:03d}_{a.hasta:03d}"
    ruta_log = out / f"descarga_{nombre}.log"
    dir_lote = out / "lotes" / nombre
    dir_gen = out / "genomas"
    dir_gen.mkdir(parents=True, exist_ok=True)
    if dir_lote.exists():
        detener(f"{dir_lote} ya existe; borrarlo antes de repetir el lote")
    dir_lote.mkdir(parents=True)

    # ---------------- Lote solicitado ----------------
    with open(a.lista) as fh:
        filas = list(csv.DictReader(fh, delimiter="\t"))
    lote = [r for r in filas if a.desde <= int(r["orden"]) <= a.hasta]
    if not lote:
        detener("el lote esta vacio", ruta_log)
    tabla = {r["accession"]: r for r in lote}
    log("=" * 70)
    log(f"LOTE {nombre}: {len(lote)} ensamblajes (orden {a.desde}-{a.hasta})")
    (dir_lote / "accesiones.txt").write_text("\n".join(tabla) + "\n")

    # ---------------- Descarga ----------------
    zip_path = dir_lote / f"{nombre}.zip"
    cmd = ["datasets", "download", "genome", "accession",
           "--inputfile", str(dir_lote / "accesiones.txt"),
           "--include", "genome,seq-report", "--filename", str(zip_path)]
    log("Comando: " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        detener(f"datasets fallo:\n{res.stderr}", ruta_log)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dir_lote)
    raiz = dir_lote / "ncbi_dataset"
    datos = raiz / "data"

    # ---------------- B. Integridad (md5) ----------------
    md5_txt = next(dir_lote.rglob("md5sum.txt"), None)
    if md5_txt is None:
        detener("el paquete no trae md5sum.txt", ruta_log)
    fallas_md5 = []
    n_md5 = 0
    for linea in md5_txt.read_text().splitlines():
        if not linea.strip():
            continue
        esperado, archivo = linea.split(maxsplit=1)
        ruta = md5_txt.parent / archivo.strip()
        n_md5 += 1
        if not ruta.exists() or hashlib.md5(ruta.read_bytes()).hexdigest() != esperado:
            fallas_md5.append(archivo.strip())
    log(f"B  md5: {n_md5} archivos revisados, {len(fallas_md5)} con error {fallas_md5[:5]}")

    # ---------------- Reporte de ensamblajes ----------------
    reporte = {}
    with open(datos / "assembly_data_report.jsonl") as fh:
        for linea in fh:
            d = json.loads(linea)
            org = obtener(d, "organism")
            reporte[obtener(d, "accession")] = {
                "organismo": obtener(org, "organismName", "organism_name"),
                "taxid": int(obtener(org, "taxId", "tax_id")),
            }

    # ---------------- A. Accesiones ----------------
    carpetas = {p.name for p in datos.iterdir() if p.is_dir()}
    faltan = sorted(set(tabla) - carpetas)
    sobran = sorted(carpetas - set(tabla))
    log(f"A  accesiones: solicitadas {len(tabla)}, carpetas {len(carpetas)}, "
        f"faltan {faltan}, sobran {sobran}")

    # ---------------- Por ensamblaje: C, D, E, F ----------------
    resultados = []
    for acc, r in tabla.items():
        fila = {"orden": r["orden"], "accession": acc, "organismo": r["organismo"],
                "filo": r["filo"], "codigo_genetico": r["codigo_genetico"]}
        carpeta = datos / acc
        fna = sorted(carpeta.glob("*_genomic.fna")) if carpeta.exists() else []
        sr = carpeta / "sequence_report.jsonl"
        fila["A_accesion"] = "OK" if carpeta.exists() and acc not in sobran else "FALLA"
        fila["B_md5"] = "OK" if not any(acc in f for f in fallas_md5) and not (
            fallas_md5 and not carpeta.exists()) else "FALLA"
        if len(fna) != 1 or not sr.exists():
            fila.update({"C_tamano": "FALLA", "D_secuencias": "FALLA",
                         "E_organismo": "FALLA", "F_reporte": "FALLA",
                         "detalle": f"FASTA encontrados: {len(fna)}; sequence_report: {sr.exists()}"})
            resultados.append(fila)
            continue
        secs = leer_fasta(fna[0])
        detalle = []

        # C
        n_sec, largo = len(secs), sum(s[2] for s in secs)
        ok_c = n_sec == int(r["n_secuencias"]) and largo == int(r["longitud_bp"])
        fila["C_tamano"] = "OK" if ok_c else "FALLA"
        fila["n_secuencias"], fila["longitud_bp"] = n_sec, largo
        if not ok_c:
            detalle.append(f"C: {n_sec} sec/{largo} bp vs tabla {r['n_secuencias']}/{r['longitud_bp']}")

        # D
        ids_rep = set()
        with open(sr) as fh:
            for linea in fh:
                ids_rep.add(obtener(json.loads(linea), "refseqAccession", "refseq_accession"))
        ids_fa = {s[0] for s in secs}
        ok_d = ids_fa == ids_rep
        fila["D_secuencias"] = "OK" if ok_d else "FALLA"
        if not ok_d:
            detalle.append(f"D: solo FASTA {sorted(ids_fa - ids_rep)[:3]}, "
                           f"solo reporte {sorted(ids_rep - ids_fa)[:3]}")

        # F
        rep = reporte.get(acc)
        ok_f = (rep is not None and rep["organismo"] == r["organismo"]
                and rep["taxid"] == int(r["taxid"]))
        fila["F_reporte"] = "OK" if ok_f else "FALLA"
        if not ok_f:
            detalle.append(f"F: reporte {rep} vs tabla '{r['organismo']}'/{r['taxid']}")

        # E
        palabras = " ".join(limpiar(r["organismo"]).split()[:2])
        malos = [s for s in secs if palabras not in limpiar(s[1])]
        fila["genero_encabezado"] = ""
        if not malos:
            fila["E_organismo"] = "OK"
        else:
            gens = sorted({genero_encabezado(s[1]) for s in malos})
            fila["genero_encabezado"] = ",".join(gens)
            detalle.append(f"E: '{palabras}' ausente en {len(malos)} encabezados, "
                           f"p. ej. '{malos[0][1]}'")
            if not (ok_c and ok_d and ok_f):
                fila["E_organismo"] = "FALLA"
            elif any(norm(g) in gen_ref for g in gens):
                fila["E_organismo"] = "GENERO_ANTERIOR_EN_REFERENCIA"
            else:
                fila["E_organismo"] = "OK_NOMBRE_ANTERIOR"

        fila["detalle"] = "; ".join(detalle)
        resultados.append(fila)

    # ---------------- Resultado ----------------
    checks = ["A_accesion", "B_md5", "C_tamano", "D_secuencias", "E_organismo", "F_reporte"]
    for f in resultados:
        otros_ok = all(f[c] == "OK" for c in checks if c != "E_organismo")
        if otros_ok and f["E_organismo"] in ("OK", "OK_NOMBRE_ANTERIOR"):
            f["estado"] = "OK"
        elif otros_ok and f["E_organismo"] == "GENERO_ANTERIOR_EN_REFERENCIA":
            f["estado"] = "EXCLUIDO"
        else:
            f["estado"] = "FALLA"
    n_ok = sum(f["estado"] == "OK" for f in resultados)
    n_exc = sum(f["estado"] == "EXCLUIDO" for f in resultados)
    n_falla = sum(f["estado"] == "FALLA" for f in resultados)
    log("=" * 70)
    for c in checks:
        log(f"  {c:<14} OK {sum(f[c] == 'OK' for f in resultados):>3} / {len(resultados)}")
    log(f"  E con nombre anterior en el encabezado: "
        f"{sum(f['E_organismo'] == 'OK_NOMBRE_ANTERIOR' for f in resultados)}")
    for f in resultados:
        if f["E_organismo"] != "OK" or f["estado"] != "OK":
            log(f"  {f['estado']:<8} {f['orden']:>4} {f['accession']} {f['organismo']} "
                f"[E={f['E_organismo']}; genero encabezado: {f['genero_encabezado']}]: {f['detalle']}")

    columnas = ["orden", "accession", "organismo", "filo", "codigo_genetico",
                "n_secuencias", "longitud_bp"] + checks + ["genero_encabezado", "estado", "detalle"]
    tsv = out / "verificacion_descarga.tsv"
    nuevo = not tsv.exists()
    with open(tsv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas, delimiter="\t", extrasaction="ignore")
        if nuevo:
            w.writeheader()
        for f in resultados:
            w.writerow(f)

    if n_falla:
        detener(f"{n_falla} ensamblajes con fallas; el lote NO se acepta "
                f"y no se copia ningun FASTA. Revisar {tsv}", ruta_log)

    for f in resultados:
        if f["estado"] != "OK":
            continue
        fna = sorted((datos / f["accession"]).glob("*_genomic.fna"))[0]
        shutil.copy2(fna, dir_gen / f"{f['accession']}.fna")
    log(f"Lote aceptado: {n_ok} FASTA copiados a {dir_gen}/<accesion>.fna; "
        f"{n_exc} excluidos por genero anterior en la referencia")
    ruta_log.write_text("\n".join(registro) + "\n")


if __name__ == "__main__":
    main()
