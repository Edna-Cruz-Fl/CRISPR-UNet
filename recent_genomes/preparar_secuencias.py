#!/usr/bin/env python3
"""
preparar_secuencias.py
Copia de preparar_negcontrol.py con nombres neutros, para analizar con las
herramientas cualquier conjunto de genomas (p. ej. genomas bacterianos
recientes, seccion 2.6). La logica (verificacion, fragmentacion e
identificadores) es la misma; solo cambian:
  - el FASTA de salida: <etiqueta>.fasta (antes negcontrol_<etiqueta>.fasta)
  - el prefijo de los identificadores: --prefijo_id (por defecto sq_XXXXXX;
    antes nc_XXXXXX fijo)
  - columna opcional 'nombre_alterno' en el panel: sus palabras tambien se
    aceptan en la verificacion de nombre (encabezados que conservan el nombre
    con que se deposito la cepa, ya verificados en descargar_verificar_genomas.py)
  - en el panel basta tamano_aprox_mbp, grupo, grupo_nombre, assembly_id,
    organismo y dominio
Cada FASTA debe llamarse G<numero>_<ensamblaje>_genomic.f* (grupo del panel).

IDENTIFICADORES
  Cada secuencia recibe un identificador corto sq_000001, sq_000002, ...
  (letras, digitos y guion bajo; sin puntos), con la misma convencion que los
  encabezados reg_XXXXXX del benchmark. CCF y CRISPRidentify cortan el
  identificador en el primer punto y PILER-CR lo recorta en sus tablas de
  resumen; con identificadores como G1_GCF_000223395.1__NC_015931.1 varias
  secuencias quedaban con el mismo nombre (G1_GCF_000223395) y las
  predicciones no podian asignarse a su genoma.

Seleccion: --max_mbp y --min_mbp filtran los genomas por tamano (0 = sin
limite). Por defecto (--max_mbp 200) quedan los 36 genomas; con
--max_mbp 0 --min_mbp 200 quedan solo los cuatro genomas vegetales grandes.

FRAGMENTACION (--fragmentar_mb)
  Las secuencias mas largas que el fragmento se dividen en fragmentos de
  --fragmentar_mb Mb con --solape_kb kb de solape; cada fragmento recibe su
  propio identificador y la tabla de secuencias guarda su inicio en la secuencia
  original (inicio0, base 0). Sin dividirlos, una herramienta de un solo hilo
  procesa cada cromosoma vegetal de cientos de Mb en un solo nucleo. El solape
  es mayor que cualquier arreglo CRISPR, asi que todo arreglo queda completo en
  algun fragmento; resumir_arreglos.py pasa las coordenadas a la secuencia
  original y elimina los arreglos repetidos en los solapes.

VERIFICACION DE IDENTIDAD (siempre activa)
  Antes de escribir nada, compara cada archivo con su fila del panel:
  - nombre: alguna palabra informativa del organismo del panel (genero, epiteto,
    cepa; se ignoran Candidatus, bacterium, str., subsp., etc.) debe aparecer en el
    primer encabezado del archivo. Usa el epiteto ademas del genero porque NCBI
    renombra generos (Mycoplasma genitalium -> Mycoplasmoides genitalium).
  - tamano: la longitud real no debe diferir mas de --tol_tamano veces de
    tamano_aprox_mbp (aviso, no error: los tamanos del panel son aproximados).
  Si algun nombre no coincide, el script se detiene y lista los casos; --forzar
  continua a pesar de ello. --solo_verificar hace solo esta revision.
  Todos los casos se escriben en verificacion_<etiqueta>.tsv.

Salidas (--out_dir):
  <etiqueta>.fasta
  secuencias_<etiqueta>.tsv  reg_id, prefijo, secuencia_original, inicio0, longitud_bp
  genomas_<etiqueta>.tsv     prefijo, grupo, ensamblaje, organismo, secuencias, longitud

Autora: Edna Cruz
Fecha: 2026-10-26 (fragmentacion restituida)
       2026-10-29 verificacion de identidad y tamano antes de preparar el panel
       2026-10-29 --id_inicio: numeracion inicial de los identificadores, para
                  analizar un subconjunto de genomas (parche) y combinarlo con
                  una corrida previa (combinar_panel_negcontrol.py)
"""

import argparse
import gzip
import re
from pathlib import Path

import pandas as pd


def leer_fasta(ruta):
    abrir = gzip.open if str(ruta).endswith(".gz") else open
    cab, partes = None, []
    with abrir(ruta, "rt") as fh:
        for linea in fh:
            linea = linea.rstrip()
            if linea.startswith(">"):
                if cab is not None:
                    yield cab, "".join(partes)
                cab, partes = linea[1:].split()[0], []
            elif linea:
                partes.append(linea)
    if cab is not None:
        yield cab, "".join(partes)


IGNORAR = {"candidatus", "bacterium", "str.", "strain", "subsp.", "var.", "serovar",
           "mitocondria", "cloroplasto", "mitochondrion", "chloroplast", "sp.", "cf."}


def primer_encabezado(ruta):
    abrir = gzip.open if str(ruta).endswith(".gz") else open
    with abrir(ruta, "rt") as fh:
        for linea in fh:
            if linea.startswith(">"):
                return linea[1:].strip()
    return ""


def palabras_clave(organismo):
    """Genero, epiteto y cepa del panel (sin palabras genericas)."""
    return [p for p in re.split(r"\s+", str(organismo).strip())
            if p and p.lower() not in IGNORAR and len(p) > 2][:3]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genomas_dir", required=True)
    ap.add_argument("--lista", required=True, help="lista de archivos G<n>_<ensamblaje>_genomic.f*")
    ap.add_argument("--panel", required=True, help="tabla del panel (grupo, grupo_nombre, assembly_id, organismo, dominio, tamano_aprox_mbp)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_mbp", type=float, default=200.0)
    ap.add_argument("--min_mbp", type=float, default=0.0)
    ap.add_argument("--fragmentar_mb", type=float, default=0.0)
    ap.add_argument("--solape_kb", type=float, default=20.0)
    ap.add_argument("--etiqueta", default="benchmark")
    ap.add_argument("--tol_tamano", type=float, default=2.0,
                    help="aviso si la longitud real difiere mas de este factor del panel")
    ap.add_argument("--forzar", action="store_true",
                    help="continuar aunque algun nombre no coincida con el encabezado")
    ap.add_argument("--solo_verificar", action="store_true",
                    help="solo verificar identidad y tamano; no escribe el FASTA")
    ap.add_argument("--prefijo_id", default="sq",
                    help="prefijo de los identificadores (letras; sin puntos ni guion bajo)")
    ap.add_argument("--id_inicio", type=int, default=1,
                    help="primer numero del identificador (p. ej. 100001 para un parche que se "
                         "combinara con otra corrida sin repetir identificadores)")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(a.panel, sep="\t")
    info = {r.assembly_id: r for r in panel.itertuples(index=False)}
    archivos = [l.strip() for l in open(a.lista) if l.strip()]

    # --- Verificacion de identidad y tamano ---
    filas, malos = [], 0
    for f in archivos:
        m = re.match(r"(G\d+)_(.+?)_genomic\.f", Path(f).name)
        asm = m.group(2) if m else Path(f).stem
        ruta = Path(a.genomas_dir) / f
        r = info.get(asm)
        cab = primer_encabezado(ruta)
        if r is None:
            filas.append(dict(archivo=f, assembly_id=asm, organismo_panel="NO ESTA EN EL PANEL",
                              encabezado=cab, nombre_ok=False, mbp_real=None, mbp_panel=None,
                              tamano_ok=None))
            malos += 1
            continue
        claves = palabras_clave(r.organismo)
        alterno = getattr(r, "nombre_alterno", "")
        if isinstance(alterno, str) and alterno.strip():
            claves += palabras_clave(alterno)
        nombre_ok = any(c.lower() in cab.lower() for c in claves)
        largo = sum(len(sq) for _, sq in leer_fasta(ruta)) / 1e6
        esperado = float(r.tamano_aprox_mbp)
        cociente = max(largo, esperado) / max(min(largo, esperado), 1e-9)
        tamano_ok = cociente <= a.tol_tamano
        malos += not nombre_ok
        filas.append(dict(archivo=f, assembly_id=asm, organismo_panel=r.organismo, encabezado=cab[:120],
                          nombre_ok=nombre_ok, mbp_real=round(largo, 3), mbp_panel=esperado,
                          tamano_ok=tamano_ok))
    ver = pd.DataFrame(filas)
    ver.to_csv(out / f"verificacion_{a.etiqueta}.tsv", sep="\t", index=False)
    for _, v in ver.iterrows():
        marca = "OK " if v.nombre_ok else "NO "
        aviso = "" if v.tamano_ok in (True, None) else f"  [AVISO tamano: {v.mbp_real} Mbp real vs {v.mbp_panel} panel]"
        print(f"  {marca} {v.assembly_id:<18} panel: {str(v.organismo_panel)[:45]:<45} | archivo: {str(v.encabezado)[:60]}{aviso}")
    print(f"Verificacion: {len(ver)} archivos | nombre no coincide: {malos} | "
          f"avisos de tamano: {int((ver['tamano_ok'] == False).sum())}")
    if a.solo_verificar:
        return
    if malos and not a.forzar:
        raise SystemExit(f"ERROR: {malos} archivos no corresponden al organismo del panel "
                         f"(ver verificacion_{a.etiqueta}.tsv); corregir o usar --forzar")

    frag = int(a.fragmentar_mb * 1e6)
    paso = frag - int(a.solape_kb * 1e3)
    if frag and paso <= 0:
        raise SystemExit("--solape_kb debe ser menor que --fragmentar_mb")
    genomas, secuencias, n, total = [], [], a.id_inicio - 1, 0
    with open(out / f"{a.etiqueta}.fasta", "w") as fo:
        for f in archivos:
            m = re.match(r"(G\d+)_(.+?)_genomic\.f", Path(f).name)
            grupo, asm = (m.group(1), m.group(2)) if m else ("NA", Path(f).stem)
            seqs = list(leer_fasta(Path(a.genomas_dir) / f))
            largo = sum(len(s) for _, s in seqs)
            if (a.max_mbp and largo / 1e6 > a.max_mbp) or largo / 1e6 < a.min_mbp:
                print(f"  excluido por tamano ({largo / 1e6:,.1f} Mbp): {f}")
                continue
            prefijo = f"{grupo}_{asm}"
            for cab, s in seqs:
                s = s.upper()
                inicios = [0]
                if frag and len(s) > frag:
                    inicios = list(range(0, len(s) - frag + paso, paso))
                    inicios = [i for i in inicios if i < len(s)]
                for ini in inicios:
                    pieza = s[ini:ini + frag] if len(inicios) > 1 else s
                    n += 1
                    reg_id = f"{a.prefijo_id}_{n:06d}"
                    fo.write(f">{reg_id}\n{pieza}\n")
                    secuencias.append(dict(reg_id=reg_id, prefijo=prefijo, secuencia_original=cab,
                                           inicio0=ini, longitud_bp=len(pieza)))
            r = info.get(asm)
            genomas.append(dict(prefijo=prefijo, grupo=grupo, assembly_id=asm,
                                grupo_nombre=getattr(r, "grupo_nombre", ""),
                                organismo=getattr(r, "organismo", ""),
                                dominio=getattr(r, "dominio", ""),
                                secuencias=len(seqs), longitud_bp=largo))
            total += largo
    pd.DataFrame(secuencias).to_csv(out / f"secuencias_{a.etiqueta}.tsv", sep="\t", index=False)
    df = pd.DataFrame(genomas)
    df.to_csv(out / f"genomas_{a.etiqueta}.tsv", sep="\t", index=False)
    print(f"{len(df)} genomas | {len(secuencias):,} secuencias o fragmentos | {total / 1e6:,.1f} Mbp")
    print(df.groupby("grupo")["longitud_bp"].agg(["count", "sum"]).assign(
        Mbp=lambda x: (x["sum"] / 1e6).round(1)).drop(columns="sum").to_string())


if __name__ == "__main__":
    main()
