#!/usr/bin/env python3
"""
anotar_cas_genomas.py
Seccion 2.6 / 3.7 - Fase 2, pasos 2.1 a 2.5: anotacion de loci cas en los
genomas descargados y seleccion final (15 cas+, 5 cas-, maximo 4 por filo).

PASOS
  2.1  tabla_perfiles.tsv: perfil -> familia -> nucleo/ancla, a partir de
       Data File 5 (hoja 'profile list'). Se usan los 1,267 alineamientos de
       Data File 6. Cada alineamiento se prepara para PSI-BLAST con la
       secuencia consenso como maestra: la del archivo cuando existe (encabezado
       'consensus*' o 'cons_*' en la primera posicion) o, si no, una consenso
       calculada (residuo mas frecuente por columna; hueco si >50 % de huecos).
  2.2  Prodigal (modo genoma unico, -g 11 o -g 4 segun NCBI Taxonomy).
  2.3  PSI-BLAST: cada alineamiento contra el proteoma de cada genoma
       (-in_msa, 1 iteracion, e-value <= 1e-4). Base de datos por genoma, de
       modo que el resultado de un genoma no depende de los demas del lote.
  2.4  Por proteina, mejores hits no superpuestos (traslape < 50 % del hit mas
       corto); un hit cuenta como familia nucleo solo si cubre >= 50 % del
       perfil (correccion tras el lote 31-60: hits parciales de un dominio,
       p. ej. HNH contra Cas9 o helicasas contra Cas3, formaban loci falsos);
       locus cas = >=2 familias ANCLA distintas, en genes distintos, dentro de
       una ventana de 10 genes (correccion tras la corrida con cobertura: un
       par Cas3 + Cas8/Cas10 debil bastaba para clasificar un genoma como cas+);
       Cas3, Cas4, Cas6, Cas11, Cas12 y Cas14 se registran en el locus pero no
       lo definen. Regla anterior (reemplazada): locus cas = >=2 familias nucleo distintas, en
       genes distintos, dentro de una ventana de 10 genes, con al menos una
       ancla (Cas1, Cas2, Cas5, Cas7, Cas8/Cas10, Cas9, Cas13).
  2.5  Seleccion final en el orden de muestreo (con --seleccion).

REGLAS DE FAMILIA (solo perfiles de system CRISPR o candidateCRISPR):
  role acquisition_1 -> Cas1      role acquisition_2 -> Cas2
  role acquisition_4 -> Cas4      role helicase_HD   -> Cas3
  role crRNAmaturation -> Cas6    role CASCADE_G5    -> Cas5
  role CASCADE_G7 -> Cas7         role CASCADE_LS    -> Cas8/Cas10
  role CASCADE_SS -> Cas11        role CASCADE_Cas14 -> Cas14
  role multifunctional: familia (ultimo elemento de 'subfamily,family')
       cas9 -> Cas9, cas12 -> Cas12, cas13 -> Cas13
  Todo lo demas (CASCADE_ADD, associated, helper, CBASS, paraCRISPR, HRAMP)
  se registra pero no es nucleo.

ENTRADAS
  --df5        Data_File_5.xlsx
  --df6        carpeta con Data_File_6.tgz extraido (raiz y legacy/)
  --tabla      verificacion_descarga.tsv (se usan las filas con estado OK) o
               una tabla con columnas accession y codigo_genetico (control)
  --genomas    carpeta con <accesion>.fna
  --prodigal   ejecutable de Prodigal (ambiente conda 'prodigal')
  --cpus       procesos de PSI-BLAST en paralelo
  --seleccion  ejecuta el paso 2.5 (requiere columnas orden y filo)

SALIDAS (en --out_dir)
  perfiles/tabla_perfiles.tsv, perfiles/msa/<perfil>.fa
  proteinas/<acc>.faa, .gff, genes_<acc>.tsv, blastdb/<acc>.*
  hits/<acc>.tsv          todos los hits de PSI-BLAST (e <= 1e-4)
  asignacion/<acc>.tsv    mejores hits no superpuestos por proteina
  loci_cas.tsv            un renglon por locus cas
  hits_nucleo.tsv         hits a perfiles nucleo de todos los genomas, con
                          cobertura del perfil y si cuentan (>= 50 %)
  clase_genomas.tsv       clase cas+/cas- por genoma
  seleccion_final.tsv, genomas_examinados.tsv   (con --seleccion)
  anotacion_cas.log
"""
import argparse
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HOJA, FILA_ENCABEZADO = "profile list", 3
COLUMNAS = ["profile", "system", "role", "subfamily,family", "class", "comment", "source"]
SISTEMAS_CAS = {"CRISPR", "candidateCRISPR"}
ROL_FAMILIA = {
    "acquisition_1": "Cas1", "acquisition_2": "Cas2", "acquisition_4": "Cas4",
    "helicase_HD": "Cas3", "crRNAmaturation": "Cas6", "CASCADE_G5": "Cas5",
    "CASCADE_G7": "Cas7", "CASCADE_LS": "Cas8/Cas10", "CASCADE_SS": "Cas11",
    "CASCADE_Cas14": "Cas14",
}
MULTI_FAMILIA = {"cas9": "Cas9", "cas12": "Cas12", "cas13": "Cas13"}
ANCLAS = {"Cas1", "Cas2", "Cas5", "Cas7", "Cas8/Cas10", "Cas9", "Cas13"}
EVALUE = 1e-4
VENTANA = 10            # genes
TRASLAPE_MAX = 0.5      # fraccion del hit mas corto
COBERTURA_MIN = 0.5     # fraccion del perfil (maestra sin huecos) cubierta por un hit nucleo
CUPO = {"cas+": 15, "cas-": 5}
MAX_FILO = 4

registro = []


def log(msg=""):
    print(msg, flush=True)
    registro.append(msg)


def detener(msg, out):
    log(f"ERROR: {msg}")
    (out / "anotacion_cas.log").write_text("\n".join(registro) + "\n")
    sys.exit(1)


# ---------------------------------------------------------------- 2.1
def leer_fasta(ruta):
    nombres, seqs, s = [], [], []
    for linea in open(ruta):
        linea = linea.rstrip("\n")
        if linea.startswith(">"):
            if nombres:
                seqs.append("".join(s))
            nombres.append(linea[1:].strip())
            s = []
        elif linea.strip():
            s.append(linea.strip())
    if nombres:
        seqs.append("".join(s))
    return nombres, seqs


def consenso(seqs):
    out = []
    for col in zip(*seqs):
        res = [c for c in col if c != "-"]
        if len(res) * 2 < len(col) or not res:
            out.append("-")
        else:
            out.append(Counter(res).most_common(1)[0][0])
    return "".join(out)


def preparar_perfiles(a, out):
    log("=" * 70)
    log("PASO 2.1  Tabla de perfiles y alineamientos para PSI-BLAST")
    df = pd.read_excel(a.df5, sheet_name=HOJA, header=FILA_ENCABEZADO)
    if [str(c).strip() for c in df.columns] != COLUMNAS:
        detener(f"columnas inesperadas en Data File 5: {list(df.columns)}", out)
    df.columns = COLUMNAS
    df = df.dropna(how="all").copy()
    df["profile"] = df["profile"].astype(str).str.strip()
    df["fam_col"] = df["subfamily,family"].fillna("").astype(str).str.split(",").str[-1].str.strip()

    def familia(r):
        if r.system in SISTEMAS_CAS:
            if r.role in ROL_FAMILIA:
                return ROL_FAMILIA[r.role], True
            if r.role == "multifunctional" and r.fam_col in MULTI_FAMILIA:
                return MULTI_FAMILIA[r.fam_col], True
        return r.fam_col or "NA", False

    df[["familia", "nucleo"]] = df.apply(lambda r: pd.Series(familia(r)), axis=1)
    df["ancla"] = df["nucleo"] & df["familia"].isin(ANCLAS)

    archivos = {p.stem: p for p in Path(a.df6).rglob("*.FASTA")}
    df["en_df6"] = df["profile"].isin(archivos)
    if set(archivos) - set(df["profile"]):
        detener(f"alineamientos sin fila en Data File 5: {sorted(set(archivos) - set(df['profile']))[:10]}", out)
    log(f"  Data File 5: {len(df):,} perfiles; con alineamiento en Data File 6: {df['en_df6'].sum():,}")
    log("  Perfiles sin alineamiento (no se usan), por system: "
        + str(df.loc[~df["en_df6"], "system"].value_counts().to_dict()))

    d = df[df["en_df6"]].copy()
    sin = d[(d["system"].isin(SISTEMAS_CAS)) & (~d["nucleo"])]
    log(f"  Perfiles CRISPR/candidateCRISPR no nucleo: {len(sin):,}; por role: "
        + str(sin["role"].value_counts().to_dict()))
    multi = sin[sin["role"] == "multifunctional"]
    if len(multi):
        log("  ATENCION multifunctional sin familia nucleo: "
            + ", ".join(f"{p}({f})" for p, f in zip(multi["profile"], multi["fam_col"])))
    log("  Perfiles nucleo por familia (ancla = *):")
    for f_, k in d[d["nucleo"]]["familia"].value_counts().items():
        log(f"    {k:5d}  {f_}{' *' if f_ in ANCLAS else ''}")

    dir_msa = out / "perfiles" / "msa"
    dir_msa.mkdir(parents=True, exist_ok=True)
    tipos, n_cols = [], []
    for p in d["profile"]:
        nombres, seqs = leer_fasta(archivos[p])
        seqs = [s.upper().replace(".", "-").replace("*", "X") for s in seqs]
        if len({len(s) for s in seqs}) != 1:
            detener(f"{p}: secuencias de distinta longitud", out)
        n0 = nombres[0].lower()
        if n0.startswith("consensus") or n0.startswith("cons_"):
            tipo, maestra, resto = "consenso_archivo", seqs[0], seqs[1:]
        else:
            tipo, maestra, resto = "consenso_calculada", consenso(seqs), seqs
        if not maestra.replace("-", ""):
            detener(f"{p}: consenso vacia", out)
        with open(dir_msa / f"{p}.fa", "w") as fh:
            fh.write(f">master_{p}\n{maestra}\n")
            for i, s in enumerate(resto, 1):
                fh.write(f">s{i}\n{s}\n")
        tipos.append(tipo)
        n_cols.append(len(maestra.replace("-", "")))
    d["maestra"], d["largo_maestra"] = tipos, n_cols
    log(f"  Maestra: {pd.Series(tipos).value_counts().to_dict()}")
    cols = ["profile", "system", "role", "subfamily,family", "class", "source",
            "familia", "nucleo", "ancla", "maestra", "largo_maestra"]
    d[cols].to_csv(out / "perfiles" / "tabla_perfiles.tsv", sep="\t", index=False)
    log(f"  Salida: perfiles/tabla_perfiles.tsv ({len(d):,} perfiles)")
    return d.set_index("profile")


# ---------------------------------------------------------------- 2.2
def predecir_genes(acc, codigo, a, out):
    dp = out / "proteinas"
    dp.mkdir(exist_ok=True)
    faa, gff, tsv = dp / f"{acc}.faa", dp / f"{acc}.gff", dp / f"genes_{acc}.tsv"
    if not tsv.exists():
        subprocess.run([a.prodigal, "-i", str(Path(a.genomas) / f"{acc}.fna"), "-p", "single",
                        "-g", str(codigo), "-a", str(faa) + ".tmp", "-f", "gff",
                        "-o", str(gff), "-q"], check=True)
        filas, nombres, seqs = [], *leer_fasta(str(faa) + ".tmp")
        with open(faa, "w") as fh:
            for i, (n, s) in enumerate(zip(nombres, seqs), 1):
                campos = [c.strip() for c in n.split("#")]
                gen, ini, fin, hebra = campos[0], int(campos[1]), int(campos[2]), int(campos[3])
                contig, idx = gen.rsplit("_", 1)
                pid = f"p{i:06d}"
                fh.write(f">{pid}\n{s.rstrip('*')}\n")
                filas.append((pid, contig, int(idx), ini, fin, hebra, len(s.rstrip("*"))))
        os.remove(str(faa) + ".tmp")
        pd.DataFrame(filas, columns=["proteina", "contig", "idx", "inicio", "fin", "hebra", "largo_aa"]
                     ).to_csv(tsv, sep="\t", index=False)
        db = out / "blastdb"
        db.mkdir(exist_ok=True)
        subprocess.run([a.makeblastdb, "-in", str(faa), "-dbtype", "prot", "-parse_seqids",
                        "-out", str(db / acc)], check=True, stdout=subprocess.DEVNULL)
    return pd.read_csv(tsv, sep="\t")


# ---------------------------------------------------------------- 2.3
def psiblast(perfil, acc, a, out):
    cmd = [a.psiblast, "-in_msa", str(out / "perfiles" / "msa" / f"{perfil}.fa"),
           "-db", str(out / "blastdb" / acc), "-num_iterations", "1",
           "-evalue", str(EVALUE), "-max_target_seqs", "10000",
           "-outfmt", "6 sseqid qstart qend sstart send evalue bitscore qlen slen"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return perfil, None, r.stderr.strip()[:300]
    filas = []
    for linea in r.stdout.splitlines():
        if not linea or linea.startswith("Search has CONVERGED"):
            continue
        c = linea.split("\t")
        if len(c) != 9:
            continue
        filas.append([perfil, c[0].replace("lcl|", "")] + c[1:])
    return perfil, filas, ""


def buscar(acc, perfiles, a, out):
    ruta = out / "hits" / f"{acc}.tsv"
    if ruta.exists():
        return pd.read_csv(ruta, sep="\t")
    ruta.parent.mkdir(exist_ok=True)
    filas, errores = [], []
    with ThreadPoolExecutor(max_workers=a.cpus) as ex:
        futs = [ex.submit(psiblast, p, acc, a, out) for p in perfiles]
        for f in as_completed(futs):
            p, h, err = f.result()
            if h is None:
                errores.append(f"{p}: {err}")
            else:
                filas.extend(h)
    if errores:
        detener(f"{acc}: PSI-BLAST fallo en {len(errores)} perfiles; ej. {errores[:3]}", out)
    cols = ["perfil", "proteina", "qstart", "qend", "sstart", "send", "evalue", "bitscore", "qlen", "slen"]
    h = pd.DataFrame(filas, columns=cols)
    for c in cols[2:]:
        h[c] = pd.to_numeric(h[c])
    h.to_csv(str(ruta) + ".tmp", sep="\t", index=False)
    os.replace(str(ruta) + ".tmp", ruta)   # el archivo solo existe si el genoma termino completo
    return h


# ---------------------------------------------------------------- 2.4
def asignar(h, tab):
    """Mejores hits no superpuestos por proteina."""
    sel = []
    for prot, g in h.sort_values("bitscore", ascending=False).groupby("proteina", sort=False):
        acept = []
        for r in g.itertuples():
            ok = True
            for b in acept:
                tras = min(r.send, b.send) - max(r.sstart, b.sstart) + 1
                corto = min(r.send - r.sstart + 1, b.send - b.sstart + 1)
                if tras > TRASLAPE_MAX * corto:
                    ok = False
                    break
            if ok:
                acept.append(r)
        sel.extend(acept)
    s = pd.DataFrame(sel).drop(columns="Index", errors="ignore")
    if len(s):
        s["familia"] = s["perfil"].map(tab["familia"])
        s["cobertura_perfil"] = ((s["qend"] - s["qstart"] + 1) / s["qlen"]).round(3)
        s["perfil_nucleo"] = s["perfil"].map(tab["nucleo"]).astype(bool)
        s["nucleo"] = s["perfil_nucleo"] & (s["cobertura_perfil"] >= COBERTURA_MIN)
        s["class"] = s["perfil"].map(tab["class"])
    return s


def tipo_de(clases):
    tipos = set()
    for c in clases:
        if isinstance(c, str) and c.startswith("CAS-"):
            t = {x.strip().split("-")[1] for x in c.split(",") if x.strip().startswith("CAS-")}
            if len(t) == 1:     # perfiles asociados a un solo tipo (p. ej. CAS-II-A,CAS-II-C)
                tipos |= t
    return ",".join(sorted(tipos))


def loci_cas(acc, genes, s):
    if not len(s):
        return [], 0
    nuc = s[s["nucleo"]]
    fam_gen = nuc.groupby("proteina")["familia"].apply(set).to_dict()
    clase_gen = nuc.groupby("proteina")["class"].apply(list).to_dict()
    g = genes.set_index("proteina")
    loci = []
    for contig, gg in genes[genes["proteina"].isin(fam_gen)].groupby("contig"):
        gg = gg.sort_values("idx")
        prot, idx = list(gg["proteina"]), list(gg["idx"])
        califica = set()
        for i in range(len(prot)):
            vent = [j for j in range(i, len(prot)) if idx[j] - idx[i] < VENTANA]
            for x in vent:
                for y in vent:
                    if x == y:
                        continue
                    fx, fy = fam_gen[prot[x]], fam_gen[prot[y]]
                    pares = [(u, v) for u in fx for v in fy if u != v and u in ANCLAS and v in ANCLAS]
                    if pares:
                        califica.update([prot[x], prot[y]])
        # agrupamiento por enlace simple (<= VENTANA-1 genes) de los genes nucleo
        grupos, act = [], [0]
        for i in range(1, len(prot)):
            if idx[i] - idx[act[-1]] < VENTANA:
                act.append(i)
            else:
                grupos.append(act)
                act = [i]
        grupos.append(act)
        for gr in grupos:
            ps = [prot[i] for i in gr]
            if not califica & set(ps):
                continue
            fams = sorted(set().union(*[fam_gen[p] for p in ps]))
            loci.append({
                "accession": acc, "contig": contig,
                "gen_inicio": idx[gr[0]], "gen_fin": idx[gr[-1]],
                "inicio_nt": int(g.loc[ps, "inicio"].min()), "fin_nt": int(g.loc[ps, "fin"].max()),
                "n_genes_nucleo": len(ps), "familias": ";".join(fams),
                "anclas": ";".join(f for f in fams if f in ANCLAS),
                "tipos_perfiles": tipo_de(sum((clase_gen[p] for p in ps), [])),
            })
    return loci, len(fam_gen)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--df5", required=True)
    ap.add_argument("--df6", required=True)
    ap.add_argument("--tabla", required=True)
    ap.add_argument("--genomas", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prodigal", default="prodigal")
    ap.add_argument("--psiblast", default="psiblast")
    ap.add_argument("--makeblastdb", default="makeblastdb")
    ap.add_argument("--cpus", type=int, default=32)
    ap.add_argument("--seleccion", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for exe in (a.prodigal, a.psiblast, a.makeblastdb):
        v = subprocess.run([exe, "-v" if exe == a.prodigal else "-version"],
                           capture_output=True, text=True)
        log(f"  {exe}: {(v.stdout + v.stderr).strip().splitlines()[0]}")

    tab = preparar_perfiles(a, out)

    t = pd.read_csv(a.tabla, sep="\t", dtype=str)
    if "estado" in t.columns:
        t = t[t["estado"] == "OK"].copy()
    t["codigo_genetico"] = t["codigo_genetico"].astype(float).astype(int)
    if not set(t["codigo_genetico"]) <= {11, 4}:
        detener(f"codigos geneticos inesperados: {set(t['codigo_genetico'])}", out)
    faltan = [x for x in t["accession"] if not (Path(a.genomas) / f"{x}.fna").exists()]
    if faltan:
        detener(f"faltan FASTA: {faltan}", out)

    log("=" * 70)
    log(f"PASOS 2.2-2.4  {len(t)} genomas; {len(tab):,} perfiles; e-value <= {EVALUE}")
    todos_loci, clases, todos_hn = [], [], []
    (out / "asignacion").mkdir(exist_ok=True)
    for r in t.itertuples():
        acc = r.accession
        genes = predecir_genes(acc, r.codigo_genetico, a, out)
        n_sec, largo = 0, 0
        for n, s in zip(*leer_fasta(Path(a.genomas) / f"{acc}.fna")):
            n_sec += 1
            largo += len(s)
        dens = len(genes) / (largo / 1000)
        sin_genes = n_sec - genes["contig"].nunique()
        h = buscar(acc, list(tab.index), a, out)
        s = asignar(h, tab)
        s.to_csv(out / "asignacion" / f"{acc}.tsv", sep="\t", index=False)
        if len(s):
            hn = s[s["perfil_nucleo"]].merge(genes[["proteina", "contig", "idx", "largo_aa"]], on="proteina")
            hn.insert(0, "accession", acc)
            todos_hn.append(hn)
            n_parc = int((s["perfil_nucleo"] & ~s["nucleo"]).sum())
        else:
            n_parc = 0
        loci, n_prot_nucleo = loci_cas(acc, genes, s)
        todos_loci.extend(loci)
        clase = "cas+" if loci else "cas-"
        aviso = "" if 0.7 <= dens <= 1.2 else "  AVISO densidad"
        log(f"  {acc}  cod {r.codigo_genetico}  {len(genes):,} genes ({dens:.2f}/kb; "
            f"{sin_genes} sec. sin genes){aviso}  hits {len(h):,}  prot. nucleo {n_prot_nucleo}  "
            f"(<{COBERTURA_MIN:.0%} perfil: {n_parc})  loci {len(loci)}  -> {clase}  "
            + " | ".join(f"{l['contig']}:{l['familias']}" for l in loci))
        clases.append({"accession": acc, "codigo_genetico": r.codigo_genetico, "n_genes": len(genes),
                       "genes_por_kb": round(dens, 3), "secuencias_sin_genes": sin_genes,
                       "proteinas_nucleo": n_prot_nucleo, "n_loci_cas": len(loci), "clase": clase})

    cols_l = ["accession", "contig", "gen_inicio", "gen_fin", "inicio_nt", "fin_nt",
              "n_genes_nucleo", "familias", "anclas", "tipos_perfiles"]
    pd.DataFrame(todos_loci, columns=cols_l).to_csv(out / "loci_cas.tsv", sep="\t", index=False)
    if todos_hn:
        cols_h = ["accession", "contig", "idx", "proteina", "largo_aa", "perfil", "familia",
                  "qstart", "qend", "qlen", "cobertura_perfil", "sstart", "send", "evalue", "bitscore", "nucleo"]
        pd.concat(todos_hn)[cols_h].sort_values(["accession", "contig", "idx"]).to_csv(
            out / "hits_nucleo.tsv", sep="\t", index=False)
    cl = pd.DataFrame(clases)
    cl.to_csv(out / "clase_genomas.tsv", sep="\t", index=False)
    log(f"  Clases: {cl['clase'].value_counts().to_dict()}; loci cas: {len(todos_loci)}")

    if a.seleccion:
        log("=" * 70)
        log(f"PASO 2.5  Seleccion final (cupos {CUPO}, maximo {MAX_FILO} por filo)")
        x = t.merge(cl[["accession", "clase", "n_loci_cas"]], on="accession")
        x["orden"] = x["orden"].astype(int)
        x = x.sort_values("orden")
        n_clase, n_filo, est = Counter(), Counter(), []
        for r in x.itertuples():
            if all(n_clase[c] >= CUPO[c] for c in CUPO):
                est.append("no_examinado_cupos_completos")
            elif n_clase[r.clase] >= CUPO[r.clase]:
                est.append("no_aceptado_cupo_clase")
            elif n_filo[r.filo] >= MAX_FILO:
                est.append("no_aceptado_cupo_filo")
            else:
                n_clase[r.clase] += 1
                n_filo[r.filo] += 1
                est.append("aceptado")
        x["estado_seleccion"] = est
        x.to_csv(out / "genomas_examinados.tsv", sep="\t", index=False)
        fin = x[x["estado_seleccion"] == "aceptado"]
        fin.to_csv(out / "seleccion_final.tsv", sep="\t", index=False)
        log(f"  Aceptados: {dict(n_clase)}; filos: {dict(n_filo)}")
        log(f"  Motivos: {x['estado_seleccion'].value_counts().to_dict()}")
        if all(n_clase[c] >= CUPO[c] for c in CUPO):
            log("  Cupos completos: seleccion_final.tsv tiene los 20 genomas.")
        else:
            falta = {c: CUPO[c] - n_clase[c] for c in CUPO if n_clase[c] < CUPO[c]}
            log(f"  Cupos incompletos, faltan {falta}: descargar el siguiente lote (paso 1.6).")
    (out / "anotacion_cas.log").write_text("\n".join(registro) + "\n")


if __name__ == "__main__":
    main()
