#!/usr/bin/env python3
"""
tabla_S4c_tiempos.py
Supplementary Table S4c: tiempo de ejecucion de CRISPR-UNet y de las cuatro
herramientas comparadoras sobre los FASTA de prueba de las dos particiones.
Ninguna cifra se escribe a mano: las de las comparadoras se leen de los JSON de
recursos y las de CRISPR-UNet de los logs de las corridas de tiempo.

ENTRADAS
  --recursos  directorio con recursos_<herramienta>_<particion>[_sufijo].json
              Cuando hay varias corridas de la misma herramienta y particion se
              toma la que respeta el tope de nucleos declarado en Metodos 2.4
              (tiempo de CPU / tiempo de pared <= --max_nucleos); si hay mas de
              una, la mas reciente. Asi se descartan las corridas de ~125
              nucleos sin tener que fiarse del nombre del archivo.
  --logs      directorio con tiempos_{cpu,cuda}_{aleatoria,genero}_*.log
  --time_v    (opcional) directorio con las salidas de /usr/bin/time -v de esas
              mismas corridas, nombradas timev_{cpu,cuda}_{aleatoria,genero}*.txt,
              para llenar el tiempo de CPU y la memoria pico de CRISPR-UNet
SALIDAS
  --out       tabla_S4c.tsv (y el mismo contenido en Markdown en la salida
              estandar, listo para pegar en el manuscrito)
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ETQ = {"crispr_unet": "CRISPR-UNet", "ccf": "CRISPRCasFinder",
       "crisprdetect": "CRISPRDetect", "crispridentify": "CRISPRidentify",
       "pilercr": "PILER-CR"}
PARTICION = {"aleatoria": "Random", "genero": "Genus-disjoint"}
ORDEN = ["CRISPR-UNet", "PILER-CR", "CRISPRDetect", "CRISPRCasFinder", "CRISPRidentify"]


def leer_log_unet(ruta):
    """Lee contigs, nt, tiempo total e inferencia de un log de crispr_unet_predict."""
    t = ruta.read_text()
    d = {}
    m = re.search(r"contigs:\s*([\d,]+)\s*\|\s*nt:\s*([\d,]+)", t)
    if m:
        d["secuencias"] = int(m.group(1).replace(",", ""))
        d["nt"] = int(m.group(2).replace(",", ""))
    m = re.search(r"Tiempo total:\s*([\d.]+)\s*s", t)
    if m:
        d["pared_s"] = float(m.group(1))
    m = re.search(r"inferencia\s+([\d.]+)\s*s\s*\|\s*posproceso\s+([\d.]+)\s*s", t)
    if m:
        d["inferencia_s"] = float(m.group(1))
        d["posproceso_s"] = float(m.group(2))
    m = re.search(r"Checkpoint:\s*(\S+)", t)
    if m:
        d["checkpoint"] = m.group(1)
    return d


def leer_time_v(ruta):
    """Tiempo de CPU (usuario + sistema) y RSS pico de una salida de /usr/bin/time -v."""
    t = ruta.read_text()
    d = {}
    u = re.search(r"User time \(seconds\):\s*([\d.]+)", t)
    s = re.search(r"System time \(seconds\):\s*([\d.]+)", t)
    if u and s:
        d["cpu_s"] = round(float(u.group(1)) + float(s.group(1)), 1)
    r = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", t)
    if r:
        d["rss_pico_mb"] = round(int(r.group(1)) / 1024)
    e = re.search(r"Elapsed \(wall clock\) time[^)]*\):\s*([\d:.]+)", t)
    if e:
        partes = [float(x) for x in e.group(1).split(":")]
        s = 0.0
        for x in partes:
            s = s * 60 + x
        d["pared_s"] = round(s, 1)
    return d


def elegir_recursos(ruta, herramienta, particion, max_nucleos):
    """De todas las corridas de esa herramienta y particion, la que respeta el tope."""
    candidatos = []
    for f in sorted(ruta.glob(f"recursos_{herramienta}_{particion}*.json")):
        d = json.loads(f.read_text())
        if not d.get("pared_s"):
            continue
        d["archivo"] = f.name
        d["nucleos_medios"] = d["cpu_s"] / d["pared_s"]
        candidatos.append(d)
    validos = [d for d in candidatos if d["nucleos_medios"] <= max_nucleos]
    if not validos:
        return None, candidatos
    validos.sort(key=lambda d: d.get("fecha", ""))
    return validos[-1], candidatos


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recursos", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--time_v")
    ap.add_argument("--max_nucleos", type=float, default=32.0)
    ap.add_argument("--gpu", default="1 GPU")
    ap.add_argument("--cpu", default="32 CPU cores")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec, logs = Path(a.recursos), Path(a.logs)
    tv = Path(a.time_v) if a.time_v else None

    filas, notas = [], []
    for part in ["aleatoria", "genero"]:
        # ---- CRISPR-UNet, de los logs de las corridas de tiempo ----
        for equipo, clave in [("cuda", a.gpu), ("cpu", a.cpu)]:
            cand = sorted(logs.glob(f"tiempos_{equipo}_{part}_*.log"))
            if not cand:
                notas.append(f"falta el log tiempos_{equipo}_{part}_*.log")
                continue
            d = leer_log_unet(cand[-1])
            f = {"Partition": PARTICION[part], "Tool": "CRISPR-UNet", "Hardware": clave,
                 "Wall-clock time (s)": round(d["pared_s"], 1),
                 "CPU time (s)": None, "Mean cores": None,
                 "Throughput (Mbp/h)": round(d["nt"] / 1e6 / d["pared_s"] * 3600, 1),
                 "Peak RSS (MB)": None,
                 "_fuente": cand[-1].name,
                 "_inferencia_s": d.get("inferencia_s"),
                 "_posproceso_s": d.get("posproceso_s")}
            if tv:
                t = sorted(tv.glob(f"timev_{equipo}_{part}*.txt"))
                if t:
                    v = leer_time_v(t[-1])
                    f["CPU time (s)"] = v.get("cpu_s")
                    f["Peak RSS (MB)"] = v.get("rss_pico_mb")
                    if v.get("cpu_s"):
                        f["Mean cores"] = round(v["cpu_s"] / d["pared_s"], 1)
                    # el tiempo de pared de la tabla sale del log; si la salida de
                    # /usr/bin/time -v es de otra corrida, los dos no concuerdan
                    if v.get("pared_s") and abs(v["pared_s"] - d["pared_s"]) > 0.05 * d["pared_s"]:
                        notas.append(f"timev_{equipo}_{part}: Elapsed {v['pared_s']} s no "
                                     f"concuerda con el log ({d['pared_s']} s); comprueba que "
                                     f"ambos sean de la misma corrida")
                    f["_fuente"] += f"; {t[-1].name}"
                else:
                    notas.append(f"falta timev_{equipo}_{part}*.txt")
            filas.append(f)
        # ---- comparadoras, de los JSON de recursos ----
        for h in ["pilercr", "crisprdetect", "ccf", "crispridentify"]:
            d, cand = elegir_recursos(rec, h, part, a.max_nucleos)
            if d is None:
                notas.append(f"sin corrida de {h}/{part} dentro de {a.max_nucleos:g} "
                             f"nucleos (candidatos: {[c['archivo'] for c in cand]})")
                continue
            if len(cand) > 1:
                fuera = [c["archivo"] for c in cand if c["nucleos_medios"] > a.max_nucleos]
                if fuera:
                    notas.append(f"{h}/{part}: se usa {d['archivo']}; se descartan por "
                                 f"exceder el tope de nucleos {fuera}")
            filas.append({"Partition": PARTICION[part], "Tool": ETQ[h], "Hardware": a.cpu,
                          "Wall-clock time (s)": round(d["pared_s"], 1),
                          "CPU time (s)": round(d["cpu_s"], 1),
                          "Mean cores": round(d["nucleos_medios"], 1),
                          # mbp_por_h lo calculo el script de medicion con el tiempo de
                          # pared sin redondear; pared_s se guarda ya redondeado a 0.1 s,
                          # asi que recalcularlo aqui desviaria las corridas mas cortas
                          "Throughput (Mbp/h)": round(d.get("mbp_por_h")
                                                      if d.get("mbp_por_h") is not None
                                                      else d["mbp"] / d["pared_s"] * 3600, 1),
                          "Peak RSS (MB)": d["rss_pico_mb"],
                          "_fuente": d["archivo"], "_inferencia_s": None,
                          "_posproceso_s": None})

    t = pd.DataFrame(filas)
    t["Peak RSS (MB)"] = t["Peak RSS (MB)"].astype("Int64")
    t["_orden"] = t["Tool"].map({n: i for i, n in enumerate(ORDEN)})
    t["_equipo"] = (t["Hardware"] != a.gpu).astype(int)
    t = (t.sort_values(["Partition", "_orden", "_equipo"],
                       key=lambda c: c.map({"Random": 0, "Genus-disjoint": 1})
                       if c.name == "Partition" else c)
         .drop(columns=["_orden", "_equipo"]).reset_index(drop=True))
    t.to_csv(a.out, sep="\t", index=False)

    cols = [c for c in t.columns if not c.startswith("_")]
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join("-----" for _ in cols) + " |")
    for _, r in t.iterrows():
        celdas = []
        for c in cols:
            v = r[c]
            celdas.append("—" if pd.isna(v) else
                          (f"{v:,.1f}" if isinstance(v, float) else f"{v:,}"
                           if isinstance(v, (int,)) else str(v)))
        print("| " + " | ".join(celdas) + " |")
    print()
    u = t[t["Tool"] == "CRISPR-UNet"]
    for _, r in u.iterrows():
        if pd.notna(r["_inferencia_s"]):
            print(f"CRISPR-UNet {r['Partition']} ({r['Hardware']}): inferencia "
                  f"{r['_inferencia_s']} s de {r['Wall-clock time (s)']} s, posproceso "
                  f"{r['_posproceso_s']} s  [{r['_fuente']}]")
    for n in notas:
        print(f"AVISO: {n}")
    print(f"Escrito: {a.out}")


if __name__ == "__main__":
    main()
