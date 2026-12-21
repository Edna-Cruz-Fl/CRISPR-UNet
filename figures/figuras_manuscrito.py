#!/usr/bin/env python3
"""
figuras_manuscrito.py
Genera las figuras del manuscrito de CRISPR-UNet (en ingles) con un estilo
grafico unico, a partir de las tablas de figuras_datos/.

FIGURAS
  Fig3_ablation                 Estudio de ablacion (Seccion 3.1, Tabla 2)
  Fig4_identity_stratification  Desempeno en prueba segun la identidad con el
                                entrenamiento (Seccion 3.3, Tabla 4)
  FigS1_training_curves         Curvas de entrenamiento de los modelos finales
  FigS2_calibration             Calibracion y AP en validacion (Secc. 2.5, 3.2)
  FigS3_sensitivity             Sensibilidad al umbral de probabilidad y al
                                criterio de coincidencia de DR (Secc. 2.5, 2.6, 3.3)
  FigS4_jaccard_specificity     Umbrales de Jaccard y control barajado (Secc. 3.2)
  Fig5_benchmark                Comparacion con otras herramientas en prueba (Secc. 3.4, Tabla 5)
  FigS5_benchmark_criterion     F1 de DR de las cinco herramientas segun el criterio (Secc. 3.4)
  FigS6_runtime                 Tiempo y rendimiento con el mismo presupuesto de nucleos (Secc. 3.9)
  Fig6_synthetic                Conjunto sintetico con repeticiones de Markov (Secc. 3.5)
  Fig7_negative_panel           Panel biologico negativo (Secc. 3.6, Tabla 6)
  Fig8_metagenomic_contigs      Contigs metagenomicos: loci consenso, identidad de la
                                DR y protoespaciadores en UHVDB (Secc. 3.8, Tabla 8)

ESTILO (comun a todas las figuras)
  - Anchos de revista: 89 mm (una columna) y 183 mm (dos columnas).
  - Tipografia sans-serif (Arial/Helvetica si estan instaladas), 7 pt; etiquetas
    de panel en negrita (a, b, c).
  - Paleta apta para daltonismo (Okabe-Ito); el mismo color identifica siempre
    la misma particion: azul = particion aleatoria, bermellon = por genero.
  - Ejes sin marco superior ni derecho, lineas de 0.6 pt.
  - Salida vectorial (PDF y SVG, fuentes incrustadas) y PNG a 600 ppp.

ENTRADAS (relativas a --datos, por defecto figuras_datos/)
  entrenamiento_por_corrida.tsv, curvas_entrenamiento.tsv
  derivacion_posproceso/{calibracion_val, pr_auc_val, sensibilidad_umbral}.tsv
  especificidad_jaccard/{jaccard_distribucion, especificidad_umbral_jaccard}.tsv
  estratificacion_identidad/estratificacion_{aleatoria,genero}[_por_semilla].tsv
  benchmark/resumen_{aleatoria,genero}_ref3.tsv, recursos_<herramienta>_<particion>.json,
            crispr_unet_cpu32_<particion>.tsv, crispr_unet_gpu_<particion>_s<k>.tsv
  metagenomica/{loci_consenso_metagenomica, espaciadores_concordancia,
                aciertos_por_herramienta, concordancia_aciertos_resumen}.tsv
  --metricas: carpeta con <particion>_s<semilla>/resumen_benchmark.tsv
              (por defecto metricas_test/ref3), para la sensibilidad del criterio de DR

USO
  python figuras_manuscrito.py --datos figuras_datos --metricas metricas_test/ref3 \\
      --out figuras
  python figuras_manuscrito.py --solo Fig3 Fig4      # solo algunas

Autora: Edna Cruz
Fecha: 2026-10-12
Actualizado: 2026-12-13 (Fig. 7: nueva funcion fig7_panel_negativo(), lee figuras_datos/negcontrol/; Fig. 6: version de 2 paneles con el conjunto de Markov, lee figuras_datos/sintetico_neg_fix/). 2026-12-12 (Figs. 5 y S5: particion aleatoria en a y por genero en b, y «partition» en vez de «split»; Fig. S2: leyenda abajo a la derecha y letras de panel alineadas; Fig. S4: leyenda del histograma en la leyenda superior). 2026-12-11: Fig. 4 con una sola etiqueta del eje x e intervalos en %
             2026-12-10 (Fig. 3: etiquetas con codigo de variante y nombres
  de la Tabla 2; eje del panel b como AP). Particiones como "partition" en
  todas las figuras; Fig. S1c como AP.
"""

import argparse
import glob
import logging
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# =============================================================================
# Estilo
# =============================================================================

MM = 1 / 25.4
ANCHO_1 = 89 * MM
ANCHO_2 = 183 * MM

COL = {  # Okabe-Ito
    "aleatoria": "#0072B2", "genero": "#D55E00", "gris": "#7F7F7F",
    "gris_claro": "#BDBDBD", "verde": "#009E73", "amarillo": "#E69F00",
    "celeste": "#56B4E9", "rosa": "#CC79A7", "negro": "#1A1A1A",
}
ETQ_PART = {"aleatoria": "Random partition", "genero": "Genus-disjoint partition"}
ETQ_INTERVALO = {"identidad = 1.00": "100", "0.90 a < 1.00": "90–<100",   # como la Tabla 4
                 "0.80 a < 0.90": "80–<90", "< 0.80": "<80"}
ORDEN_INTERVALO = list(ETQ_INTERVALO)
ETQ_VARIANTE = {  # codigo + nombre, igual que la Tabla 2 del manuscrito
    "C1": "C1 Reverse-complement augmentation + 512-nt window",
    "V1": "V1 Reverse-complement augmentation",
    "V7": "V7 512-nt input window",
    "V0": "V0 Baseline U-Net (256-nt window)",
    "V8": "V8 Bottleneck self-attention",
    "V5": "V5 No encoder–decoder skip connections",
    "V3": "V3 Batch instead of group normalization",
    "V4": "V4 Single bottleneck block",
    "V2": "V2 No dilated convolutions",
    "V6": "V6 Full-resolution residual CNN",
}


HERRAMIENTAS = ["crispr_unet", "crispridentify", "crisprdetect", "pilercr"]
ETQ_HERR = {"crispr_unet": "CRISPR-UNet", "crispridentify": "CRISPRidentify",
            "crisprdetect": "CRISPRDetect", "pilercr": "PILER-CR", "ccf": "CRISPRCasFinder"}
COL_HERR = {"crispr_unet": COL["negro"], "crispridentify": COL["verde"],
            "crisprdetect": COL["amarillo"], "pilercr": COL["rosa"], "ccf": COL["gris"]}
NIVELES = [("f1_nt", "Nucleotide"), ("f1_dr", "DR"), ("f1_locus", "Locus"), ("f1_arr", "Array")]


def leer_benchmark(datos, part, ref="ref3"):
    df = leer(datos / "benchmark" / f"resumen_{part}_{ref}.tsv")
    if df is None:
        return None
    df["h"] = df["herramienta"].str.replace(r"_s\d+$", "", regex=True)
    return df


def aplicar_estilo():
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    disponibles = {f.name for f in mpl.font_manager.fontManager.ttflist}
    fuente = next((f for f in ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans",
                               "DejaVu Sans"] if f in disponibles), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [fuente],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
        "mathtext.fontset": "custom", "mathtext.rm": fuente,
        "mathtext.it": f"{fuente}:italic", "mathtext.bf": f"{fuente}:bold",
    })
    return fuente


def etiqueta_panel(ax, letra, dx=-0.16, dy=1.04):
    ax.text(dx, dy, letra, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="bottom", ha="left")


def leyenda_superior(fig, extra=None, ncol=None):
    """Leyenda unica sobre la figura: particiones (color) + estilos de linea."""
    h = [Line2D([], [], color=COL[p], lw=1.2, marker="o", ms=3, label=ETQ_PART[p])
         for p in ETQ_PART]
    h += extra or []
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=ncol or len(h), columnspacing=1.4, handlelength=2.2, fontsize=6.5)


def guardar(fig, out, nombre):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{nombre}.{ext}")
    plt.close(fig)
    print(f"  {nombre}  ->  {out}/{nombre}.{{pdf,svg,png}}")


def leer(ruta, **kw):
    ruta = Path(ruta)
    if not ruta.exists():
        print(f"  AVISO: no existe {ruta}; se omite la figura que lo requiere")
        return None
    return pd.read_csv(ruta, sep="\t", **kw)


def como_bool(serie):
    return serie.astype(str).str.lower().isin(["true", "1"])


# =============================================================================
# Figura 3. Ablacion
# =============================================================================

def fig3_ablacion(datos, out):
    df = leer(datos / "entrenamiento_por_corrida.tsv")
    if df is None:
        return
    df = df[df["variante"].isin(ETQ_VARIANTE)].drop_duplicates("corrida")
    base = df[df["variante"] == "V0"][["f1", "pr_auc"]].mean()
    df = df.assign(d_f1=(df["f1"] - base["f1"]) * 1e3,
                   d_pr=(df["pr_auc"] - base["pr_auc"]) * 1e3)
    resumen = df.groupby("variante").agg(f1=("d_f1", "mean"), f1_sd=("d_f1", "std"),
                                         pr=("d_pr", "mean"), pr_sd=("d_pr", "std"),
                                         n=("n_parametros", "first"))
    resumen = resumen.sort_values("f1")
    y = np.arange(len(resumen))

    # Paneles apilados (a arriba, b abajo) para que cada uno use todo el ancho
    fig, axes = plt.subplots(2, 1, figsize=(ANCHO_2, 115 * MM),
                             gridspec_kw=dict(hspace=0.38))
    for ax, col, sd, titulo in [(axes[0], "f1", "f1_sd", "ΔF1 vs baseline (×10$^{-3}$)"),
                                (axes[1], "pr", "pr_sd", "ΔAP vs baseline (×10$^{-3}$)")]:
        ax.axvline(0, color=COL["gris"], lw=0.6, ls=(0, (2, 2)), zorder=0)
        for i, (var, r) in enumerate(resumen.iterrows()):
            if var == "C1":
                c = COL["negro"]
            elif var == "V0":
                c = COL["gris"]
            else:
                c = COL["aleatoria"] if r[col] > 0 else COL["genero"]
            pts = df.loc[df["variante"] == var, "d_f1" if col == "f1" else "d_pr"]
            ax.scatter(pts, np.full(len(pts), i) + np.linspace(-0.12, 0.12, len(pts)),
                       s=7, facecolor="white", edgecolor=c, lw=0.6, zorder=2)
            ax.errorbar(r[col], i, xerr=r[sd], fmt="o", color=c, ms=4, capsize=1.8,
                        elinewidth=0.8, capthick=0.8, zorder=3)
        ax.set_xlabel(titulo)
        ax.grid(axis="x", color="#EEEEEE", lw=0.5, zorder=-1)
        ax.set_ylim(-0.6, len(resumen) - 0.4)
        ax.set_yticks(y)
        ax.set_yticklabels([ETQ_VARIANTE[v] for v in resumen.index])
        for t_, v in zip(ax.get_yticklabels(), resumen.index):
            if v == "C1":
                t_.set_fontweight("bold")
        # numero de parametros a la derecha de cada panel
        ax2 = ax.twinx()
        ax2.set_ylim(ax.get_ylim())
        ax2.set_yticks(y)
        ax2.set_yticklabels([f"{n / 1e6:.2f} M" for n in resumen["n"]], fontsize=6,
                            color=COL["gris"])
        ax2.tick_params(length=0)
        ax2.spines["right"].set_visible(False)
        ax2.set_ylabel("Parameters", color=COL["gris"], fontsize=6.5)
    # letras de panel en el margen izquierdo de la figura (antes de las etiquetas)
    fig.canvas.draw()
    x_izq = min(ax.get_tightbbox(fig.canvas.get_renderer())
                .transformed(fig.transFigure.inverted()).x0 for ax in axes)
    for ax, letra in zip(axes, "ab"):
        fig.text(x_izq, ax.get_position().y1 + 0.015, letra, fontsize=8,
                 fontweight="bold", va="bottom", ha="left")
    leyenda = [Line2D([], [], marker="o", ls="", color=COL["negro"], ms=4,
                      label="Mean ± s.d. (3 seeds)"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=COL["negro"], ms=3.5,
                      label="Individual seed")]
    axes[0].legend(handles=leyenda, loc="lower right")
    guardar(fig, out, "Fig3_ablation")


# =============================================================================
# Figura 4. Estratificacion por identidad
# =============================================================================

def fig4_estratificacion(datos, out):
    d = datos / "estratificacion_identidad"
    res, sem = {}, {}
    for p in ETQ_PART:
        r = leer(d / f"estratificacion_{p}.tsv")
        s = leer(d / f"estratificacion_{p}_por_semilla.tsv")
        if r is None or s is None:
            return
        res[p] = r[r["intervalo"].isin(ORDEN_INTERVALO)].set_index("intervalo").reindex(ORDEN_INTERVALO)
        sem[p] = s[s["intervalo"].isin(ORDEN_INTERVALO)]

    x = np.arange(len(ORDEN_INTERVALO))
    fig, axes = plt.subplots(1, 3, figsize=(ANCHO_2, 58 * MM),
                             gridspec_kw=dict(wspace=0.42))
    # a: regiones por intervalo
    ax = axes[0]
    w = 0.38
    for k, p in enumerate(ETQ_PART):
        v = res[p]["regiones"].to_numpy()
        ax.bar(x + (k - 0.5) * w, v, w, color=COL[p], label=ETQ_PART[p], lw=0)
        for xi, vi, dr in zip(x + (k - 0.5) * w, v, res[p]["drs_ref"].to_numpy()):
            ax.text(xi, vi * 1.15, f"{int(vi):,}", ha="center", va="bottom", fontsize=5.2,
                    rotation=90, color=COL[p])
    ax.set_yscale("log")
    ax.set_ylim(50, 2e4)
    ax.set_ylabel("Test regions")
    ax.legend(loc="upper right")

    # b: F1 a nivel de DR; c: exhaustividad de DR y de locus
    for ax, metricas, ylab in [(axes[1], [("f1_dr", "-", "DR")], "DR-level F1"),
                               (axes[2], [("rec_dr", "-", "DR"), ("rec_locus", "--", "Locus")],
                                "Recall")]:
        for p in ETQ_PART:
            for m, ls, _ in metricas:
                media = res[p][f"{m}_media"].to_numpy()
                de = res[p][f"{m}_de"].to_numpy()
                ax.errorbar(x, media, yerr=de, color=COL[p], ls=ls, marker="o",
                            ms=3.2, capsize=1.5, elinewidth=0.7, mfc="white" if ls == "--" else COL[p])
        ax.set_ylabel(ylab)
    axes[1].set_ylim(0.90, 1.0)
    axes[2].set_ylim(0.70, 1.0)
    axes[2].legend(handles=[Line2D([], [], color="k", ls="-", marker="o", ms=3, label="DR"),
                            Line2D([], [], color="k", ls="--", marker="o", mfc="white", ms=3,
                                   label="Locus")], loc="lower left")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([ETQ_INTERVALO[i] for i in ORDEN_INTERVALO], rotation=30, ha="right")
    # una sola etiqueta para los tres paneles (en cada panel se encimaba)
    fig.supxlabel("Maximum DR identity to training and validation DRs (%)", fontsize=7, y=-0.10)
    for ax, l in zip(axes, "abc"):
        etiqueta_panel(ax, l, dx=-0.28)
    guardar(fig, out, "Fig4_identity_stratification")


# =============================================================================
# Figura S1. Curvas de entrenamiento
# =============================================================================

def figS1_curvas(datos, out):
    c = leer(datos / "curvas_entrenamiento.tsv")
    if c is None:
        return
    c = c[c["variante"].isin(["aleatoria", "genero"])]
    if c.empty:
        print("  AVISO: no hay curvas de los modelos finales (variantes aleatoria/genero)")
        return
    fig, axes = plt.subplots(1, 3, figsize=(ANCHO_2, 52 * MM), gridspec_kw=dict(wspace=0.38))
    for p in ETQ_PART:
        cp = c[c["particion"] == p]
        for s, g in cp.groupby("semilla"):
            gg = g.pivot_table(index="epoca", columns="metrica", values="valor")
            axes[0].plot(gg.index, gg["train_loss"], color=COL[p], lw=0.7, ls="--", alpha=0.8)
            axes[0].plot(gg.index, gg["val_loss"], color=COL[p], lw=0.9)
            axes[1].plot(gg.index, gg["val_f1"], color=COL[p], lw=0.9)
            axes[2].plot(gg.index, gg["val_pr_auc"], color=COL[p], lw=0.9)
    axes[0].set_ylabel("Binary cross-entropy")
    axes[1].set_ylabel("Validation F1 (nucleotide)")
    axes[2].set_ylabel("Validation AP (nucleotide)")
    for ax, l in zip(axes, "abc"):
        ax.set_xlabel("Epoch")
        etiqueta_panel(ax, l, dx=-0.26)
    axes[0].legend(handles=[Line2D([], [], color=COL["aleatoria"], label=ETQ_PART["aleatoria"]),
                            Line2D([], [], color=COL["genero"], label=ETQ_PART["genero"]),
                            Line2D([], [], color="k", ls="--", lw=0.7, label="Training"),
                            Line2D([], [], color="k", lw=0.9, label="Validation")],
                   loc="upper right")
    guardar(fig, out, "FigS1_training_curves")


# =============================================================================
# Figura S2. Calibracion y AP
# =============================================================================

def figS2_calibracion(datos, out):
    d = datos / "derivacion_posproceso"
    cal, ap = leer(d / "calibracion_val.tsv"), leer(d / "pr_auc_val.tsv")
    if cal is None or ap is None:
        return
    cal["tta"], ap["tta"] = como_bool(cal["tta"]), como_bool(ap["tta"])
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2 * 0.72, 58 * MM),
                             gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.15]))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=COL["gris"], lw=0.6, ls=(0, (2, 2)))
    for p in ETQ_PART:
        g = cal[(cal["particion"] == p) & (cal["combinar"] == "centro") & cal["tta"]]
        g = g[g["n_posiciones"] > 0]
        ece = ap[(ap["particion"] == p) & (ap["combinar"] == "centro") & ap["tta"]]["ece"]
        ax.plot(g["prob_media"], g["frac_dr_observada"], marker="o", color=COL[p], ms=3,
                label=f"ECE = {ece.iloc[0]:.4f}" if len(ece) else ETQ_PART[p])  # colores: leyenda de b
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of DR positions")
    ax.legend(loc="lower right", fontsize=6, handlelength=1.4)

    ax = axes[1]
    configs = [("promedio", False, "Mean"), ("promedio", True, "Mean + RC"),
               ("centro", False, "Center"), ("centro", True, "Center + RC")]
    x = np.arange(len(configs))
    w = 0.38
    for k, p in enumerate(ETQ_PART):
        v = [ap[(ap["particion"] == p) & (ap["combinar"] == c) & (ap["tta"] == t)]["pr_auc_nt"].mean()
             for c, t, _ in configs]
        ax.bar(x + (k - 0.5) * w, v, w, color=COL[p], label=ETQ_PART[p], lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in configs], rotation=30, ha="right")
    ax.set_xlabel("Window aggregation")
    ax.set_ylabel("Validation AP (nucleotide)")
    vals = ap["pr_auc_nt"]
    ax.set_ylim(np.floor(vals.min() * 200) / 200 - 0.005, 1.0)
    ax.legend(loc="upper left", fontsize=6)
    fig.canvas.draw()                              # posiciones finales (aspecto igual en a)
    y_let = max(a.get_position().y1 for a in axes) + 0.03
    for a, letra in zip(axes, "ab"):
        pos = a.get_position()
        fig.text(pos.x0 - 0.3 * pos.width, y_let, letra, fontsize=8, fontweight="bold",
                 va="bottom", ha="left")
    guardar(fig, out, "FigS2_calibration")


# =============================================================================
# Figura S3. Sensibilidad: umbral y criterio de coincidencia de DR
# =============================================================================

def figS3_sensibilidad(datos, metricas, out):
    su = leer(datos / "derivacion_posproceso" / "sensibilidad_umbral.tsv")
    filas = []
    for p in ETQ_PART:
        for f in sorted(glob.glob(str(Path(metricas) / f"{p}_s*" / "resumen_benchmark.tsv"))):
            r = pd.read_csv(f, sep="\t").iloc[0]
            for etq, col in [("1 nt", "f1_dr_s1nt"), ("0.25", "f1_dr_s025"), ("0.50", "f1_dr_s050"),
                             ("0.75", "f1_dr_s075"), ("0.90", "f1_dr_s090")]:
                filas.append(dict(particion=p, criterio=etq, f1=r[col]))
    cr = pd.DataFrame(filas)
    if su is None and cr.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2 * 0.72, 56 * MM), gridspec_kw=dict(wspace=0.4))
    ax = axes[0]
    if su is not None:
        for p in ETQ_PART:
            g = su[su["particion"] == p].sort_values("umbral")
            ax.plot(g["umbral"], g["f1_dr"], color=COL[p], marker="o", ms=2.5)
            ax.plot(g["umbral"], g["prec_dr"], color=COL[p], ls=":", lw=0.8)
            ax.plot(g["umbral"], g["rec_dr"], color=COL[p], ls="--", lw=0.8)
        ax.axvline(0.4, color=COL["negro"], lw=0.6, ls=(0, (2, 2)))
        ax.text(0.4, 1.01, "selected", transform=ax.get_xaxis_transform(), fontsize=5.5,
                ha="center", va="bottom")
        ax.set_xlabel("Probability threshold")
        ax.set_ylabel("Validation DR-level metric")
    ax = axes[1]
    if not cr.empty:
        orden = ["1 nt", "0.25", "0.50", "0.75", "0.90"]
        x = np.arange(len(orden))
        for p in ETQ_PART:
            g = cr[cr["particion"] == p].groupby("criterio")["f1"].agg(["mean", "std"]).reindex(orden)
            ax.errorbar(x, g["mean"], yerr=g["std"], color=COL[p], marker="o", ms=3,
                        capsize=1.5, elinewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(orden)
        ax.set_xlabel("DR match: minimum reciprocal overlap")
        ax.set_ylabel("Test DR-level F1")
    leyenda_superior(fig, [Line2D([], [], color="k", lw=1.2, label="F1"),
                           Line2D([], [], color="k", ls=":", lw=1.0, label="Precision (a)"),
                           Line2D([], [], color="k", ls="--", lw=1.0, label="Recall (a)")])
    etiqueta_panel(axes[0], "a", dx=-0.27)
    etiqueta_panel(axes[1], "b", dx=-0.27)
    guardar(fig, out, "FigS3_sensitivity")


# =============================================================================
# Figura S4. Umbrales de Jaccard y control barajado
# =============================================================================

def figS4_jaccard(datos, out):
    d = datos / "especificidad_jaccard"
    dist, esp = leer(d / "jaccard_distribucion.tsv"), leer(d / "especificidad_umbral_jaccard.tsv")
    if dist is None or esp is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2 * 0.72, 56 * MM), gridspec_kw=dict(wspace=0.42))
    ax = axes[0]
    chicos = dist[dist["n_drs"] <= 6]
    bins = np.linspace(0, 1, 41)
    hist_h = []
    for origen, color, etq in [("val_TP", COL["verde"], "Matched"),
                               ("val_FP", COL["rosa"], "Unmatched")]:
        v = chicos.loc[chicos["origen"] == origen, "sim_jaccard"]
        ax.hist(v, bins=bins, histtype="stepfilled", alpha=0.35, color=color, lw=0)
        ax.hist(v, bins=bins, histtype="step", color=color, lw=0.8)
        hist_h.append(mpl.patches.Patch(facecolor=mpl.colors.to_rgba(color, 0.35), edgecolor=color,
                                        lw=0.8, label=f"{etq} (a; n = {len(v):,})"))
    nb = int((dist["origen"] == "barajado").sum())
    print(f"    FigS4: arreglos en validacion barajada sin filtro = {nb} (indicarlo en el pie)")
    for xv, etq in [(0.19, "training-derived"), (0.65, "heuristic")]:
        ax.axvline(xv, color=COL["negro"], lw=0.6, ls=(0, (2, 2)))
        ax.text(xv, 1.01, etq, transform=ax.get_xaxis_transform(), fontsize=5.5,
                ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.7, ax.get_ylim()[1] * 3)
    ax.set_xlabel("Jaccard similarity to group consensus")
    ax.set_ylabel("Predicted arrays with ≤6 DRs (both partitions)")

    ax = axes[1]
    malla = esp[esp["umbrales"].str.startswith("malla")]
    for p in ETQ_PART:
        g = malla[malla["particion"] == p].sort_values("sim_small")
        ax.plot(g["sim_small"], g["rec_arr_val"], color=COL[p], marker="o", ms=2.5)
        ax.plot(g["sim_small"], g["prec_arr_val"], color=COL[p], ls=":", lw=0.8, marker="o",
                ms=2, mfc="white")
    for xv, etq in [(0.19, "training-derived"), (0.65, "heuristic")]:
        ax.axvline(xv, color=COL["negro"], lw=0.6, ls=(0, (2, 2)))
        ax.text(xv, 1.01, etq, transform=ax.get_xaxis_transform(), fontsize=5.5,
                ha="center", va="bottom")
    ax.set_xlabel("Jaccard threshold (arrays with ≤6 DRs)")
    ax.set_ylabel("Validation array-level metric")
    leyenda_superior(fig, [Line2D([], [], color="k", lw=1.2, marker="o", ms=3, label="Recall (b)"),
                           Line2D([], [], color="k", ls=":", lw=1.0, marker="o", ms=2.5,
                                  mfc="white", label="Precision (b)")] + hist_h, ncol=3)
    etiqueta_panel(axes[0], "a", dx=-0.28)
    etiqueta_panel(axes[1], "b", dx=-0.28)
    guardar(fig, out, "FigS4_jaccard_specificity")


# =============================================================================
# Figura 5. Comparacion con otras herramientas
# =============================================================================

def fig5_benchmark(datos, out):
    bm = {p: leer_benchmark(datos, p) for p in ["aleatoria", "genero"]}
    if any(v is None for v in bm.values()):
        return
    fig = plt.figure(figsize=(ANCHO_2, 118 * MM))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.28, top=0.95, bottom=0.08)
    # a, b: F1 por nivel
    for k, p in enumerate(["aleatoria", "genero"]):
        ax = fig.add_subplot(gs[0, k])
        df = bm[p]
        x = np.arange(len(NIVELES))
        w = 0.19
        for j, h in enumerate(HERRAMIENTAS):
            g = df[df["h"] == h]
            m = [g[c].mean() for c, _ in NIVELES]
            sd = [g[c].std() if len(g) > 1 else 0 for c, _ in NIVELES]
            ax.bar(x + (j - 1.5) * w, m, w, color=COL_HERR[h], lw=0, label=ETQ_HERR[h],
                   yerr=sd if h == "crispr_unet" else None, capsize=1.2,
                   error_kw=dict(elinewidth=0.6, capthick=0.6))
        ax.axhline(1.0, color=COL["gris"], lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in NIVELES])
        ax.set_ylim(0.75, 1.01)
        ax.set_ylabel("F1")
        ax.set_title(ETQ_PART[p], fontsize=7, pad=3)
        etiqueta_panel(ax, "ab"[k], dx=-0.14)
    # c, d: precision frente a exhaustividad (DR y arreglo)
    limites = {"dr": ((0.84, 1.0), (0.95, 1.002), (0.90, 0.95, 0.98)),
               "arr": ((0.75, 1.0), (0.75, 1.005), (0.80, 0.85, 0.90, 0.95))}
    for k, (nivel, titulo) in enumerate([("dr", "DR level"), ("arr", "Array level")]):
        ax = fig.add_subplot(gs[1, k])
        (x0, x1), (y0, y1), isos = limites[nivel]
        for f1 in isos:
            r = np.linspace(x0, 1, 400)
            with np.errstate(divide="ignore", invalid="ignore"):
                pr = f1 * r / (2 * r - f1)
            ok = (pr >= y0) & (pr <= y1) & (2 * r - f1 > 0)
            ax.plot(r[ok], pr[ok], color="#DDDDDD", lw=0.5, zorder=0)
            if ok.any():
                ax.text(r[ok][-1], pr[ok][-1], f"F1 = {f1:.2f} ", fontsize=5, color=COL["gris"],
                        va="bottom", ha="right")
        for p, mfc in [("genero", None), ("aleatoria", "white")]:
            df = bm[p]
            for h in HERRAMIENTAS:
                g = df[df["h"] == h]
                ax.scatter(g[f"rec_{nivel}"].mean(), g[f"prec_{nivel}"].mean(), s=22,
                           marker="o", facecolor=COL_HERR[h] if mfc is None else mfc,
                           edgecolor=COL_HERR[h], lw=0.9, zorder=3)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(titulo, fontsize=7, pad=3)
        etiqueta_panel(ax, "cd"[k], dx=-0.14)
    h = [mpl.patches.Patch(color=COL_HERR[t], label=ETQ_HERR[t]) for t in HERRAMIENTAS]
    h += [Line2D([], [], color=COL["gris"], ls=(0, (2, 2)), lw=0.8,
                 label="CRISPRCasFinder (consistency control, F1 = 1)"),
          Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=4, label=ETQ_PART["aleatoria"]),
          Line2D([], [], ls="", marker="o", color="k", ms=4, label=ETQ_PART["genero"])]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.995), ncol=4,
               fontsize=6.3, columnspacing=1.3)
    guardar(fig, out, "Fig5_benchmark")


# =============================================================================
# Figura S5. Sensibilidad al criterio de coincidencia por herramienta
# =============================================================================

def figS5_criterio_herramientas(datos, out):
    bm = {p: leer_benchmark(datos, p) for p in ["aleatoria", "genero"]}
    if any(v is None for v in bm.values()):
        return
    crit = [("f1_dr_s1nt", "1 nt"), ("f1_dr_s025", "0.25"), ("f1_dr_s050", "0.50"),
            ("f1_dr_s075", "0.75"), ("f1_dr_s090", "0.90")]
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2 * 0.72, 56 * MM), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    x = np.arange(len(crit))
    for ax, p in zip(axes, ["aleatoria", "genero"]):
        df = bm[p]
        for h in HERRAMIENTAS:
            g = df[df["h"] == h]
            m = [g[c].mean() for c, _ in crit]
            sd = [g[c].std() if len(g) > 1 else 0 for c, _ in crit]
            ax.errorbar(x, m, yerr=sd, color=COL_HERR[h], marker="o", ms=3, capsize=1.2,
                        elinewidth=0.6, lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in crit])
        ax.set_xlabel("DR match: minimum reciprocal overlap")
        ax.set_title(ETQ_PART[p], fontsize=7, pad=3)
    axes[0].set_ylabel("Test DR-level F1")
    etiqueta_panel(axes[0], "a", dx=-0.2)
    etiqueta_panel(axes[1], "b", dx=-0.06)
    h = [Line2D([], [], color=COL_HERR[t], marker="o", ms=3, label=ETQ_HERR[t]) for t in HERRAMIENTAS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.5)
    guardar(fig, out, "FigS5_benchmark_criterion")


# =============================================================================
# Figura S6. Tiempo y rendimiento
# =============================================================================

def figS6_tiempos(datos, out):
    d = datos / "benchmark"
    filas = []
    for p in ["aleatoria", "genero"]:
        for h in ["pilercr", "crisprdetect", "ccf", "crispridentify"]:
            f = d / f"recursos_{h}_{p}.json"
            if f.exists():
                import json
                r = json.loads(f.read_text())
                filas.append(dict(particion=p, config=ETQ_HERR[h], color=COL_HERR[h],
                                  t=r["pared_s"], sd=0, mbp=r["mbp"], nucleos=r["n_cpu"]))
        cpu = leer(d / f"crispr_unet_cpu32_{p}.tsv")
        if cpu is not None:
            filas.append(dict(particion=p, config="CRISPR-UNet (CPU)", color=COL["negro"],
                              t=cpu["tiempo_seg"].sum(), sd=0,
                              mbp=cpu["long_total_nt"].sum() / 1e6, nucleos=32))
        gpu = [leer(f) for f in sorted(d.glob(f"crispr_unet_gpu_{p}_s*.tsv"))]
        gpu = [g for g in gpu if g is not None]
        if gpu:
            t = np.array([g["tiempo_seg"].sum() for g in gpu])
            filas.append(dict(particion=p, config="CRISPR-UNet (GPU)", color=COL["celeste"],
                              t=t.mean(), sd=t.std(ddof=1) if len(t) > 1 else 0,
                              mbp=gpu[0]["long_total_nt"].sum() / 1e6, nucleos=np.nan))
    if not filas:
        return
    df = pd.DataFrame(filas)
    orden = ["CRISPR-UNet (GPU)", "PILER-CR", "CRISPR-UNet (CPU)", "CRISPRDetect",
             "CRISPRCasFinder", "CRISPRidentify"]
    orden = [o for o in orden if o in set(df["config"])]
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2 * 0.8, 58 * MM), sharey=True,
                             gridspec_kw=dict(wspace=0.1))
    y = np.arange(len(orden))
    for ax, p in zip(axes, ["aleatoria", "genero"]):
        g = df[df["particion"] == p].set_index("config").reindex(orden)
        ax.barh(y, g["t"], xerr=g["sd"].replace(0, np.nan), color=g["color"], lw=0,
                height=0.62, error_kw=dict(elinewidth=0.6, capsize=1.2))
        for yi, (t, mbp) in enumerate(zip(g["t"], g["mbp"])):
            etq = f"{t:.0f} s" if t < 120 else f"{t / 60:.1f} min"
            ax.text(t * 1.25, yi, etq, va="center", fontsize=5.8)
        ax.set_xscale("log")
        ax.set_xlim(3, 3e4)
        ax.set_xlabel("Wall-clock time (s, log scale)")
        mbp = g["mbp"].dropna().iloc[0]
        ax.set_title(f"{ETQ_PART[p]} ({mbp:.1f} Mbp)", fontsize=7, pad=3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(orden)
    axes[0].invert_yaxis()
    etiqueta_panel(axes[0], "a", dx=-0.42)
    etiqueta_panel(axes[1], "b", dx=-0.06)
    guardar(fig, out, "FigS6_runtime")


# =============================================================================
# Figura 6. Conjunto sintetico
# =============================================================================

def fig6_sintetico(datos, out):
    """Figura 6: arreglos sinteticos con repeticiones de Markov (corrida de nov 2026).
    Entradas (salidas de evaluar_sintetico.py y sintetico_por_arreglo.py):
      <datos>/sintetico_neg_fix/sintetico_por_herramienta.tsv   deteccion_loci y rec_dr por herramienta y semilla
      <datos>/sintetico_neg_fix/sintetico_deteccion_por_ndrs.tsv deteccion por n.o de copias (media y DE)
    """
    d = datos / "sintetico_neg_fix"
    ph, nd = leer(d / "sintetico_por_herramienta.tsv"), leer(d / "sintetico_deteccion_por_ndrs.tsv")
    if ph is None or nd is None:
        return
    orden = ["ccf", "pilercr", "crispridentify", "crisprdetect", "crispr_unet"]
    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_2, 66 * MM),
                             gridspec_kw=dict(wspace=0.45, width_ratios=[1.15, 1]))
    # a: fraccion de arreglos insertados detectados por herramienta
    ax = axes[0]
    for i, h in enumerate(orden):
        v = ph.loc[ph["herramienta"] == h, "deteccion_loci"].astype(float)
        m = v.mean()
        if len(v) > 1:
            sd = v.std(ddof=1)
            ax.errorbar(m, i, xerr=sd, fmt="o", color=COL_HERR[h], ms=6, capsize=2,
                        elinewidth=0.8, zorder=3)
            ax.scatter(v, [i + 0.18, i - 0.18, i + 0.18][:len(v)], s=14, facecolor="white",
                       edgecolor=COL_HERR[h], lw=0.8, zorder=4)
            txt = f"{m:.3f} ± {sd:.3f}"
            print(f"    Fig6a: {h} por modelo = " + ", ".join(f"{x:.3f}" for x in v))
        else:
            ax.plot(m, i, "o", color=COL_HERR[h], ms=6, zorder=3)
            txt = f"{m:.3f}"
        ax.text(1.03, i, txt, va="center", fontsize=6, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(orden)))
    ax.set_yticklabels([ETQ_HERR[h] for h in orden])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Fraction of inserted arrays detected")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color="k", ms=4.5,
                              label="Mean ± SD (three models)"),
                       Line2D([], [], ls="", marker="o", mfc="white", mec="k", ms=4,
                              label="Individual model")],
              loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=6)
    # b: deteccion segun el numero de copias de la repeticion
    ax = axes[1]
    for h in orden:
        g = nd[nd["herramienta"] == h].sort_values("n_drs")
        sd = g["deteccion_sd"].astype(float) if h == "crispr_unet" else None
        ax.errorbar(g["n_drs"], g["deteccion"], yerr=sd, color=COL_HERR[h], marker="o", ms=3.5,
                    lw=1.0, capsize=1.5, elinewidth=0.7, label=ETQ_HERR[h])
    ax.set_xticks([4, 5, 6, 7, 8])
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Repeat copies per array")
    ax.set_ylabel("Fraction of inserted arrays detected")
    h = [Line2D([], [], color=COL_HERR[t], marker="o", ms=3, label=ETQ_HERR[t]) for t in orden]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=6.5)
    etiqueta_panel(axes[0], "a", dx=-0.42)
    etiqueta_panel(axes[1], "b", dx=-0.2)
    guardar(fig, out, "Fig6_synthetic")


def fig7_panel_negativo(datos, out):
    """Figura 7: panel biologico negativo (Seccion 3.6, Tabla 6).
    Entradas (salidas de resumir_negcontrol.py):
      <datos>/negcontrol/negcontrol_por_grupo.tsv   herramienta x corrida x grupo: arreglos,
                                                     genomas_con_arreglos, arreglos_por_mbp
      <datos>/negcontrol/negcontrol_por_genoma.tsv  herramienta x corrida x genoma: arreglos,
                                                     arreglos_por_mbp, longitud_bp
    CRISPR-UNet: media de las corridas crispr_unet_s1, s2 y s3.
    """
    from matplotlib.colors import LogNorm
    d = datos / "negcontrol"
    grp, gen = leer(d / "negcontrol_por_grupo.tsv"), leer(d / "negcontrol_por_genoma.tsv")
    if grp is None or gen is None:
        return
    filas = ["crispr_unet", "crisprdetect", "pilercr", "crispridentify", "ccf"]
    grupos = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
    etq_grupo = {"G1": "Ascomycota, yeasts", "G2": "Ascomycota, filamentous",
                 "G3": "Basidiomycota", "G4": "Organelle genomes", "G5": "CPR bacteria",
                 "G6": "Host-restricted bacteria", "G7": "Mollicutes",
                 "G8": "Plant nuclear genomes"}
    plantas = {"GCF_902167145.1": "Z. mays", "GCF_000188115.4": "S. lycopersicum",
               "GCF_000003745.3": "V. vinifera", "GCF_001433935.1": "O. sativa",
               "GCF_000001735.4": "A. thaliana"}
    vmin, vmax, x_cero = 1e-3, 10, 1e-4
    norm, cmap = LogNorm(vmin=vmin, vmax=vmax), plt.get_cmap("Greys")
    # media de los tres modelos para CRISPR-UNet; valor unico para las demas herramientas
    g = grp.groupby(["herramienta", "grupo"])[["arreglos", "genomas_con_arreglos",
                                               "arreglos_por_mbp"]].mean()
    n_gen = grp.drop_duplicates("grupo").set_index("grupo")["genomas"]

    fig = plt.figure(figsize=(ANCHO_2, 92 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.6, 0.035, 0.62, 1.0], wspace=0.05)
    ax, cax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])

    # a: mapa de arreglos por herramienta y grupo
    for i, h in enumerate(filas):
        for j, gr in enumerate(grupos):
            r = g.loc[(h, gr)]
            arr, con, tasa = r["arreglos"], r["genomas_con_arreglos"], r["arreglos_por_mbp"]
            if arr > 0:
                c = cmap(norm(max(tasa, vmin)))
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, color=c, lw=0))
                claro = norm(max(tasa, vmin)) > 0.45
            else:
                claro = False
            col_txt = "white" if claro else "black"
            fmt = (lambda v: f"{v:.1f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v)}")
            ax.text(j, i - 0.13, fmt(round(arr, 1)), ha="center", va="center", fontsize=6.5,
                    color=col_txt)
            ax.text(j, i + 0.22, f"{fmt(round(con, 1))}/{int(n_gen[gr])}", ha="center",
                    va="center", fontsize=5.5, color=col_txt)
    ax.set_xlim(-0.5, len(grupos) - 0.5)
    ax.set_ylim(len(filas) - 0.5, -0.5)
    ax.set_xticks(range(len(grupos)))
    ax.set_xticklabels([etq_grupo[x] for x in grupos], rotation=35, ha="right")
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([ETQ_HERR[h] for h in filas])
    for t, h in zip(ax.get_yticklabels(), filas):
        t.set_color(COL_HERR[h])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Arrays per Mbp")
    cb.outline.set_linewidth(0.6)

    # b: arreglos por Mbp en los cinco genomas vegetales (orden por longitud)
    gv = gen[gen["assembly_id"].isin(plantas)]
    orden_pl = (gv.drop_duplicates("assembly_id").sort_values("longitud_bp", ascending=False)
                ["assembly_id"].tolist())
    desp = {"ccf": -0.3, "crispridentify": -0.15, "pilercr": 0.0, "crisprdetect": 0.15,
            "crispr_unet": 0.3}
    for k, acc in enumerate(orden_pl):
        sub = gv[gv["assembly_id"] == acc]
        for h, dy in desp.items():
            v = sub.loc[sub["herramienta"] == h, "arreglos_por_mbp"].astype(float)
            y, m = k + dy, v.mean()
            if h == "crispr_unet":
                bx.plot([v.min(), v.max()], [y, y], color=COL_HERR[h], lw=0.8, zorder=2)
                bx.scatter(v, [y] * len(v), marker="|", s=25, color=COL_HERR[h], lw=0.8, zorder=3)
            if m > 0:
                bx.plot(m, y, "o", color=COL_HERR[h], ms=4, zorder=4)
            else:
                bx.plot(x_cero, y, "o", mfc="white", mec=COL_HERR[h], mew=1.0, ms=4, zorder=4)
    bx.axvline(x_cero, color=COL["gris"], ls="--", lw=0.6, zorder=1)
    bx.set_xscale("log")
    bx.set_xlim(x_cero / 2, vmax)
    bx.set_yticks(range(len(orden_pl)))
    bx.set_yticklabels([plantas[a] for a in orden_pl], style="italic")
    bx.set_ylim(len(orden_pl) - 0.5, -0.5)
    bx.set_xlabel("Arrays per Mbp")
    marcas = [x_cero, 1e-3, 1e-2, 1e-1, 1, 10]
    bx.set_xticks(marcas)
    bx.set_xticklabels(["0", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "$10^{0}$", "$10^{1}$"])
    h = [Line2D([], [], ls="", marker="o", color=COL_HERR[t], ms=4, label=ETQ_HERR[t])
         for t in ["crispr_unet", "crisprdetect", "pilercr", "crispridentify", "ccf"]]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=5, fontsize=6.5)
    etiqueta_panel(ax, "a", dx=-0.22, dy=1.02)
    etiqueta_panel(bx, "b", dx=-0.32, dy=1.02)
    for h in filas:
        tot = grp[grp["herramienta"] == h].groupby("corrida")["arreglos"].sum()
        print(f"    Fig7: {h} total = " + ", ".join(f"{c} {int(x)}" for c, x in tot.items()))
    guardar(fig, out, "Fig7_negative_panel")


# =============================================================================
# Figura 8. Contigs metagenomicos
# =============================================================================

def fig8_metagenomica(datos, out):
    """Figura 8: loci consenso, identidad de la DR y recuperacion de
    protoespaciadores en los contigs metagenomicos (Seccion 3.8, Tabla 8).
    Entradas (copiar a <datos>/metagenomica/):
      loci_consenso_metagenomica.tsv     loci_consenso_metagenomica.py
      espaciadores_concordancia.tsv      loci_consenso_metagenomica.py
      aciertos_por_herramienta.tsv       buscar_espaciadores_uhvdb.py
      concordancia_aciertos_resumen.tsv  buscar_espaciadores_uhvdb.py
    """
    d = datos / "metagenomica"
    loci = leer(d / "loci_consenso_metagenomica.tsv")
    conc = leer(d / "espaciadores_concordancia.tsv")
    ac = leer(d / "aciertos_por_herramienta.tsv")
    acc = leer(d / "concordancia_aciertos_resumen.tsv")
    if loci is None or conc is None:
        return
    orden = ["ccf", "crisprdetect", "crispridentify", "pilercr"]
    loci["confirmado"] = como_bool(loci["confirmado"])

    fig, axes = plt.subplots(2, 2, figsize=(ANCHO_2, 108 * MM))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    fig.subplots_adjust(wspace=0.26, hspace=0.50)

    # a: loci consenso por numero de herramientas
    n = loci.groupby("n_herramientas").size().reindex(range(1, 6), fill_value=0)
    na = loci[loci["confirmado"]].groupby("n_herramientas").size().reindex(range(1, 6), fill_value=0)
    x = list(range(1, 6))
    ax_a.bar(x, n.values, color=COL["gris_claro"], lw=0, label="All consensus loci")
    ax_a.bar(x, na.values, color=COL["aleatoria"], lw=0, label="Analysis set")
    for i, t in zip(x, n.values):
        ax_a.text(i, t, f"{t:,}", ha="center", va="bottom", fontsize=5.5)
    ax_a.set_xticks(x)
    ax_a.set_xlabel("Tools predicting the locus")
    ax_a.set_ylabel("Consensus loci")
    ax_a.set_ylim(0, n.max() * 1.2)
    ax_a.legend(loc="upper right", fontsize=6)
    etiqueta_panel(ax_a, "a")

    # b: identidad de la DR representativa dentro y fuera del conjunto de analisis
    if "identidad_max" in loci.columns:
        bins = [i / 20 for i in range(21)]
        for sub, col, etq in [(loci[~loci["confirmado"]], COL["gris"], "Other loci"),
                              (loci[loci["confirmado"]], COL["aleatoria"], "Analysis set")]:
            v = sub["identidad_max"].dropna()
            if len(v):
                ax_b.hist(v, bins=bins, color=col, alpha=0.8, lw=0,
                          label=f"{etq} (n = {len(v):,})")
        ax_b.axvline(0.90, color=COL["negro"], lw=0.6, ls="--")
        ax_b.set_xlim(0, 1)
        ax_b.set_xlabel("Maximum identity of the representative DR")
        ax_b.set_ylabel("Consensus loci")
        ax_b.legend(loc="upper left", fontsize=6)
    etiqueta_panel(ax_b, "b")

    # c: Jaccard de los conjuntos de espaciadores frente a CRISPR-UNet
    datos_c = [conc.loc[conc["herramienta"] == h, "jaccard"].dropna().values for h in orden]
    bp = ax_c.boxplot(datos_c, widths=0.6, showfliers=False, patch_artist=True,
                      medianprops=dict(color=COL["negro"], lw=1.0),
                      whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
    for caja, h in zip(bp["boxes"], orden):
        caja.set_facecolor(COL_HERR[h])
        caja.set_alpha(0.8)
    g_acc = (acc[acc["criterio"] == "estricto"].set_index("herramienta")
             if acc is not None else None)
    for i, h in enumerate(orden, start=1):
        g = conc[conc["herramienta"] == h]
        if len(g):
            ax_c.text(i, 1.19, f"{100 * como_bool(g['identicos_todos']).mean():.1f}%",
                      ha="center", va="center", fontsize=5.5, color=COL["negro"])
        if g_acc is not None and h in g_acc.index:
            ax_c.text(i, 1.08, f"{100 * g_acc.loc[h, 'prop_identicos']:.1f}%",
                      ha="center", va="center", fontsize=5.5, color=COL["gris"])
    ax_c.set_xticks(range(1, len(orden) + 1))
    ax_c.set_xticklabels([ETQ_HERR[h] for h in orden], rotation=20, ha="right")
    # Las dos filas de porcentajes se rotulan al final de cada fila, en una columna
    # reservada a la derecha: sin titulo (las graficas no lo llevan) y sin leyenda
    # flotante, que se encima con las cajas cuando una llega hasta el piso.
    ax_c.text(len(orden) + 0.55, 1.19, "identical spacer sets", ha="left", va="center",
              fontsize=5.5, color=COL["negro"])
    ax_c.text(len(orden) + 0.55, 1.08, "identical protospacer sets", ha="left", va="center",
              fontsize=5.5, color=COL["gris"])
    ax_c.set_xlim(0.3, len(orden) + 2.35)
    ax_c.set_ylim(0, 1.27)
    ax_c.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_c.set_ylabel("Jaccard index of spacer sets\nwith CRISPR-UNet")
    etiqueta_panel(ax_c, "c")

    # d: recuperacion de protoespaciadores, real y control barajado
    if ac is not None:
        todas = ["crispr_unet"] + orden
        a_i = ac.set_index("herramienta")
        w = 0.38
        for k, (crit, col, etq) in enumerate([("estricto", COL["aleatoria"], "Strict criterion"),
                                              ("permisivo", COL["celeste"], "Permissive criterion")]):
            v = [100 * a_i.loc[h, f"tasa_{crit}_real"] if h in a_i.index else 0 for h in todas]
            b = [100 * a_i.loc[h, f"tasa_{crit}_barajado"] if h in a_i.index else 0 for h in todas]
            pos = [i + (k - 0.5) * w for i in range(len(todas))]
            ax_d.bar(pos, v, w, color=col, lw=0, label=etq)
            # El control barajado se dibuja, pero no lleva entrada en la leyenda:
            # con 0 y 1 acierto las barras no son visibles y anunciarlas confunde.
            # La cifra del control va en el pie de figura y en el texto de 3.8.
            ax_d.bar(pos, b, w, color=COL["negro"], lw=0)
            if k == 0:
                for q, val in zip(pos, v):
                    ax_d.text(q, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=5.5)
        ax_d.set_xticks(range(len(todas)))
        ax_d.set_xticklabels([ETQ_HERR[h] for h in todas], rotation=20, ha="right")
        ax_d.set_ylabel("Spacers with a protospacer\nhit in UHVDB (%)")
        ax_d.set_ylim(0, 78)
        ax_d.set_yticks([0, 20, 40, 60])
        ax_d.legend(loc="upper center", ncol=2, fontsize=5.5, columnspacing=1.2,
                    bbox_to_anchor=(0.5, 1.14))
    etiqueta_panel(ax_d, "d")

    guardar(fig, out, "Fig8_metagenomic_contigs")


# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", default="figuras_datos")
    ap.add_argument("--metricas", default="metricas_test/ref3")
    ap.add_argument("--out", default="figuras")
    ap.add_argument("--solo", nargs="*",
                    help="Fig3 Fig4 Fig5 Fig6 Fig7 Fig8 FigS1 FigS2 FigS3 FigS4 FigS5 FigS6")
    a = ap.parse_args()
    fuente = aplicar_estilo()
    print(f"Fuente: {fuente}")
    datos, out = Path(a.datos), Path(a.out)
    tareas = {
        "Fig3": lambda: fig3_ablacion(datos, out),
        "Fig4": lambda: fig4_estratificacion(datos, out),
        "FigS1": lambda: figS1_curvas(datos, out),
        "FigS2": lambda: figS2_calibracion(datos, out),
        "FigS3": lambda: figS3_sensibilidad(datos, a.metricas, out),
        "FigS4": lambda: figS4_jaccard(datos, out),
        "Fig5": lambda: fig5_benchmark(datos, out),
        "FigS5": lambda: figS5_criterio_herramientas(datos, out),
        "FigS6": lambda: figS6_tiempos(datos, out),
        "Fig6": lambda: fig6_sintetico(datos, out),
        "Fig7": lambda: fig7_panel_negativo(datos, out),
        "Fig8": lambda: fig8_metagenomica(datos, out),
    }
    for nombre, f in tareas.items():
        if not a.solo or nombre in a.solo:
            f()


if __name__ == "__main__":
    main()
