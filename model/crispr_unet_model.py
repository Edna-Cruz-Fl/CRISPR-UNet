#!/usr/bin/env python3
"""
crispr_unet_model.py
Arquitectura configurable de CRISPR-UNet y codificacion de secuencias.

Este modulo lo importan el entrenamiento y TODOS los scripts de evaluacion
(regiones, genomas completos, metagenomica), para garantizar que la
arquitectura y la codificacion sean identicas en todas las etapas.

Configuracion por defecto = arquitectura del borrador (SeqUNet v6,
1,070,465 parametros). Las opciones permiten las variantes de la ablacion:

  arch            'unet' | 'cnn_plana'
  norm            'group' | 'batch'
  dilataciones    True  -> codificador d=1, cuello d=2,4,8, decodificador d=2,1,1
                  False -> d=1 en toda la red
  bloques_cuello  3 (defecto) | 1 | 0
  skip            True  -> conexiones de salto codificador-decodificador
  atencion        numero de capas de autoatencion en el cuello (0 = ninguna)
  max_len         longitud de ventana (multiplo de 8)

Codificacion de entrada (IUPAC fraccional): cada posicion es la distribucion
de bases que admite el codigo (R = 0.5 A + 0.5 G, N = 0.25 cada una).
El complemento reverso equivale a invertir posiciones y canales [A,C,G,T].

Autora: Edna Cruz
Fecha: 2026-10-11
"""

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Codificacion IUPAC fraccional
# ---------------------------------------------------------------------------

_IUPAC = {
    "A": (1, 0, 0, 0), "C": (0, 1, 0, 0), "G": (0, 0, 1, 0), "T": (0, 0, 0, 1),
    "R": (.5, 0, .5, 0), "Y": (0, .5, 0, .5), "S": (0, .5, .5, 0),
    "W": (.5, 0, 0, .5), "K": (0, 0, .5, .5), "M": (.5, .5, 0, 0),
    "B": (0, 1 / 3, 1 / 3, 1 / 3), "D": (1 / 3, 0, 1 / 3, 1 / 3),
    "H": (1 / 3, 1 / 3, 0, 1 / 3), "V": (1 / 3, 1 / 3, 1 / 3, 0),
    "N": (.25, .25, .25, .25),
}
_ORDEN = list(_IUPAC.keys())                     # indice de codigo 0..14
TABLA_ONEHOT = np.array([_IUPAC[c] for c in _ORDEN], dtype=np.float32)  # (15, 4)

# Byte ASCII -> indice de codigo; cualquier caracter desconocido se trata como N
_LUT = np.full(256, _ORDEN.index("N"), dtype=np.uint8)
for _i, _c in enumerate(_ORDEN):
    _LUT[ord(_c)] = _i
    _LUT[ord(_c.lower())] = _i


def codificar_secuencia(seq: str) -> np.ndarray:
    """Secuencia -> arreglo uint8 de indices de codigo (compacto en memoria)."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def onehot_desde_codigos(codigos: np.ndarray) -> np.ndarray:
    """Indices de codigo (L,) -> matriz (4, L) float32."""
    return TABLA_ONEHOT[codigos].T.copy()


def onehot(seq: str) -> np.ndarray:
    return onehot_desde_codigos(codificar_secuencia(seq))


def complemento_reverso_onehot(x):
    """(4, L) o (B, 4, L): invierte posiciones y canales A<->T, C<->G."""
    if isinstance(x, torch.Tensor):
        return torch.flip(x, dims=[-2, -1])
    return x[..., ::-1, ::-1].copy()


# ---------------------------------------------------------------------------
# Bloques
# ---------------------------------------------------------------------------

def _normalizacion(tipo, canales):
    if tipo == "group":
        return nn.GroupNorm(8 if canales % 8 == 0 else 1, canales)
    if tipo == "batch":
        return nn.BatchNorm1d(canales)
    raise ValueError(f"Normalizacion desconocida: {tipo}")


class BloqueResidual(nn.Module):
    """Igual a ResidualDilatedBlock1D del borrador, con normalizacion configurable."""

    def __init__(self, c_in, c_out, dilatacion=1, norm="group", dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 3, padding=dilatacion, dilation=dilatacion)
        self.norm1 = _normalizacion(norm, c_out)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, padding=dilatacion, dilation=dilatacion)
        self.norm2 = _normalizacion(norm, c_out)
        self.skip = nn.Identity() if c_in == c_out else nn.Conv1d(c_in, c_out, 1)

    def forward(self, x):
        r = self.skip(x)
        x = self.dropout(self.act(self.norm1(self.conv1(x))))
        x = self.norm2(self.conv2(x))
        return self.act(x + r)


class AtencionCuello(nn.Module):
    """Capas de autoatencion sobre el cuello de botella (resolucion L/8).

    Motivacion: una repeticion directa se reconoce porque su secuencia se
    repite a lo largo de la ventana; la autoatencion compara directamente
    cada posicion con todas las demas, sin depender del campo receptivo.
    """

    def __init__(self, canales, n_capas, largo, n_cabezas=4, dropout=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, largo, canales))
        nn.init.normal_(self.pos, std=0.02)
        capa = nn.TransformerEncoderLayer(
            d_model=canales, nhead=n_cabezas, dim_feedforward=2 * canales,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(capa, num_layers=n_capas,
                                             enable_nested_tensor=False)

    def forward(self, x):                      # x: (B, C, L)
        h = x.transpose(1, 2) + self.pos       # (B, L, C)
        h = self.encoder(h)
        return h.transpose(1, 2)


# ---------------------------------------------------------------------------
# Arquitecturas
# ---------------------------------------------------------------------------

CONFIG_DEFECTO = dict(
    arch="unet", norm="group", dilataciones=True, bloques_cuello=3,
    skip=True, atencion=0, max_len=256, canales=(32, 64, 128, 192), dropout=0.1,
)


class UNet1D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c1, c2, c3, c4 = cfg["canales"]
        n, dp, sk = cfg["norm"], cfg["dropout"], cfg["skip"]
        dil = cfg["dilataciones"]
        d_cuello = [2, 4, 8] if dil else [1, 1, 1]
        d_dec = (2, 1, 1) if dil else (1, 1, 1)
        self.skip = sk

        self.enc1 = BloqueResidual(4, c1, 1, n, dp)
        self.enc2 = BloqueResidual(c1, c2, 1, n, dp)
        self.enc3 = BloqueResidual(c2, c3, 1, n, dp)
        self.pool = nn.MaxPool1d(2)

        bloques, c_in = [], c3
        for k in range(cfg["bloques_cuello"]):
            bloques.append(BloqueResidual(c_in, c4, d_cuello[k], n, dp))
            c_in = c4
        if not bloques:
            bloques.append(nn.Conv1d(c3, c4, 1))
        self.cuello = nn.Sequential(*bloques)
        self.atencion = (AtencionCuello(c4, cfg["atencion"], cfg["max_len"] // 8,
                                        dropout=dp)
                         if cfg["atencion"] > 0 else nn.Identity())

        self.up3 = nn.ConvTranspose1d(c4, c3, 2, stride=2)
        self.dec3 = BloqueResidual(c3 * (2 if sk else 1), c3, d_dec[0], n, dp)
        self.up2 = nn.ConvTranspose1d(c3, c2, 2, stride=2)
        self.dec2 = BloqueResidual(c2 * (2 if sk else 1), c2, d_dec[1], n, dp)
        self.up1 = nn.ConvTranspose1d(c2, c1, 2, stride=2)
        self.dec1 = BloqueResidual(c1 * (2 if sk else 1), c1, d_dec[2], n, dp)
        self.final = nn.Conv1d(c1, 1, 1)

    def _unir(self, up, enc):
        return torch.cat([up, enc], dim=1) if self.skip else up

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.atencion(self.cuello(self.pool(e3)))
        d3 = self.dec3(self._unir(self.up3(b), e3))
        d2 = self.dec2(self._unir(self.up2(d3), e2))
        d1 = self.dec1(self._unir(self.up1(d2), e1))
        return self.final(d1)                   # logits (B, 1, L)


class CNNPlana(nn.Module):
    """Linea base sin U-Net: bloques residuales a resolucion completa, sin
    submuestreo ni conexiones de salto, con dilataciones 1-2-4-8-8-4-2-1
    (campo receptivo de 121 nt) y numero de parametros comparable."""

    def __init__(self, cfg, canales=128):
        super().__init__()
        dil = [1, 2, 4, 8, 8, 4, 2, 1] if cfg["dilataciones"] else [1] * 8
        capas, c_in = [], 4
        for d in dil:
            capas.append(BloqueResidual(c_in, canales, d, cfg["norm"], cfg["dropout"]))
            c_in = canales
        self.red = nn.Sequential(*capas)
        self.final = nn.Conv1d(canales, 1, 1)

    def forward(self, x):
        return self.final(self.red(x))


def construir_modelo(cfg=None):
    c = dict(CONFIG_DEFECTO)
    if cfg:
        c.update(cfg)
    c["canales"] = tuple(c["canales"])
    if c["max_len"] % 8:
        raise ValueError("max_len debe ser multiplo de 8")
    if c["arch"] == "unet":
        return UNet1D(c), c
    if c["arch"] == "cnn_plana":
        return CNNPlana(c), c
    raise ValueError(f"Arquitectura desconocida: {c['arch']}")


def cargar_modelo(ruta_ckpt, device="cpu"):
    """Carga un checkpoint guardado por train_crispr_unet.py (pesos + configuracion)."""
    # weights_only=False: checkpoint propio (contiene la configuracion ademas
    # de los pesos); necesario con checkpoints guardados antes de la correccion
    ck = torch.load(ruta_ckpt, map_location=device, weights_only=False)
    modelo, cfg = construir_modelo(ck["config"])
    modelo.load_state_dict(ck["state_dict"])
    return modelo.to(device).eval(), cfg


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
