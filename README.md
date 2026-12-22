# CRISPR-UNet

One-dimensional residual U-Net that segments CRISPR direct repeats (DRs) at nucleotide resolution, followed by CRISPR-array reconstruction. This repository contains the code used in the manuscript *CRISPR-UNet: nucleotide-resolution segmentation of CRISPR direct repeats in bacterial genomes and metagenomic contigs*.

Model weights, reference annotations, predictions and source data for every table and figure are deposited in Zenodo: https://doi.org/10.5281/zenodo.25508268. The DOI is reserved and will become active when the record is published. During peer review, the data are available to editors and reviewers through a private link.

## Layout

| Folder | Contents | Manuscript |
|---|---|---|
| model/ | Architecture, training, ablation | Sections 2.2, 3.1; Table 2; Figures 1, 3; Supplementary Table S2, Figure S1 |
| reference/ | Reannotation with CRISPRCasFinder, filtering, masks, partitions, audit | Section 2.1; Table 1; Supplementary Methods S1, Table S1 |
| inference/ | Prediction, post-processing selection, shuffled-sequence control | Section 2.3; Supplementary Tables S3a–S3d, Figures S2–S4 |
| evaluation/ | Comparator runs, metrics, identity stratification, runtime | Sections 2.4, 3.2–3.3; Tables 3–4; Figures 4–5; Supplementary Tables S4a–S4c |
| specificity/ | Synthetic arrays and biological negative panel | Sections 2.5, 3.4; Table 6; Figures 6–7; Supplementary Table S5 |
| recent_genomes/ | Genome selection, cas annotation, consensus loci | Sections 2.6, 3.3; Table 5; Supplementary Tables S6a, S6c, S6d |
| metagenomics/ | Metagenomic predictions, consensus loci, cas context, protospacer search | Sections 2.7, 3.5; Table 7; Figure 8; Supplementary Tables S6b, S6e–S6g |
| figures/ | Figure generation | Figures 3–8, Supplementary Figures S1–S5 |

## Installation

```
conda env create -f environment.yml
conda activate crispr_unet
```

Some scripts import modules from other folders. From the root of the repository, set:

```
export PYTHONPATH="$PWD/model:$PWD/reference:$PWD/evaluation:$PWD/recent_genomes"
```

## Quick start

Download `models.tar.gz` from the Zenodo record and extract it into a `data/` folder in the root of the repository:

```
mkdir -p data && tar -xzf models.tar.gz -C data
```

Then run, with your own sequences in `genome.fasta`:

```
python inference/crispr_unet_predict.py --fasta genome.fasta --ckpt data/models/aleatoria_s1/best.pth --out_dir out \
    --combinar centro --tta_rc --sigma 1.0 --threshold 0.4 --spacer_min 22 --spacer_max 93 \
    --dr_len_tol_pct 0.15 --sim_small 0.19 --sim_large 0.5 --min_drs 3
```

To check the installation, extract `metagenomics.tar.gz` into `data/` as well and run the same command with `--fasta data/metagenomics/contigs_con_loci.fasta`. The report (`out/reporte_final.txt`) should give 794 arrays and 6,505 direct repeats in 1,720 contigs, the values reported in Section 3.5.

## Paths and credentials

- Several scripts contain paths of the servers where the analyses were run (`/home/ecruzf/...`, `/scratch/...`), including the locations of the comparator tools in `evaluation/run_herramientas_benchmark.py`. Edit them before running those scripts.
- `reference/prepare_regions_for_crisprfinder.py` downloads sequences from NCBI. Set `NCBI_EMAIL` and, optionally, `NCBI_API_KEY` as environment variables before running it.

## License

Code: MIT (see LICENSE.txt). Data in the Zenodo record: CC BY 4.0.
