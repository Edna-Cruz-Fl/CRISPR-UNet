#!/bin/bash

##Description:
## Alineamiento de los espaciadores del conjunto de analisis contra la DB de
## fagos de las mismas muestras (crass_db), con los MISMOS parametros que la
## busqueda contra UHVDB, para que las dos sean comparables.
## El FASTA de consultas es el que ya genero buscar_espaciadores_uhvdb.py en
## aleph (metagenomica/uhvdb/consultas.fasta y consultas_barajadas.fasta), asi
## que los identificadores S0000001... son los mismos en las dos busquedas.

##Parameters:
## $1: ruta del directorio de la DB
#  Example: /scratch/robertobs/rb/crass_crispr_data/db
## $2: nombre de la DB (sin extension)
#  Example: crass_db
## $3: ruta del FASTA de consultas
#  Example: /scratch/ednacf/Data/crass/consultas.fasta
## $4: ruta del archivo de salida
#  Example: /scratch/ednacf/Result/crass/hits_real.tsv

##qsub -R y -l h_rt=23:59:59 -pe thread 8 blastn_espaciadores_crass.sh /scratch/robertobs/rb/crass_crispr_data/db crass_db /scratch/ednacf/Data/crass/consultas.fasta /scratch/ednacf/Result/crass/hits_real.tsv
##qsub -R y -l h_rt=23:59:59 -pe thread 8 blastn_espaciadores_crass.sh /scratch/robertobs/rb/crass_crispr_data/db crass_db /scratch/ednacf/Data/crass/consultas_barajadas.fasta /scratch/ednacf/Result/crass/hits_barajado.tsv

## Nombre del job
#$ -N BlastnCrass

#$ -j y
#$ -o /scratch/ednacf/Programs

set -e -o pipefail
source $HOME/.bashrc
source /share/apps/Profiles/share-profile.sh
module load programs/blast-2.12.0

export BLASTDB=$1

echo "Blastn-short contra $2 con $NSLOTS cores"
blastn -task blastn-short -db $2 -query $3 \
  -dust no -soft_masking false -word_size 9 -evalue 1 -max_target_seqs 5000 \
  -num_threads $NSLOTS \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen" \
  -out $4

echo "Alineamientos escritos: $(wc -l < $4)"
echo "Job finalizado..."
