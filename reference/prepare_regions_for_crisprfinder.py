#!/usr/bin/env python3
"""
Script para preparar regiones genómicas con arreglos CRISPR para análisis con CRISPRCasFinder

Input:  crispr_arrays_extracted.csv
Output: - regions_to_extract.csv
        - extracted_regions.fasta
        - preparation_summary.txt

Autor: Edna Cruz
Fecha: 2026-03-14
"""

import os
import sys
import csv
import time
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict
import pandas as pd
from Bio import Entrez, SeqIO
from io import StringIO

# Configuración de Entrez
Entrez.email = os.environ.get("NCBI_EMAIL")
Entrez.api_key = os.environ.get("NCBI_API_KEY")

# Parámetros
MAX_DISTANCE = 50000        # 50 kb - distancia máxima para clustering
UPSTREAM_FLANK = 2000       # 2 kb upstream
DOWNSTREAM_FLANK = 8000     # 8 kb downstream
MAX_REQUESTS_PER_SECOND = 10
CHECKPOINT_INTERVAL = 100   # Guardar progreso cada 100 regiones


class RegionPreparer:
    """Prepara regiones genómicas para análisis con CRISPRCasFinder"""
    
    def __init__(self, input_csv: str, output_dir: str, log_dir: str, 
                 test_mode: bool = False, test_genomes: int = 10):
        """
        Inicializa el preparador de regiones
        
        Args:
            input_csv: Ruta al archivo crispr_arrays_extracted.csv
            output_dir: Directorio para archivos de salida
            log_dir: Directorio para logs
            test_mode: Si es True, procesa solo los primeros N genomas
            test_genomes: Número de genomas a procesar en modo test
        """
        self.input_csv = input_csv
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        self.test_mode = test_mode
        self.test_genomes = test_genomes
        
        # Crear directorios si no existen
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurar logging
        self._setup_logging()
        
        # Estadísticas
        self.stats = {
            'total_arrays': 0,
            'total_contigs': 0,
            'total_regions': 0,
            'total_downloaded': 0,
            'failed_downloads': 0,
            'contig_lengths': {}
        }
        
        # Cache de longitudes de contigs
        self.contig_lengths = {}
        
        # Archivo de checkpoint
        self.checkpoint_file = self.output_dir / 'download_checkpoint.txt'
        self.downloaded_regions = self._load_checkpoint()
    
    def _setup_logging(self):
        """Configura el sistema de logging"""
        log_file = self.log_dir / 'ncbi_download.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info("="*70)
        self.logger.info("PREPARACIÓN DE REGIONES PARA CRISPRCasFinder")
        self.logger.info("="*70)
    
    def _load_checkpoint(self) -> set:
        """Carga regiones ya descargadas desde checkpoint"""
        if not self.checkpoint_file.exists():
            return set()
        
        downloaded = set()
        with open(self.checkpoint_file, 'r') as f:
            for line in f:
                downloaded.add(line.strip())
        
        self.logger.info(f"Checkpoint cargado: {len(downloaded)} regiones ya descargadas")
        return downloaded
    
    def _save_checkpoint(self, region_id: str):
        """Guarda progreso en checkpoint"""
        with open(self.checkpoint_file, 'a') as f:
            f.write(f"{region_id}\n")
    
    def load_crispr_arrays(self) -> pd.DataFrame:
        """
        Carga el archivo CSV con arreglos CRISPR
        
        Returns:
            DataFrame con arreglos CRISPR
        """
        self.logger.info(f"\nCargando arreglos CRISPR desde: {self.input_csv}")
        
        df = pd.read_csv(self.input_csv)
        self.stats['total_arrays'] = len(df)
        
        self.logger.info(f"  Total de arreglos cargados: {len(df):,}")
        
        # Modo test: filtrar solo primeros N genomas
        if self.test_mode:
            unique_assemblies = df['assembly_id'].unique()[:self.test_genomes]
            df = df[df['assembly_id'].isin(unique_assemblies)]
            self.logger.info(f"  MODO TEST: Procesando solo {self.test_genomes} genomas")
            self.logger.info(f"  Arreglos en subset: {len(df):,}")
        
        return df
    
    def cluster_arrays_by_distance(self, arrays: pd.DataFrame) -> List[Dict]:
        """
        Agrupa arreglos CRISPR por contig y crea regiones mediante clustering
        
        Args:
            arrays: DataFrame con arreglos CRISPR
            
        Returns:
            Lista de diccionarios con información de cada región
        """
        self.logger.info("\nAgrupando arreglos por contig y aplicando clustering...")
        
        regions = []
        region_counter = 0
        
        # Agrupar por assembly_id y contig_id
        grouped = arrays.groupby(['assembly_id', 'contig_id'])
        self.stats['total_contigs'] = len(grouped)
        
        self.logger.info(f"  Total de contigs únicos: {len(grouped):,}")
        
        for (assembly_id, contig_id), group in grouped:
            # Ordenar por posición start
            group_sorted = group.sort_values('start').reset_index(drop=True)
            
            # Inicializar primer cluster
            clusters = []
            current_cluster = {
                'arrays': [group_sorted.iloc[0]],
                'start': group_sorted.iloc[0]['start'],
                'end': group_sorted.iloc[0]['end']
            }
            
            # Clustering por distancia
            for idx in range(1, len(group_sorted)):
                array = group_sorted.iloc[idx]
                distance = array['start'] - current_cluster['end']
                
                if distance <= MAX_DISTANCE:
                    # Agregar al cluster actual
                    current_cluster['arrays'].append(array)
                    current_cluster['end'] = array['end']
                else:
                    # Guardar cluster actual y empezar nuevo
                    clusters.append(current_cluster)
                    current_cluster = {
                        'arrays': [array],
                        'start': array['start'],
                        'end': array['end']
                    }
            
            # Agregar último cluster
            clusters.append(current_cluster)
            
            # Crear regiones a partir de clusters
            for cluster_idx, cluster in enumerate(clusters, 1):
                region_counter += 1
                
                region = {
                    'region_id': f"reg_{region_counter:06d}",
                    'assembly_id': assembly_id,
                    'contig_id': contig_id,
                    'cluster_start': cluster['start'],
                    'cluster_end': cluster['end'],
                    'num_arrays': len(cluster['arrays']),
                    'array_ids': ';'.join([
                        f"array_{int(arr['start'])}_{int(arr['end'])}" 
                        for arr in cluster['arrays']
                    ]),
                    'arrays': cluster['arrays']
                }
                
                regions.append(region)
        
        self.stats['total_regions'] = len(regions)
        self.logger.info(f"  Regiones creadas: {len(regions):,}")
        
        # Estadísticas de clustering
        arrays_per_region = [r['num_arrays'] for r in regions]
        self.logger.info(f"  Arreglos por región (promedio): {sum(arrays_per_region)/len(arrays_per_region):.2f}")
        self.logger.info(f"  Arreglos por región (máximo): {max(arrays_per_region)}")
        
        return regions
    
    def get_contig_length(self, contig_id: str) -> int:
        """
        Obtiene la longitud de un contig descargando solo el header del FASTA
        
        Args:
            contig_id: ID del contig
            
        Returns:
            Longitud del contig en bp
        """
        # Verificar cache
        if contig_id in self.contig_lengths:
            return self.contig_lengths[contig_id]
        
        try:
            self.logger.debug(f"  Obteniendo longitud de {contig_id}...")
            
            # Descargar solo el header (más rápido que secuencia completa)
            handle = Entrez.efetch(
                db="nucleotide",
                id=contig_id,
                rettype="fasta",
                retmode="text"
            )
            
            record = SeqIO.read(handle, "fasta")
            handle.close()
            
            length = len(record.seq)
            
            # Guardar en cache
            self.contig_lengths[contig_id] = length
            self.stats['contig_lengths'][contig_id] = length
            
            self.logger.debug(f"    Longitud: {length:,} bp")
            
            # Rate limiting
            time.sleep(1.0 / MAX_REQUESTS_PER_SECOND)
            
            return length
            
        except Exception as e:
            self.logger.error(f"  Error obteniendo longitud de {contig_id}: {e}")
            # Retornar valor grande por defecto si falla
            return 10_000_000  # 10 Mb por defecto
    
    def calculate_extended_regions(self, regions: List[Dict]) -> List[Dict]:
        """
        Calcula coordenadas extendidas con flancos, respetando límites del contig
        
        Args:
            regions: Lista de regiones
            
        Returns:
            Lista de regiones con coordenadas extendidas
        """
        self.logger.info("\nCalculando regiones extendidas con flancos...")
        self.logger.info(f"  Upstream flank: {UPSTREAM_FLANK:,} bp")
        self.logger.info(f"  Downstream flank: {DOWNSTREAM_FLANK:,} bp")
        
        # Obtener longitudes de contigs únicos
        unique_contigs = set(r['contig_id'] for r in regions)
        self.logger.info(f"\n  Obteniendo longitudes de {len(unique_contigs)} contigs únicos...")
        
        for idx, contig_id in enumerate(unique_contigs, 1):
            if idx % 10 == 0:
                self.logger.info(f"    Progreso: {idx}/{len(unique_contigs)}")
            self.get_contig_length(contig_id)
        
        # Calcular coordenadas extendidas
        self.logger.info("\n  Aplicando flancos a regiones...")
        
        for region in regions:
            contig_length = self.contig_lengths.get(
                region['contig_id'], 
                10_000_000  # Default si no se pudo obtener
            )
            
            # Calcular coordenadas extendidas
            extended_start = region['cluster_start'] - UPSTREAM_FLANK
            extended_end = region['cluster_end'] + DOWNSTREAM_FLANK
            
            # Aplicar límites del contig
            region['region_start'] = max(1, extended_start)
            region['region_end'] = min(contig_length, extended_end)
            region['region_length'] = region['region_end'] - region['region_start'] + 1
            region['contig_length'] = contig_length
            
            # Marcar si se aplicaron límites
            region['start_capped'] = extended_start < 1
            region['end_capped'] = extended_end > contig_length
        
        return regions
    
    def save_regions_table(self, regions: List[Dict], output_file: str):
        """
        Guarda tabla con información de regiones
        
        Args:
            regions: Lista de regiones
            output_file: Ruta al archivo de salida
        """
        self.logger.info(f"\nGuardando tabla de regiones en: {output_file}")
        
        fieldnames = [
            'region_id',
            'assembly_id',
            'contig_id',
            'region_start',
            'region_end',
            'region_length',
            'cluster_start',
            'cluster_end',
            'num_arrays',
            'array_ids',
            'contig_length',
            'start_capped',
            'end_capped'
        ]
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(regions)
        
        self.logger.info(f"  Tabla guardada: {len(regions):,} regiones")
    
    def download_region_sequence(self, region: Dict) -> str:
        """
        Descarga la secuencia de una región desde NCBI
        
        Args:
            region: Diccionario con información de la región
            
        Returns:
            Secuencia en formato string, o None si falla
        """
        try:
            handle = Entrez.efetch(
                db="nucleotide",
                id=region['contig_id'],
                rettype="fasta",
                retmode="text",
                seq_start=region['region_start'],
                seq_stop=region['region_end']
            )
            
            record = SeqIO.read(handle, "fasta")
            handle.close()
            
            # Rate limiting
            time.sleep(1.0 / MAX_REQUESTS_PER_SECOND)
            
            return str(record.seq)
            
        except Exception as e:
            self.logger.error(f"  Error descargando {region['region_id']}: {e}")
            self.stats['failed_downloads'] += 1
            return None
    
    def download_and_write_fasta(self, regions: List[Dict], output_fasta: str):
        """
        Descarga secuencias y escribe archivo FASTA
        
        Args:
            regions: Lista de regiones
            output_fasta: Ruta al archivo FASTA de salida
        """
        self.logger.info(f"\nDescargando secuencias de NCBI...")
        self.logger.info(f"  Total de regiones a descargar: {len(regions):,}")
        self.logger.info(f"  Rate limit: {MAX_REQUESTS_PER_SECOND} requests/segundo")
        
        # Abrir archivo FASTA
        with open(output_fasta, 'a' if self.downloaded_regions else 'w') as fasta_out:
            
            for idx, region in enumerate(regions, 1):
                region_id = region['region_id']
                
                # Saltar si ya fue descargada (checkpoint)
                if region_id in self.downloaded_regions:
                    continue
                
                # Progreso
                if idx % 10 == 0 or idx == 1:
                    self.logger.info(f"  Progreso: {idx}/{len(regions)} ({idx/len(regions)*100:.1f}%)")
                
                # Descargar secuencia
                sequence = self.download_region_sequence(region)
                
                if sequence is None:
                    continue
                
                # Crear header descriptivo
                header = (
                    f">{region_id}|{region['assembly_id']}|{region['contig_id']}|"
                    f"{region['region_start']}-{region['region_end']}|"
                    f"arrays_{region['num_arrays']}"
                )
                
                # Escribir al FASTA
                fasta_out.write(f"{header}\n")
                
                # Escribir secuencia en líneas de 80 caracteres
                for i in range(0, len(sequence), 80):
                    fasta_out.write(f"{sequence[i:i+80]}\n")
                
                # Actualizar estadísticas
                self.stats['total_downloaded'] += 1
                
                # Guardar checkpoint
                self._save_checkpoint(region_id)
                
                # Checkpoint cada N regiones
                if idx % CHECKPOINT_INTERVAL == 0:
                    self.logger.info(f"  Checkpoint guardado en región {idx}")
        
        self.logger.info(f"\n  Descarga completada")
        self.logger.info(f"  Regiones descargadas: {self.stats['total_downloaded']:,}")
        self.logger.info(f"  Fallos: {self.stats['failed_downloads']}")
    
    def save_summary(self, output_file: str):
        """Guarda resumen del procesamiento"""
        self.logger.info(f"\nGuardando resumen en: {output_file}")
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("RESUMEN DE PREPARACIÓN DE REGIONES\n")
            f.write("="*70 + "\n\n")
            
            f.write("PARÁMETROS:\n")
            f.write(f"  Max distancia para clustering: {MAX_DISTANCE:,} bp\n")
            f.write(f"  Flanco upstream: {UPSTREAM_FLANK:,} bp\n")
            f.write(f"  Flanco downstream: {DOWNSTREAM_FLANK:,} bp\n\n")
            
            f.write("ESTADÍSTICAS:\n")
            f.write(f"  Total de arreglos CRISPR: {self.stats['total_arrays']:,}\n")
            f.write(f"  Total de contigs únicos: {self.stats['total_contigs']:,}\n")
            f.write(f"  Total de regiones creadas: {self.stats['total_regions']:,}\n")
            f.write(f"  Regiones descargadas: {self.stats['total_downloaded']:,}\n")
            f.write(f"  Fallos en descarga: {self.stats['failed_downloads']}\n\n")
            
            if self.stats['contig_lengths']:
                lengths = list(self.stats['contig_lengths'].values())
                f.write("LONGITUDES DE CONTIGS:\n")
                f.write(f"  Mínimo: {min(lengths):,} bp\n")
                f.write(f"  Máximo: {max(lengths):,} bp\n")
                f.write(f"  Promedio: {sum(lengths)/len(lengths):,.0f} bp\n")
        
        self.logger.info("  Resumen guardado")
    
    def run(self):
        """Ejecuta el pipeline completo"""
        start_time = time.time()
        
        try:
            # Paso 1: Cargar arreglos CRISPR
            arrays_df = self.load_crispr_arrays()
            
            # Paso 2: Clustering y creación de regiones
            regions = self.cluster_arrays_by_distance(arrays_df)
            
            # Paso 3: Calcular regiones extendidas con flancos
            regions = self.calculate_extended_regions(regions)
            
            # Paso 4: Guardar tabla de regiones
            regions_table_file = self.output_dir / 'regions_to_extract.csv'
            self.save_regions_table(regions, regions_table_file)
            
            # Paso 5: Descargar secuencias y generar FASTA
            fasta_file = self.output_dir / 'extracted_regions.fasta'
            self.download_and_write_fasta(regions, fasta_file)
            
            # Paso 6: Guardar resumen
            summary_file = self.output_dir / 'preparation_summary.txt'
            self.save_summary(summary_file)
            
            # Tiempo total
            elapsed_time = time.time() - start_time
            self.logger.info(f"\n{'='*70}")
            self.logger.info(f"PROCESO COMPLETADO")
            self.logger.info(f"Tiempo total: {elapsed_time/60:.1f} minutos")
            self.logger.info(f"{'='*70}\n")
            
            return True
            
        except Exception as e:
            self.logger.error(f"\n ERROR CRÍTICO: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Función principal"""
    parser = argparse.ArgumentParser(
        description='Preparar regiones genómicas para análisis con CRISPRCasFinder'
    )
    
    parser.add_argument(
        '--input',
        required=True,
        help='Archivo CSV con arreglos CRISPR (crispr_arrays_extracted.csv)'
    )
    
    parser.add_argument(
        '--output-dir',
        required=True,
        help='Directorio para archivos de salida'
    )
    
    parser.add_argument(
        '--log-dir',
        required=True,
        help='Directorio para logs'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Modo test: procesar solo primeros N genomas'
    )
    
    parser.add_argument(
        '--test-genomes',
        type=int,
        default=10,
        help='Número de genomas a procesar en modo test (default: 10)'
    )
    
    args = parser.parse_args()
    
    # Crear y ejecutar preparador
    preparer = RegionPreparer(
        input_csv=args.input,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        test_mode=args.test,
        test_genomes=args.test_genomes
    )
    
    success = preparer.run()
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
