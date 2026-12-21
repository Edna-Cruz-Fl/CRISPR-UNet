#!/usr/bin/env python3
"""
Script para parsear resultados de CRISPRCasFinder

Input:  - extracted_regions.fasta
        - regions_to_extract.csv
        - result.json (de CRISPRCasFinder)
Output: - crispr_repeats_annotated.csv
        - crispr_spacers_annotated.csv
        - extraction_summary.txt

Autor: Edna Cruz
Fecha: 2026-03-14
"""

import os
import sys
import csv
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import pandas as pd


class CRISPRFinderParser:
    """Parsea resultados de CRISPRCasFinder y genera anotaciones"""
    
    def __init__(self, input_fasta: str, regions_table: str, 
                 original_arrays_csv: str, crisprfinder_dir: str, 
                 output_dir: str, log_dir: str):
        """
        Inicializa el parser
        
        Args:
            input_fasta: Archivo FASTA con regiones extraídas
            regions_table: Tabla CSV con información de regiones
            original_arrays_csv: CSV original con arreglos CRISPR (para metadata)
            crisprfinder_dir: Directorio con resultados de CRISPRCasFinder
            output_dir: Directorio para CSVs finales
            log_dir: Directorio para logs
        """
        self.input_fasta = Path(input_fasta)
        self.regions_table = Path(regions_table)
        self.original_arrays_csv = Path(original_arrays_csv)
        self.crisprfinder_dir = Path(crisprfinder_dir)
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir)
        
        # Crear directorios
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurar logging
        self._setup_logging()
        
        # Cargar datos
        self.logger.info("\nCargando datos de entrada...")
        self.regions_df = pd.read_csv(self.regions_table)
        self.logger.info(f"  Tabla de regiones: {len(self.regions_df):,} regiones")
        
        self.original_arrays_df = pd.read_csv(self.original_arrays_csv)
        self.logger.info(f"  Arreglos originales: {len(self.original_arrays_df):,} arreglos")
        
        # Crear índice para búsqueda rápida de metadata
        self._create_metadata_index()
        
        # Estadísticas
        self.stats = {
            'total_regions': len(self.regions_df),
            'total_arrays_detected': 0,
            'total_repeats': 0,
            'total_spacers': 0,
            'arrays_by_subtype': {},
            'repeat_lengths': [],
            'spacer_lengths': []
        }
    
    def _setup_logging(self):
        """Configura logging"""
        log_file = self.log_dir / 'parsing.log'
        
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
        self.logger.info("PARSING DE RESULTADOS DE CRISPRCasFinder")
        self.logger.info("="*70)
    
    def _create_metadata_index(self):
        """
        Crea índice para búsqueda rápida de metadata (organism, subtype)
        por assembly_id y contig_id
        """
        self.logger.info("\nCreando índice de metadata...")
        
        # Agrupar por assembly y contig
        self.metadata_index = {}
        
        for _, row in self.original_arrays_df.iterrows():
            key = (row['assembly_id'], row['contig_id'])
            
            if key not in self.metadata_index:
                self.metadata_index[key] = {
                    'organism': row['organism'],
                    'system_subtype': row['system_subtype']
                }
        
        self.logger.info(f"  Indice creado: {len(self.metadata_index):,} entradas (assembly, contig)")
    
    def get_metadata(self, assembly_id: str, contig_id: str) -> Dict[str, str]:
        """
        Obtiene metadata (organism, subtype) para un assembly/contig
        
        Args:
            assembly_id: ID del ensamblaje
            contig_id: ID del contig
            
        Returns:
            Diccionario con organism y system_subtype
        """
        key = (assembly_id, contig_id)
        
        if key in self.metadata_index:
            return self.metadata_index[key]
        else:
            # Si no se encuentra, retornar valores por defecto
            self.logger.warning(f"  Metadata no encontrada para {assembly_id}/{contig_id}")
            return {
                'organism': 'Unknown',
                'system_subtype': 'Unknown'
            }
    
    def parse_result_json(self) -> Optional[Dict]:
        """
        Parsea el archivo result.json de CRISPRCasFinder
        
        Returns:
            Diccionario con resultados parseados o None si falla
        """
        result_json = self.crisprfinder_dir / 'result.json'
        
        if not result_json.exists():
            self.logger.error(f"  No se encontro result.json en {self.crisprfinder_dir}")
            self.logger.error(f"  Archivos en directorio:")
            for f in self.crisprfinder_dir.iterdir():
                self.logger.error(f"    - {f.name}")
            return None
        
        self.logger.info(f"\nParseando result.json...")
        self.logger.info(f"  Ruta: {result_json}")
        
        try:
            with open(result_json, 'r') as f:
                data = json.load(f)
            
            self.logger.info(f"  JSON cargado exitosamente")
            
            # Verificar estructura
            num_sequences = len(data.get('Sequences', {}))
            self.logger.info(f"  Secuencias en JSON: {num_sequences}")
            
            return data
            
        except json.JSONDecodeError as e:
            self.logger.error(f"  Error parseando JSON: {e}")
            return None
        except Exception as e:
            self.logger.error(f"  Error inesperado: {e}")
            return None
    
    def convert_coordinates(self, region_id: str, position_in_region: int) -> Tuple[str, str, int]:
        """
        Convierte coordenadas de región a coordenadas absolutas en contig
        
        Args:
            region_id: ID de la región
            position_in_region: Posición en la región extraída (1-based)
            
        Returns:
            Tupla (assembly_id, contig_id, position_in_contig)
        """
        # Buscar región en la tabla
        region = self.regions_df[self.regions_df['region_id'] == region_id]
        
        if region.empty:
            self.logger.warning(f"  Región {region_id} no encontrada en tabla")
            return None, None, None
        
        region = region.iloc[0]
        
        # Convertir coordenadas
        # position_in_region es 1-based (inicio de secuencia = 1)
        # region_start también es 1-based (coordenadas genómicas)
        position_in_contig = region['region_start'] + position_in_region - 1
        
        return region['assembly_id'], region['contig_id'], position_in_contig
    
    def extract_repeats_and_spacers(self, result_data: Dict) -> Tuple[List[Dict], List[Dict]]:
        """
        Extrae información de repetidores y espaciadores con metadata extendida
        
        Args:
            result_data: Datos parseados de result.json
            
        Returns:
            Tupla (lista de DRs, lista de espaciadores)
        """
        self.logger.info("\nExtrayendo repetidores y espaciadores...")
        
        all_repeats = []
        all_spacers = []
        
        repeat_counter = 0
        spacer_counter = 0
        array_global_counter = 0
        
        # Iterar sobre secuencias (regiones)
        sequences = result_data.get('Sequences', [])
        self.logger.info(f"  Procesando {len(sequences)} secuencias...")
        
        # CAMBIO AQUI: sequences es una lista, no un diccionario
        for seq_idx, seq_data in enumerate(sequences, 1):
            if seq_idx % 100 == 0:
                self.logger.info(f"    Progreso: {seq_idx}/{len(sequences)}")
            
            # Extraer seq_name del campo 'Id'
            seq_name = seq_data.get('Id', f'unknown_{seq_idx}')
            
            # El seq_name es el region_id (ej: reg_000001)
            # Necesitamos extraer assembly_id y contig_id de regions_table
            region_id = seq_name
            
            # Buscar en regions_table
            region_info = self.regions_df[self.regions_df['region_id'] == region_id]
            
            if region_info.empty:
                self.logger.warning(f"  Region {region_id} no encontrada en tabla")
                continue
            
            region_info = region_info.iloc[0]
            assembly_id = region_info['assembly_id']
            contig_id = region_info['contig_id']
            
            # Obtener metadata (organism, subtype)
            metadata = self.get_metadata(assembly_id, contig_id)
            organism = metadata['organism']
            system_subtype = metadata['system_subtype']
            
            # Iterar sobre CRISPRs detectados en esta región
            crispr_arrays = seq_data.get('Crisprs', [])
            
            for array_idx, crispr in enumerate(crispr_arrays, 1):
                array_global_counter += 1
                self.stats['total_arrays_detected'] += 1
                
                # Actualizar conteo por subtipo
                if system_subtype not in self.stats['arrays_by_subtype']:
                    self.stats['arrays_by_subtype'][system_subtype] = 0
                self.stats['arrays_by_subtype'][system_subtype] += 1
                
                # ID único del arreglo
                array_id = f"{assembly_id}_{contig_id}_array_{array_global_counter:06d}"
                
                # Coordenadas del arreglo en la región
                array_start_region = crispr.get('Start', 0)
                array_end_region = crispr.get('End', 0)
                
                # Convertir a coordenadas absolutas en contig
                _, _, array_start_contig = self.convert_coordinates(
                    region_id, array_start_region
                )
                _, _, array_end_contig = self.convert_coordinates(
                    region_id, array_end_region
                )
                
                # Strand
                strand = crispr.get('Potential_Orientation', 'ND')
                if strand == 'ND':
                    strand = '+'
                
                # Procesar regiones del CRISPR (DRs y espaciadores)
                regions = crispr.get('Regions', [])
                
                dr_num = 0
                spacer_num = 0
                
                for region in regions:
                    region_type = region.get('Type', '')
                    sequence = region.get('Sequence', '')
                    region_start = region.get('Start', 0)
                    region_end = region.get('End', 0)
                    
                    # Convertir a coordenadas absolutas
                    _, _, pos_start_contig = self.convert_coordinates(
                        region_id, region_start
                    )
                    _, _, pos_end_contig = self.convert_coordinates(
                        region_id, region_end
                    )
                    
                    if region_type == 'DR':
                        # Repetidor directo
                        dr_num += 1
                        repeat_counter += 1
                        
                        repeat = {
                            'repeat_id': f"DR_{repeat_counter:07d}",
                            'assembly_id': assembly_id,
                            'contig_id': contig_id,
                            'array_id': array_id,
                            'array_num': array_global_counter,
                            'repeat_num': dr_num,
                            'start': pos_start_contig,
                            'end': pos_end_contig,
                            'length': len(sequence),
                            'sequence': sequence,
                            'strand': strand,
                            'organism': organism,
                            'system_subtype': system_subtype
                        }
                        
                        all_repeats.append(repeat)
                        self.stats['total_repeats'] += 1
                        self.stats['repeat_lengths'].append(len(sequence))
                    
                    elif region_type == 'Spacer':
                        # Espaciador
                        spacer_num += 1
                        spacer_counter += 1
                        
                        spacer = {
                            'spacer_id': f"SP_{spacer_counter:07d}",
                            'assembly_id': assembly_id,
                            'contig_id': contig_id,
                            'array_id': array_id,
                            'array_num': array_global_counter,
                            'spacer_num': spacer_num,
                            'start': pos_start_contig,
                            'end': pos_end_contig,
                            'length': len(sequence),
                            'sequence': sequence,
                            'strand': strand,
                            'organism': organism,
                            'system_subtype': system_subtype
                        }
                        
                        all_spacers.append(spacer)
                        self.stats['total_spacers'] += 1
                        self.stats['spacer_lengths'].append(len(sequence))
        
        self.logger.info(f"\n  Repetidores extraidos: {len(all_repeats):,}")
        self.logger.info(f"  Espaciadores extraidos: {len(all_spacers):,}")
        
        return all_repeats, all_spacers    


    def save_repeats_csv(self, repeats: List[Dict], output_file: str):
        """Guarda CSV de repetidores con anotaciones extendidas"""
        self.logger.info(f"\nGuardando repetidores en: {output_file}")
        
        fieldnames = [
            'repeat_id',
            'assembly_id',
            'contig_id',
            'array_id',
            'array_num',
            'repeat_num',
            'start',
            'end',
            'length',
            'sequence',
            'strand',
            'organism',
            'system_subtype'
        ]
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(repeats)
        
        self.logger.info(f"  CSV guardado: {len(repeats):,} repetidores")
    
    def save_spacers_csv(self, spacers: List[Dict], output_file: str):
        """Guarda CSV de espaciadores con anotaciones extendidas"""
        self.logger.info(f"\nGuardando espaciadores en: {output_file}")
        
        fieldnames = [
            'spacer_id',
            'assembly_id',
            'contig_id',
            'array_id',
            'array_num',
            'spacer_num',
            'start',
            'end',
            'length',
            'sequence',
            'strand',
            'organism',
            'system_subtype'
        ]
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(spacers)
        
        self.logger.info(f"  CSV guardado: {len(spacers):,} espaciadores")
    
    def save_summary(self, output_file: str):
        """Guarda resumen de extraccion"""
        self.logger.info(f"\nGuardando resumen en: {output_file}")
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("RESUMEN DE EXTRACCION DE REPETIDORES Y ESPACIADORES CRISPR\n")
            f.write("="*70 + "\n\n")
            
            f.write("REGIONES PROCESADAS:\n")
            f.write(f"  Total de regiones analizadas: {self.stats['total_regions']:,}\n\n")
            
            f.write("ARREGLOS CRISPR:\n")
            f.write(f"  Arreglos detectados por CRISPRCasFinder: {self.stats['total_arrays_detected']:,}\n\n")
            
            f.write("REPETIDORES DIRECTOS (DRs):\n")
            f.write(f"  Total de DRs extraídos: {self.stats['total_repeats']:,}\n")
            if self.stats['repeat_lengths']:
                f.write(f"  Longitud promedio: {sum(self.stats['repeat_lengths'])/len(self.stats['repeat_lengths']):.1f} bp\n")
                f.write(f"  Longitud minima: {min(self.stats['repeat_lengths'])} bp\n")
                f.write(f"  Longitud maxima: {max(self.stats['repeat_lengths'])} bp\n\n")
            
            f.write("ESPACIADORES:\n")
            f.write(f"  Total de espaciadores extraídos: {self.stats['total_spacers']:,}\n")
            if self.stats['spacer_lengths']:
                f.write(f"  Longitud promedio: {sum(self.stats['spacer_lengths'])/len(self.stats['spacer_lengths']):.1f} bp\n")
                f.write(f"  Longitud minima: {min(self.stats['spacer_lengths'])} bp\n")
                f.write(f"  Longitud maxima: {max(self.stats['spacer_lengths'])} bp\n\n")
            
            f.write("DISTRIBUCION POR SUBTIPO (Top 15):\n")
            sorted_subtypes = sorted(
                self.stats['arrays_by_subtype'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            for subtype, count in sorted_subtypes[:15]:
                f.write(f"  {subtype}: {count:,} arreglos\n")
            
            f.write("\nARCHIVOS GENERADOS:\n")
            f.write(f"  - crispr_repeats_annotated.csv ({self.stats['total_repeats']:,} DRs)\n")
            f.write(f"  - crispr_spacers_annotated.csv ({self.stats['total_spacers']:,} espaciadores)\n")
        
        self.logger.info("  Resumen guardado")
    
    def run(self):
        """Ejecuta el pipeline completo de parsing"""
        try:
            # Paso 1: Parsear result.json
            result_data = self.parse_result_json()
            if result_data is None:
                return False
            
            # Paso 2: Extraer repetidores y espaciadores
            repeats, spacers = self.extract_repeats_and_spacers(result_data)
            
            if not repeats and not spacers:
                self.logger.warning("\nNo se encontraron repetidores ni espaciadores")
                self.logger.warning("  Verifica que CRISPRCasFinder detecto arreglos CRISPR")
                return False
            
            # Paso 3: Guardar CSVs
            repeats_file = self.output_dir / 'crispr_repeats_annotated.csv'
            spacers_file = self.output_dir / 'crispr_spacers_annotated.csv'
            
            self.save_repeats_csv(repeats, repeats_file)
            self.save_spacers_csv(spacers, spacers_file)
            
            # Paso 4: Guardar resumen
            summary_file = self.output_dir / 'extraction_summary.txt'
            self.save_summary(summary_file)
            
            self.logger.info(f"\n{'='*70}")
            self.logger.info("PROCESO COMPLETADO EXITOSAMENTE")
            self.logger.info(f"{'='*70}\n")
            
            return True
        
        except Exception as e:
            self.logger.error(f"\nERROR CRITICO: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Funcion principal"""
    parser = argparse.ArgumentParser(
        description='Parsear resultados de CRISPRCasFinder y generar anotaciones'
    )
    
    parser.add_argument(
        '--input-fasta',
        required=True,
        help='Archivo FASTA con regiones extraidas'
    )
    
    parser.add_argument(
        '--regions-table',
        required=True,
        help='Archivo CSV con tabla de regiones'
    )
    
    parser.add_argument(
        '--original-arrays',
        required=True,
        help='CSV original con arreglos CRISPR (para metadata: organism, subtype)'
    )
    
    parser.add_argument(
        '--crisprfinder-dir',
        required=True,
        help='Directorio con resultados de CRISPRCasFinder (debe contener result.json)'
    )
    
    parser.add_argument(
        '--output-dir',
        required=True,
        help='Directorio para CSVs finales'
    )
    
    parser.add_argument(
        '--log-dir',
        required=True,
        help='Directorio para logs'
    )
    
    args = parser.parse_args()
    
    # Crear y ejecutar parser
    parser_obj = CRISPRFinderParser(
        input_fasta=args.input_fasta,
        regions_table=args.regions_table,
        original_arrays_csv=args.original_arrays,
        crisprfinder_dir=args.crisprfinder_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir
    )
    
    success = parser_obj.run()
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
