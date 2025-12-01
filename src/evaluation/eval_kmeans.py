# -*- coding: utf-8 -*-
"""
Avaliação de Modelo Não Supervisionado (K-Means) em Tráfego IoT.
Gera métricas de classificação (Acurácia, Precision, Recall, F1) e salva em TXT/CSV.

Autor: Jean Carlo
Projeto: TCC - Segurança e Auditoria de Sistemas
Data: Dezembro 2025
"""

import os
import joblib
import warnings
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score,
    f1_score, 
    classification_report
)

# Ignorar avisos de versões ou divisões por zero
warnings.filterwarnings('ignore')

# --- CONSTANTES E CONFIGURAÇÕES ---

# Lista de Features (Colunas) usadas no treinamento
FEATURES_MODELO = [
    'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number', 
    'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 
    'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 
    'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 
    'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 
    'Min', 'Max', 'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
]

CONFIG = {
    'MODEL_PATH': 'kmeans_model.joblib',
    'SCALER_PATH': 'kmeans_scaler.joblib',
    'OUTPUT_DIR': 'resultados_kmeans',
    'ALGO_NAME': 'K-Means',
    # Arquivos para teste (Substitua pelos caminhos reais ou relativos)
    'INPUT_FILES': [
        r'# Insira o caminho dos seus arquivos aqui',
    ],
    'MAP_LABELS_INICIAL': {1: 'BENIGN', 0: 'Anomalia'},
    'CLASSE_POSITIVA': 'Anomalia'
}

def carregar_modelo() -> Tuple[Any, Any]:
    """Carrega o modelo treinado e o scaler do disco."""
    try:
        model = joblib.load(CONFIG['MODEL_PATH'])
        scaler = joblib.load(CONFIG['SCALER_PATH'])
        print(f"--- Modelo {CONFIG['ALGO_NAME']} e Scaler carregados ---")
        return model, scaler
    except FileNotFoundError as e:
        print(f"ERRO CRÍTICO: Arquivos de modelo não encontrados: {e}")
        exit()

def carregar_dados(caminho_arquivo: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Lê o CSV, valida colunas e separa X (features) e y (labels)."""
    try:
        df = pd.read_csv(caminho_arquivo)
    except Exception as e:
        raise IOError(f"Falha ao ler CSV: {e}")

    if 'Label' not in df.columns:
        raise ValueError("Coluna 'Label' não encontrada no arquivo.")
    
    # Verifica se todas as colunas necessárias existem
    colunas_faltantes = [col for col in FEATURES_MODELO if col not in df.columns]
    if colunas_faltantes:
        raise ValueError(f"Colunas ausentes no CSV: {colunas_faltantes}")

    y_true = df['Label']
    X = df[FEATURES_MODELO].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return df, X, y_true

def ajustar_labels_kmeans(y_true: pd.Series, y_pred_inicial: pd.Series) -> pd.Series:
    """
    Heurística para K-Means: Se a acurácia for < 50%, assume-se que os clusters 
    estão invertidos (o que era Benigno virou Anomalia e vice-versa).
    """
    acc_inicial = accuracy_score(y_true, y_pred_inicial)
    
    if acc_inicial < 0.5:
        print(f"   > Acurácia invertida detectada ({acc_inicial:.2%}). Invertendo rótulos...")
        # Inverte: Onde é 'BENIGN' vira 'Anomalia', onde é 'Anomalia' vira 'BENIGN'
        return y_pred_inicial.apply(lambda x: 'Anomalia' if x == 'BENIGN' else 'BENIGN')
    
    return y_pred_inicial

def salvar_relatorios(pasta_saida: str, nome_disp: str, y_true: pd.Series, y_pred: pd.Series, df_completo: pd.DataFrame):
    """Calcula métricas e salva em TXT e CSV."""
    
    # Define classe positiva para cálculo
    labels_unicos = y_true.unique()
    classe_pos = CONFIG['CLASSE_POSITIVA'] if CONFIG['CLASSE_POSITIVA'] in labels_unicos else labels_unicos[0]

    # Cálculos
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=classe_pos, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=classe_pos, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=classe_pos, zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0)

    # 1. Salvar TXT
    caminho_txt = os.path.join(pasta_saida, f'metricas_{CONFIG["ALGO_NAME"]}_{nome_disp}.txt')
    with open(caminho_txt, 'w', encoding='utf-8') as f:
        f.write(f"Relatório de Avaliação - {CONFIG['ALGO_NAME']}\n")
        f.write(f"Dispositivo: {nome_disp}\n")
        f.write("="*40 + "\n\n")
        f.write(f"Acurácia:   {acc:.4f}\n")
        f.write(f"Classe Ref: {classe_pos}\n")
        f.write(f"Precision:  {prec:.4f}\n")
        f.write(f"Recall:     {rec:.4f}\n")
        f.write(f"F1-Score:   {f1:.4f}\n\n")
        f.write("--- Classification Report ---\n")
        f.write(report)
    
    print(f"   > Relatório TXT salvo: {os.path.basename(caminho_txt)}")

    # 2. Salvar CSV com previsões
    caminho_csv = os.path.join(pasta_saida, f'resultados_{CONFIG["ALGO_NAME"]}_{nome_disp}.csv')
    df_completo['Previsao_Final'] = y_pred
    df_completo.to_csv(caminho_csv, index=False)
    print(f"   > CSV de resultados salvo: {os.path.basename(caminho_csv)}")

def processar_arquivo(arquivo_path: str, model: Any, scaler: Any):
    """Fluxo principal de processamento para um único arquivo."""
    
    nome_dispositivo = os.path.basename(arquivo_path).replace('dados_rotulados_', '').replace('.csv', '')
    print(f"\n--- Processando: {nome_dispositivo} ---")

    # Criar pasta de saída específica
    pasta_saida = os.path.join(CONFIG['OUTPUT_DIR'], nome_dispositivo)
    os.makedirs(pasta_saida, exist_ok=True)

    try:
        # 1. Carga
        df, X, y_true = carregar_dados(arquivo_path)
        print(f"   > Linhas: {len(df)}")

        # 2. Previsão
        X_scaled = scaler.transform(X)
        pred_cluster_ids = model.predict(X_scaled)

        # 3. Mapeamento Inicial (ID Cluster -> String Label)
        y_pred_inicial = pd.Series(pred_cluster_ids).map(CONFIG['MAP_LABELS_INICIAL'])

        # 4. Ajuste Inteligente (Correção de inversão de clusters)
        y_pred_final = ajustar_labels_kmeans(y_true, y_pred_inicial)

        # 5. Relatórios
        salvar_relatorios(pasta_saida, nome_dispositivo, y_true, y_pred_final, df)

    except Exception as e:
        print(f"   ERRO ao processar {nome_dispositivo}: {e}")

def main():
    if not CONFIG['INPUT_FILES']:
        print("Aviso: Nenhum arquivo de entrada definido em CONFIG['INPUT_FILES'].")
        return

    model, scaler = carregar_modelo()

    for arquivo in CONFIG['INPUT_FILES']:
        if os.path.exists(arquivo):
            processar_arquivo(arquivo, model, scaler)
        else:
            print(f"\nArquivo não encontrado: {arquivo}")

    print("\n--- Processamento Finalizado ---")

if __name__ == "__main__":
    main()