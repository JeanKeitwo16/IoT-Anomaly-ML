# -*- coding: utf-8 -*-
"""
Avaliação de Modelo Supervisionado (Random Forest) em Tráfego IoT.
Gera métricas de classificação (Acurácia, Precision, Recall, F1) e salva em TXT/CSV.

Diferencial: Este modelo não utiliza normalização (StandardScaler) devido 
à natureza baseada em árvores do algoritmo.

Autor: Jean Carlo
Projeto: TCC - Segurança e Auditoria de Sistemas
Data: Dezembro 2025
"""

import os
import joblib
import warnings
import numpy as np
import pandas as pd
from typing import Any, Tuple
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score,
    f1_score, 
    classification_report
)

# Ignorar avisos irrelevantes
warnings.filterwarnings('ignore')

# --- CONFIGURAÇÃO GLOBAL ---

# Features exatas usadas no treinamento
FEATURES_MODELO = [
    'Header_Length', 'Protocol Type', 'Time_To_Live', 'Rate', 'fin_flag_number', 
    'syn_flag_number', 'rst_flag_number', 'psh_flag_number', 'ack_flag_number', 
    'ece_flag_number', 'cwr_flag_number', 'ack_count', 'syn_count', 'fin_count', 
    'rst_count', 'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 
    'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC', 'Tot sum', 
    'Min', 'Max', 'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
]

CONFIG = {
    'MODEL_PATH': 'random_forest_model_STRATIFIED.joblib', # Nome atualizado conforme script de treino
    'OUTPUT_DIR': 'resultados_rf',
    'ALGO_NAME': 'Random Forest',
    # Arquivos para teste
    'INPUT_FILES': [
        r'D:\TCC\TCC Codes\Dados para teste\dados_rotulados_intelbras_camera.csv',
    ],
    # Mapeamento: 0 = Benigno, 1 = Anomalia
    'MAP_LABELS': {0: 'BENIGN', 1: 'Anomalia'},
    'CLASSE_POSITIVA': 'Anomalia'
}

def carregar_modelo() -> Any:
    """Carrega apenas o modelo (RF não requer scaler)."""
    try:
        model = joblib.load(CONFIG['MODEL_PATH'])
        print(f"--- Modelo {CONFIG['ALGO_NAME']} carregado ---")
        return model
    except FileNotFoundError as e:
        print(f"ERRO CRÍTICO: Modelo não encontrado: {e}")
        exit()

def carregar_dados(caminho_arquivo: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Lê o CSV, valida colunas e separa X e y."""
    try:
        df = pd.read_csv(caminho_arquivo)
    except Exception as e:
        raise IOError(f"Falha ao ler CSV: {e}")

    # Validação de colunas
    if 'Label' not in df.columns:
        raise ValueError("Coluna 'Label' não encontrada.")
    
    colunas_faltantes = [col for col in FEATURES_MODELO if col not in df.columns]
    if colunas_faltantes:
        raise ValueError(f"Colunas ausentes no CSV: {colunas_faltantes}")

    y_true = df['Label']
    # Tratamento de nulos/infinitos
    X = df[FEATURES_MODELO].replace([np.inf, -np.inf], np.nan).fillna(0)
    
    return df, X, y_true

def salvar_relatorios(pasta_saida: str, nome_disp: str, y_true: pd.Series, y_pred: pd.Series, df_completo: pd.DataFrame):
    """Gera e salva relatórios TXT e CSV."""
    
    # Define classe positiva dinamicamente para evitar erro se não houver anomalias no arquivo
    labels_unicos = y_true.unique()
    classe_pos = CONFIG['CLASSE_POSITIVA'] if CONFIG['CLASSE_POSITIVA'] in labels_unicos else labels_unicos[0]

    # Cálculo de Métricas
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
    print(f"   > Métricas salvas: {os.path.basename(caminho_txt)}")

    # 2. Salvar CSV
    caminho_csv = os.path.join(pasta_saida, f'resultados_{CONFIG["ALGO_NAME"]}_{nome_disp}.csv')
    df_completo['Previsao_Final'] = y_pred
    df_completo.to_csv(caminho_csv, index=False)
    print(f"   > CSV salvo: {os.path.basename(caminho_csv)}")

def processar_arquivo(arquivo_path: str, model: Any):
    """Executa o pipeline de teste para um único arquivo."""
    nome_dispositivo = os.path.basename(arquivo_path).replace('dados_rotulados_', '').replace('.csv', '')
    print(f"\n--- Processando: {nome_dispositivo} ---")

    pasta_saida = os.path.join(CONFIG['OUTPUT_DIR'], nome_dispositivo)
    os.makedirs(pasta_saida, exist_ok=True)

    try:
        # 1. Carregar
        df, X, y_true = carregar_dados(arquivo_path)
        print(f"   > Linhas: {len(df)}")

        # 2. Previsão (Direto, sem scaler)
        pred_ids = model.predict(X)

        # 3. Mapeamento
        y_pred_final = pd.Series(pred_ids).map(CONFIG['MAP_LABELS'])

        # 4. Relatórios
        salvar_relatorios(pasta_saida, nome_dispositivo, y_true, y_pred_final, df)

    except Exception as e:
        print(f"   ERRO em {nome_dispositivo}: {e}")

def main():
    if not CONFIG['INPUT_FILES']:
        print("Aviso: Nenhum arquivo listado em INPUT_FILES.")
        return

    model = carregar_modelo()

    for arquivo in CONFIG['INPUT_FILES']:
        if os.path.exists(arquivo):
            processar_arquivo(arquivo, model)
        else:
            print(f"\nArquivo não encontrado: {arquivo}")

    print("\n--- Avaliação Random Forest Finalizada ---")

if __name__ == "__main__":
    main()