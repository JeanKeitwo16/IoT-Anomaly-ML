# -*- coding: utf-8 -*-
"""
Detecção de Anomalias em IoT - Random Forest (Estratificado 50/50).
Treinamento Supervisionado em Memória com Extração de Importância de Features.

Autor: Jean Carlo
Projeto: TCC - Segurança e Auditoria de Sistemas
Data: Dezembro 2025
"""

import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- LÓGICA DE DIRETÓRIOS ---
# Detecta onde este script está rodando (esperado: src/training/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Sobe dois níveis para chegar à raiz do projeto (src/training -> src -> Raiz)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
# Define a pasta onde modelos e artefatos serão salvos
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# --- CONFIGURAÇÃO GLOBAL ---
CONFIG = {
    # Insira o caminho da pasta onde estão seus CSVs 'Merged' do CIC IoT 2023
    'FOLDER_PATH': r"D:\TCC\Dataset\CIC_IoT_2023\MERGED_CSV",
    'BENIGN_LABEL': 'BENIGN',
    'TEST_SIZE': 0.3,
    'RANDOM_STATE': 42,
    # Nomes dos arquivos de saída (serão salvos em models/)
    'MODEL_NAME': 'random_forest_model_stratified.joblib',
    'IMPORTANCE_NAME': 'rf_feature_importance.csv',
    # Hiperparâmetros do Random Forest
    'RF_PARAMS': {
        'n_estimators': 100,
        'n_jobs': -1,         # Usa todos os núcleos da CPU
        'random_state': 42,
        'verbose': 1
    }
}

warnings.filterwarnings('ignore')

def load_and_balance_data(folder_path: str) -> pd.DataFrame:
    """
    Carrega arquivos CSV e aplica amostragem 50/50 (Benigno/Anomalia) por arquivo.
    Retorna um DataFrame único consolidado.
    """
    print("\n--- [1] Carregamento e Balanceamento (50/50) ---")
    
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Pasta de dados não encontrada: {folder_path}")

    all_files = glob.glob(os.path.join(folder_path, "Merged*.csv"))
    all_files.sort()

    if not all_files:
        raise FileNotFoundError(f"Nenhum arquivo 'Merged*.csv' encontrado em {folder_path}")

    df_list = []
    total_benign = 0
    total_anomaly = 0

    print(f"Processando {len(all_files)} arquivos...")

    for i, file in enumerate(all_files):
        try:
            # Leitura do arquivo
            df_temp = pd.read_csv(file)
            
            # Separação de Classes
            df_benign = df_temp[df_temp['Label'] == CONFIG['BENIGN_LABEL']]
            df_anomaly = df_temp[df_temp['Label'] != CONFIG['BENIGN_LABEL']]
            
            n_benign = len(df_benign)
            
            # Pula arquivo se não tiver tráfego benigno (impossível balancear 50/50)
            if n_benign == 0:
                continue

            # Undersampling da Anomalia para igualar ao Benigno
            if len(df_anomaly) >= n_benign:
                df_anomaly_sampled = df_anomaly.sample(n=n_benign, random_state=CONFIG['RANDOM_STATE'])
            else:
                df_anomaly_sampled = df_anomaly # Se tiver menos anomalia que benigno, pega tudo
            
            # Consolida o lote balanceado
            df_balanced = pd.concat([df_benign, df_anomaly_sampled])
            df_list.append(df_balanced)
            
            total_benign += len(df_benign)
            total_anomaly += len(df_anomaly_sampled)
            
            print(f"[{i+1}/{len(all_files)}] {os.path.basename(file)} -> +{len(df_balanced)} linhas", end='\r')
            
            # Limpeza de memória imediata
            del df_temp, df_benign, df_anomaly, df_anomaly_sampled, df_balanced

        except Exception as e:
            print(f"\nErro ao ler {os.path.basename(file)}: {e}")
            continue

    if not df_list:
        raise ValueError("Nenhum dado carregado. Verifique os rótulos ou o caminho.")

    print("\n\nConsolidando DataFrame final...")
    df_final = pd.concat(df_list, ignore_index=True)
    
    print(f"Total Carregado: {len(df_final)} linhas.")
    print(f"   - Benignos: {total_benign}")
    print(f"   - Anomalias: {total_anomaly}")
    
    return df_final

def preprocess_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Limpa nulos e separa X e y."""
    print("\n--- [2] Pré-processamento ---")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    if df.empty:
        raise ValueError("DataFrame vazio após limpeza de nulos.")

    y = df['Label'].apply(lambda x: 0 if x == CONFIG['BENIGN_LABEL'] else 1)
    X = df.drop('Label', axis=1).select_dtypes(include=np.number)
    
    print(f"Features Numéricas: {X.shape[1]}")
    return X, y

def save_feature_importance(model, feature_names):
    """Extrai e salva as features mais importantes para o modelo na pasta models."""
    print("\n--- [4.1] Salvando Feature Importance ---")
    
    if not hasattr(model, 'feature_importances_'):
        print("Aviso: Modelo não possui feature_importances_.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1] # Ordena decrescente

    # Cria DataFrame para salvar
    df_importance = pd.DataFrame({
        'Feature': feature_names[indices],
        'Importance': importances[indices]
    })
    
    # Caminho de saída
    path_importance = os.path.join(MODELS_DIR, CONFIG['IMPORTANCE_NAME'])
    
    try:
        df_importance.to_csv(path_importance, index=False)
        print(f"Arquivo CSV salvo em: {path_importance}")
        
        print("Top 5 Features Decisivas:")
        print(df_importance.head(5).to_string(index=False))
    except Exception as e:
        print(f"Erro ao salvar Feature Importance: {e}")

def main():
    print(f"=== INÍCIO ===")
    print(f"Diretório de saída: {MODELS_DIR}")

    # Garante que a pasta models existe
    os.makedirs(MODELS_DIR, exist_ok=True)

    try:
        # 1. Dados
        df_all = load_and_balance_data(CONFIG['FOLDER_PATH'])
        
        # 2. Preprocessamento
        X, y = preprocess_data(df_all)
        
        # Libera memória do DF bruto pois já temos X e y
        del df_all 

        # 3. Divisão Treino/Teste
        print(f"\n--- [3] Split Treino/Teste ({CONFIG['TEST_SIZE']*100}%) ---")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=CONFIG['TEST_SIZE'], 
            random_state=CONFIG['RANDOM_STATE'], 
            stratify=y
        )
        print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")

        # 4. Treinamento
        print("\n--- [4] Treinando Random Forest ---")
        rf_model = RandomForestClassifier(**CONFIG['RF_PARAMS'])
        rf_model.fit(X_train, y_train)

        # 4.1 Feature Importance
        save_feature_importance(rf_model, X_train.columns)

        # 5. Salvar Modelo
        path_model = os.path.join(MODELS_DIR, CONFIG['MODEL_NAME'])
        joblib.dump(rf_model, path_model)
        print(f"\nModelo .joblib salvo em: {path_model}")

        # 6. Avaliação Preliminar
        print("\n--- [5] Avaliação no Conjunto de Teste (Split) ---")
        y_pred = rf_model.predict(X_test)
        
        print(f"Acurácia: {accuracy_score(y_test, y_pred)*100:.2f}%")
        print("\nMatriz de Confusão:")
        print(confusion_matrix(y_test, y_pred))
        print("\nRelatório:")
        print(classification_report(y_test, y_pred, target_names=['BENIGN', 'ANOMALY']))

    except Exception as e:
        print(f"\nERRO CRÍTICO: {e}")
    
    print("\n=== FIM DO PROCESSO ===")

if __name__ == "__main__":
    main()