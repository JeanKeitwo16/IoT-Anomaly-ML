# -*- coding: utf-8 -*-
"""
Detecção de Anomalias em Ambientes IoT Domésticas Utilizando Aprendizado de Máquina.
Modelo: SVM Linear (SGDClassifier) - Treinamento Out-of-Core com Balanceamento Dinâmico.

Este script realiza o treinamento supervisionado utilizando descida de gradiente estocástico,
permitindo o processamento de grandes volumes de dados (batch learning) e ajuste
de pesos de classe por lote.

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
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# --- LÓGICA DE DIRETÓRIOS ---
# Detecta onde este script está rodando (esperado: src/training/)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Sobe dois níveis para chegar à raiz do projeto (src/training -> src -> Raiz)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
# Define a pasta de modelos
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# --- CONFIGURAÇÃO GLOBAL ---
CONFIG = {
    # Insira o caminho dos seus arquivos CSV aqui
    'FOLDER_PATH': r"D:\TCC\Dataset\CIC_IoT_2023\MERGED_CSV",
    'BENIGN_LABEL': 'BENIGN',
    'TEST_SIZE': 0.2,
    'RANDOM_STATE': 42,
    # Nomes dos arquivos de saída
    'MODEL_NAME': 'svm_sgd_model.joblib',
    'SCALER_NAME': 'svm_scaler.joblib',
    # Hiperparâmetros SVM
    'SVM_PARAMS': {
        'loss': 'hinge',        # SVM Linear
        'max_iter': 2000,
        'tol': 1e-4,
        'learning_rate': 'constant',
        'eta0': 0.01,
        'warm_start': True,     # Obrigatório para partial_fit
        'random_state': 42
    }
}

warnings.filterwarnings('ignore')

def get_files(folder_path: str) -> Tuple[List[str], List[str]]:
    """Busca arquivos CSV e divide em treino e teste."""
    print("\n--- [1] Mapeando Arquivos ---")
    
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Pasta de dados não encontrada: {folder_path}")

    all_files = glob.glob(os.path.join(folder_path, "Merged*.csv"))
    all_files.sort()

    if not all_files:
        raise FileNotFoundError(f"Nenhum arquivo 'Merged*.csv' encontrado em {folder_path}")

    train_files, test_files = train_test_split(
        all_files, 
        test_size=CONFIG['TEST_SIZE'], 
        random_state=CONFIG['RANDOM_STATE'], 
        shuffle=True
    )
    print(f"Total: {len(all_files)} | Treino: {len(train_files)} | Teste: {len(test_files)}")
    return train_files, test_files

def preprocess_batch(file_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Lê CSV, limpa dados e separa X e y (binário)."""
    try:
        df = pd.read_csv(file_path)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        if df.empty or 'Label' not in df.columns:
            return pd.DataFrame(), pd.Series()

        # Conversão Binária: Benigno=0, Anomalia=1
        y = df['Label'].apply(lambda x: 0 if x == CONFIG['BENIGN_LABEL'] else 1)
        X = df.drop('Label', axis=1).select_dtypes(include=np.number)

        return X, y
    except Exception as e:
        print(f"Erro na leitura de {os.path.basename(file_path)}: {e}")
        return pd.DataFrame(), pd.Series()

def train_model(files: List[str], model: SGDClassifier, scaler: StandardScaler):
    """Loop de treinamento incremental com balanceamento de classes."""
    print("\n--- [2] Iniciando Treinamento (SGD) ---")
    classes_unicas = np.array([0, 1]) # 0=Benigno, 1=Anomalia

    for i, file in enumerate(files):
        filename = os.path.basename(file)
        print(f"[{i+1}/{len(files)}] Treinando: {filename}...", end='\r')

        X_chunk, y_chunk = preprocess_batch(file)
        
        if X_chunk.empty:
            continue

        # 1. Normalização Incremental
        scaler.partial_fit(X_chunk)
        X_scaled = scaler.transform(X_chunk)

        # 2. Cálculo Dinâmico de Pesos (Class Weights)
        # Verifica se o lote tem ambas as classes para evitar erro no compute_class_weight
        labels_presentes = np.unique(y_chunk)
        
        if len(labels_presentes) > 1:
            class_weights = compute_class_weight(
                class_weight='balanced', 
                classes=classes_unicas, 
                y=y_chunk
            )
            # Atualiza o atributo class_weight do modelo dinamicamente
            weight_dict = {cls: w for cls, w in zip(classes_unicas, class_weights)}
            model.class_weight = weight_dict
        
        # 3. Fit Parcial
        model.partial_fit(X_scaled, y_chunk, classes=classes_unicas)

    print("\nTreinamento concluído.")

def evaluate_model(files: List[str], model: SGDClassifier, scaler: StandardScaler):
    """Avalia o modelo nos dados de teste."""
    print("\n--- [3] Iniciando Avaliação ---")
    all_y_true = []
    all_y_pred = []

    for i, file in enumerate(files):
        filename = os.path.basename(file)
        print(f"[{i+1}/{len(files)}] Avaliando: {filename}...", end='\r')

        X_chunk, y_chunk = preprocess_batch(file)
        
        if X_chunk.empty:
            continue

        X_scaled = scaler.transform(X_chunk)
        y_pred = model.predict(X_scaled)

        all_y_true.extend(y_chunk.tolist())
        all_y_pred.extend(y_pred.tolist())

    return all_y_true, all_y_pred

def save_artifacts(model, scaler):
    """Salva o modelo e scaler na pasta models/."""
    print(f"\n--- [4] Salvando Artefatos ---")
    
    # Garante que a pasta existe
    os.makedirs(MODELS_DIR, exist_ok=True)

    path_model = os.path.join(MODELS_DIR, CONFIG['MODEL_NAME'])
    path_scaler = os.path.join(MODELS_DIR, CONFIG['SCALER_NAME'])

    try:
        joblib.dump(model, path_model)
        joblib.dump(scaler, path_scaler)
        print(f"SUCESSO: Modelo salvo em: {path_model}")
        print(f"SUCESSO: Scaler salvo em: {path_scaler}")
    except Exception as e:
        print(f"Erro ao salvar arquivos: {e}")

# --- MAIN ---
def main():
    print(f"=== INÍCIO: {CONFIG['MODEL_NAME']} ===")
    print(f"Diretório de saída: {MODELS_DIR}")
    
    try:
        train_files, test_files = get_files(CONFIG['FOLDER_PATH'])
    except Exception as e:
        print(e)
        return

    # Inicialização
    scaler = StandardScaler()
    svm_model = SGDClassifier(**CONFIG['SVM_PARAMS'])

    # Execução
    train_model(train_files, svm_model, scaler)
    save_artifacts(svm_model, scaler)
    
    y_true, y_pred = evaluate_model(test_files, svm_model, scaler)

    if not y_true:
        print("Erro: Nenhum dado de teste processado.")
        return

    # Relatório
    print("\n\n=== RESULTADOS FINAIS (SVM Linear) ===")
    acc = accuracy_score(y_true, y_pred)
    print(f"Acurácia Geral: {acc * 100:.2f}%")
    print("\nMatriz de Confusão:")
    print(confusion_matrix(y_true, y_pred))
    print("\nRelatório de Classificação:")
    print(classification_report(y_true, y_pred, target_names=['BENIGN', 'ANOMALY']))
    
    print("=== FIM DO PROCESSO ===")

if __name__ == "__main__":
    main()