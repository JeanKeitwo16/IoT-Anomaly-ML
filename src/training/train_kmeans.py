# -*- coding: utf-8 -*-
"""
Detecção de Anomalias em Ambientes IoT Domésticas Utilizando Aprendizado de Máquina.
Modelo: K-Means (MiniBatchKMeans) - Treinamento Out-of-Core (em lotes).

Este script realiza o pré-processamento, treinamento e avaliação de um modelo
não supervisionado para classificar tráfego de rede como Benigno ou Anômalo
utilizando o dataset CIC IoT 2023.

Autor: Jean Carlo
Projeto: TCC - Segurança e Auditoria de Sistemas
Data: Dezembro 2025
"""

import os
import glob
import warnings
import joblib
import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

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
    'BATCH_SIZE': 1024,
    'N_CLUSTERS': 2,
    # Apenas os nomes dos arquivos (o caminho completo é gerado depois)
    'MODEL_NAME': 'kmeans_model.joblib',
    'SCALER_NAME': 'kmeans_scaler.joblib'
}

# Ignorar avisos irrelevantes durante o loop
warnings.filterwarnings('ignore')

def load_and_split_files(folder_path: str, test_size: float) -> Tuple[List[str], List[str]]:
    """
    Busca arquivos CSV e divide em conjuntos de treino e teste (lista de caminhos).
    """
    print("\n--- [1] Localizando Arquivos ---")
    
    # Verifica se a pasta de dados existe
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"A pasta de dados não existe: {folder_path}")

    all_files = glob.glob(os.path.join(folder_path, "Merged*.csv"))
    all_files.sort()

    if not all_files:
        raise FileNotFoundError(f"Nenhum arquivo 'Merged*.csv' encontrado em {folder_path}")

    train_files, test_files = train_test_split(
        all_files, test_size=test_size, random_state=CONFIG['RANDOM_STATE'], shuffle=True
    )
    
    print(f"Total encontrado: {len(all_files)} arquivos.")
    print(f"Treino: {len(train_files)} | Teste: {len(test_files)}")
    return train_files, test_files

def preprocess_chunk(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Limpeza básica: remove infinitos, NaNs e separa features do label.
    """
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    if 'Label' not in df.columns:
        return pd.DataFrame(), pd.Series()

    # Separa X (numérico) e y
    y = df['Label']
    X = df.drop('Label', axis=1).select_dtypes(include=np.number)
    
    return X, y

def train_model(files: List[str], model: MiniBatchKMeans, scaler: StandardScaler):
    """
    Treina o modelo e o scaler incrementalmente (partial_fit).
    """
    print("\n--- [2] Iniciando Treinamento (Out-of-Core) ---")
    
    for i, file in enumerate(files):
        filename = os.path.basename(file)
        print(f"[{i+1}/{len(files)}] Processando: {filename}...", end='\r')
        
        try:
            df_chunk = pd.read_csv(file)
            X_chunk, _ = preprocess_chunk(df_chunk)
            
            if X_chunk.empty:
                continue

            # 1. Atualizar Scaler e Transformar
            scaler.partial_fit(X_chunk)
            X_scaled = scaler.transform(X_chunk)
            
            # 2. Treinar Modelo (Não usa Labels - Não supervisionado)
            model.partial_fit(X_scaled)
            
        except Exception as e:
            print(f"\n   Erro no arquivo {filename}: {e}")
            continue
            
    print("\nTreinamento concluído.")

def evaluate_model(files: List[str], model: MiniBatchKMeans, scaler: StandardScaler):
    """
    Avalia o modelo nos arquivos de teste e coleta previsões e labels reais.
    """
    print("\n--- [3] Iniciando Avaliação ---")
    all_y_true = []
    all_y_pred_clusters = []

    for i, file in enumerate(files):
        filename = os.path.basename(file)
        print(f"[{i+1}/{len(files)}] Avaliando: {filename}...", end='\r')
        
        try:
            df_chunk = pd.read_csv(file)
            X_chunk, y_chunk = preprocess_chunk(df_chunk)
            
            if X_chunk.empty:
                continue

            # Converter label texto para binário (0=Benigno, 1=Anomalia)
            y_true_bin = y_chunk.apply(lambda x: 0 if x == CONFIG['BENIGN_LABEL'] else 1)
            
            X_scaled = scaler.transform(X_chunk)
            y_pred = model.predict(X_scaled)

            all_y_true.extend(y_true_bin.tolist())
            all_y_pred_clusters.extend(y_pred.tolist())
            
        except Exception as e:
            print(f"\n   Erro no arquivo {filename}: {e}")
            continue

    return all_y_true, all_y_pred_clusters

def map_clusters_to_labels(y_true: List[int], y_clusters: List[int]):
    """
    Heurística para K-Means: Determina qual cluster corresponde à anomalia.
    Compara a acurácia assumindo Cluster 0=Benigno vs Cluster 0=Anomalia.
    """
    print("\n\n--- [4] Mapeamento de Clusters ---")
    if len(y_true) == 0:
        return []

    cm = confusion_matrix(y_true, y_clusters)
    
    # Evita erro se a matriz de confusão não for 2x2 (caso falte uma classe no teste)
    if cm.shape != (2, 2):
        print("Aviso: Matriz de confusão incompleta. Usando mapeamento padrão.")
        return y_clusters

    # Opção A: Cluster 0 é Benigno (0), Cluster 1 é Anomalia (1)
    acc_normal = (cm[0, 0] + cm[1, 1]) / cm.sum()
    
    # Opção B: Cluster 0 é Anomalia (1), Cluster 1 é Benigno (0)
    acc_swapped = (cm[0, 1] + cm[1, 0]) / cm.sum()

    if acc_swapped > acc_normal:
        print("Mapeamento detectado: Cluster 0 = Anomalia, Cluster 1 = Benigno")
        # Inverte: 0 vira 1, 1 vira 0
        y_final = [1 - p for p in y_clusters]
    else:
        print("Mapeamento detectado: Cluster 0 = Benigno, Cluster 1 = Anomalia")
        y_final = y_clusters
        
    return y_final

def save_artifacts(model, scaler):
    """Salva o modelo e o scaler no diretório 'models/'."""
    print(f"\n--- [5] Salvando Modelos ---")
    
    # Garante que a pasta models existe
    if not os.path.exists(MODELS_DIR):
        print(f"Criando diretório: {MODELS_DIR}")
        os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Caminhos completos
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
    print(f"=== INÍCIO ===")
    print(f"Diretório de saída dos modelos: {MODELS_DIR}")
    
    # 1. Dados
    try:
        train_files, test_files = load_and_split_files(CONFIG['FOLDER_PATH'], CONFIG['TEST_SIZE'])
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Inicialização
    scaler = StandardScaler()
    kmeans = MiniBatchKMeans(
        n_clusters=CONFIG['N_CLUSTERS'],
        random_state=CONFIG['RANDOM_STATE'],
        batch_size=CONFIG['BATCH_SIZE'],
        n_init=10
    )

    # 3. Treino
    train_model(train_files, kmeans, scaler)
    
    # 4. Avaliação
    y_true, y_clusters = evaluate_model(test_files, kmeans, scaler)

    if not y_true:
        print("Erro: Nenhum dado de teste processado.")
    else:
        # 5. Relatório Final (com mapeamento)
        y_pred_final = map_clusters_to_labels(y_true, y_clusters)
        
        if y_pred_final:
            acc = accuracy_score(y_true, y_pred_final)
            print(f"\nAcurácia Final: {acc * 100:.2f}%")
            print("\nRelatório de Classificação:")
            print(classification_report(y_true, y_pred_final, target_names=['BENIGN', 'ANOMALY']))
    
    # 6. Salvar (Só salva se rodou tudo ok)
    save_artifacts(kmeans, scaler)
    
    print("=== FIM DO PROCESSO ===")

if __name__ == "__main__":
    main()