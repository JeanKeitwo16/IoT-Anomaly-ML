# Detecção de Anomalias em Ambientes IoT Utilizando Machine Learning

> **Projeto de Trabalho de Conclusão de Curso (TCC)** > **Curso:** [Analise e Desenvolvimento de Sistemas]  
> **Autor:** Jean Carlo

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Status](https://img.shields.io/badge/Status-Finalizado-green)

## 📄 Sobre o Projeto

Este projeto visa desenvolver e comparar modelos de Aprendizado de Máquina para a detecção de intrusões e anomalias em redes IoT domésticas. O estudo utiliza o dataset **CIC IoT 2023** para treinamento e um conjunto de dados reais, capturados de dispositivos reais, para validação em cenário prático.

Os algoritmos avaliados foram:
1.  **K-Means** (Não Supervisionado)
2.  **SVM - SGDClassifier** (Supervisionado Linear)
3.  **Random Forest** (Supervisionado Baseado em Árvores)

## 📂 Estrutura do Repositório

O projeto segue uma estrutura modular para facilitar a reprodutibilidade:

```text
.
├── data/                    # (Ignorado no Git) Armazena datasets brutos e processados
├── models/                  # (Ignorado no Git) Armazena os modelos .joblib treinados
├── src/
│   ├── data/                # Scripts de download e rotulagem
│   │   ├── download_dataset.py
│   │   └── label_data.py
│   ├── features/            # Extração de features (PCAP -> CSV)
│   │   └── pcap2csv/
│   ├── training/            # Scripts de treinamento dos modelos
│   │   ├── train_kmeans.py
│   │   ├── train_rf.py
│   │   └── train_svm.py
│   └── evaluation/          # Scripts de teste e geração de métricas
│       ├── eval_kmeans.py
│       ├── eval_rf.py
│       └── eval_svm.py
├── requirements.txt         # Dependências do projeto
└── README.md                # Documentação
````

## 🚀 Instalação e Configuração

1.  **Clone o repositório:**

    ```bash
    git clone [https://github.com/JeanKeitwo16/IoT-Anomaly-ML](https://github.com/JeanKeitwo16/IoT-Anomaly-ML)
    cd IoT-Anomaly-ML
    ```

2.  **Crie um ambiente virtual (Opcional, mas recomendado):**

    ```bash
    python -m venv venv
    # Windows:
    venv\Scripts\activate
    # Linux/Mac:
    source venv/bin/activate
    ```

3.  **Instale as dependências:**

    ```bash
    pip install -r requirements.txt
    ```

## 🛠️ Como Utilizar

### 1\. Obtenção dos Dados

O script abaixo baixa o dataset CIC IoT 2023 e organiza as pastas automaticamente.

```bash
python src/data/download_dataset.py
```

### 2\. Preparação do Gabarito (Ground Truth)

Para validar os modelos com dados reais (ex: Câmera Intelbras), utilize o script de rotulagem para consolidar seus arquivos CSV de ataques e tráfego benigno.

```bash
python src/data/label_data.py
```

### 3\. Treinamento dos Modelos

Execute os scripts de treinamento. Os modelos serão salvos na pasta `models/`.

```bash
python src/training/train_kmeans.py
python src/training/train_svm.py
python src/training/train_rf.py
```

### 4\. Avaliação e Métricas

Os scripts de avaliação geram relatórios (TXT e CSV) na pasta `resultados/`, contendo Acurácia, Precision, Recall e F1-Score.

```bash
python src/evaluation/eval_kmeans.py
python src/evaluation/eval_svm.py
python src/evaluation/eval_rf.py
```

## 📝 Tecnologias Utilizadas

  * **Python 3.10+**
  * **Pandas & NumPy:** Manipulação de dados massivos.
  * **Scikit-Learn:** Implementação dos algoritmos de ML.
  * **Joblib:** Persistência de modelos.
  * **Wireshark/CICFlowMeter:** Captura e extração de fluxos (pcap para csv).

## ✒️ Autor

**Jean Carlo** *Graduando em Analise e Desenvolvimento de Sistemas* [\[LinkedIn\]](https://www.linkedin.com/in/jeancarlonunesdasilva/) | [Entre em contato por E-mail](mailto:jeancarlonunessilva@gmail.com)

-----