# Data-Centric Benchmarking of YOLO11 Variants for Crop–Weed Detection Under Edge-Oriented Constraints

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Ultralytics 8.4](https://img.shields.io/badge/Ultralytics-8.4.38-orange.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C.svg)](https://pytorch.org/)

Material suplementar do artigo submetido ao **17th International Conference on Precision Agriculture (ICPA) / 11th Brazilian Congress on Precision and Digital Agriculture (ConBAP) 2026** — Porto Alegre, Brasil.

**Autores:** Miranda C. E., Lima M., de Jesus R. T., Costa D. G.
**Afiliação:** Instituto Federal de Goiás (IFG) — Campus Jataí

---

## 📋 TL;DR

Foram treinadas as **três variantes de menor porte do YOLO11** (nano, small e medium) sob receita idêntica, do zero, para detecção binária crop–weed em ~1.4k imagens aéreas de drone em lavoura de milho. Mediu-se acurácia e custo computacional em CPU e em GPU.

**Achado central:** o YOLO11n recupera **97,8 %** do mAP@0,5 do YOLO11s (a melhor variante) operando **1,6 ×** mais rápido em CPU. Para deployment em sistemas embarcados de agricultura de precisão, o **nano é a única escolha viável**; variantes maiores não compensam o custo computacional adicional.

### Resultados resumidos

| Variante | Parâmetros | mAP@0,5 (test) | mAP@0,5:0,95 | FPS GPU | FPS CPU | VRAM (MB) |
|----------|-----------:|---------------:|-------------:|--------:|--------:|----------:|
| YOLO11n  | 2,58 M     | 0,788          | 0,419        | **99,4** | **26,9** | 85        |
| YOLO11s  | 9,41 M     | **0,805**      | **0,437**    | 75,6    | 16,4    | 182       |
| YOLO11m  | 20,03 M    | 0,804          | 0,431        | 75,5    | 7,8     | 453       |

Medições em batch = 1, imgsz = 640, FP32. Hardware: GPU NVIDIA RTX 3060 Ti 8 GB, CPU AMD Ryzen 5 7600.

Veja gráficos em `results/figures/` e tabelas completas em `results/tables/`.

---

## 📂 Estrutura do repositório

```
.
├── configs/
│   └── data.yaml                  # Configuração do dataset YOLO (ajustar path)
├── src/
│   ├── data_curation/             # Pipeline de curadoria data-centric (5 scripts)
│   │   ├── 01_inventory.py        # Inventário inicial das imagens e bboxes
│   │   ├── 02_detect_issues.py    # Detecta bboxes inválidas + duplicatas (MD5, pHash)
│   │   ├── 03_normalize_classes.py# Mapeia 6 classes originais para 2 (crop/weed)
│   │   ├── 04_convert_to_yolo.py  # Converte xyxy absoluto → formato YOLO normalizado
│   │   └── 05_split.py            # Split estratificado 70/15/15 (seed = 42)
│   ├── training/
│   │   ├── train.py               # Treina uma variante
│   │   └── train_all.py           # Orquestra treino das 3 variantes em sequência
│   ├── evaluation/
│   │   ├── evaluate.py            # Avaliação no conjunto de teste
│   │   ├── benchmark_speed.py     # Benchmark de FPS em CPU e GPU (batch = 1)
│   │   ├── generate_report.py     # Tabelas consolidadas + figuras 300 dpi
│   │   └── make_summary_table.py  # Tabela visual pronta para apresentação
│   └── demo/
│       └── app.py                 # Demo Gradio com as 3 variantes lado a lado
├── results/
│   ├── tables/                    # CSVs e XLSX com todas as métricas
│   └── figures/                   # PNGs 300 dpi (mAP, trade-offs, matrizes de confusão)
├── requirements.txt
├── launch_demo.bat                # Atalho Windows para subir a demo
├── EXPERIMENT_LOG.md              # Log detalhado de todas as fases do projeto
├── LICENSE                        # MIT
└── README.md                      # Este arquivo
```

> **Nota:** o dataset bruto (`data/`), os pesos treinados (`*.pt`) e os diretórios de run do Ultralytics (`experiments/`) **não estão versionados** neste repositório. Veja seções abaixo para reprodução.

---

## 🛠️ Setup

### Requisitos

- Python 3.12 (testado com 3.12.10)
- GPU NVIDIA com CUDA 12.4 (opcional, mas fortemente recomendado para treino)
- Sistema operacional: testado em Windows 11 Pro

### Instalação

```bash
git clone https://github.com/knglima/yolo11-crop-weed-benchmark.git
cd cd yolo11-crop-weed-benchmark

# Cria e ativa um virtualenv com Python 3.12
py -3.12 -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

### Download do dataset

O dataset utilizado (**WEED6C-Dataset**) é distribuído pelo grupo do Prof. Everton Castelão Tetila (UFGD) e **não é redistribuído neste repositório**.

1. Baixe o dataset original em:
   - Repositório oficial: https://github.com/EvertonTetila/WEED6C-Dataset
   - Download direto: http://evertontetila.ws.ufgd.edu.br/Datasets/WEED6C-Dataset.zip

2. Extraia para `data/raw/` na raiz do projeto.

3. Cite o paper original em qualquer uso acadêmico:
   > Tetila, E. C., Wirti, G., Higa, G. T. H., da Costa, A. B., Amorim, W. P., Pistori, H., et al. (2025). Deep learning models for detection and recognition of weed species in corn crop. *Crop Protection*, 195, 107237.

---

## 🚀 Pipeline completo de reprodução

### 1) Curadoria data-centric

```bash
python src/data_curation/01_inventory.py
python src/data_curation/02_detect_issues.py
python src/data_curation/03_normalize_classes.py
python src/data_curation/04_convert_to_yolo.py
python src/data_curation/05_split.py
```

Saída: `data/processed/` (estrutura YOLO com splits estratificados) e `configs/data.yaml` validado.

### 2) Treinamento das três variantes

```bash
python src/training/train_all.py
```

Roda sequencialmente YOLO11n → YOLO11s → YOLO11m com a receita idêntica descrita no artigo. Tempo total aproximado: **2 h 54 min** em RTX 3060 Ti.

Para treinar uma variante específica:

```bash
python src/training/train.py --model yolo11n
```

### 3) Avaliação e benchmark

```bash
python src/evaluation/evaluate.py            # mAP, P, R, F1 no test set
python src/evaluation/benchmark_speed.py     # FPS em CPU e GPU
python src/evaluation/generate_report.py     # Consolida CSVs e gera figuras
```

Saídas em `results/tables/` e `results/figures/`.

### 4) Demo interativo

```bash
launch_demo.bat                              # Windows
# python src/demo/app.py                     # Linux/macOS
```

Sobe servidor Gradio em `http://localhost:7860` com as três variantes carregadas em paralelo. Upload de imagem ou seleção de exemplo gera detecções lado a lado com FPS em tempo real.

---

## 📥 Pesos treinados

Os pesos `best.pt` das três variantes estão disponíveis na [Release v1.0.0](https://github.com/knglima/yolo11-crop-weed-benchmark/releases/tag/v1.0.0):

| Variante | mAP@0,5 | Tamanho | Download |
|----------|--------:|--------:|----------|
| YOLO11n | 0,788 | 5,2 MB  | [yolo11n_best.pt](https://github.com/knglima/yolo11-crop-weed-benchmark/releases/download/v1.0.0/yolo11n_best.pt) |
| YOLO11s | 0,805 | 18,3 MB | [yolo11s_best.pt](https://github.com/knglima/yolo11-crop-weed-benchmark/releases/download/v1.0.0/yolo11s_best.pt) |
| YOLO11m | 0,804 | 38,7 MB | [yolo11m_best.pt](https://github.com/knglima/yolo11-crop-weed-benchmark/releases/download/v1.0.0/yolo11m_best.pt) |

Uso rapido com Ultralytics:

```python
from ultralytics import YOLO
model = YOLO("yolo11n_best.pt")
results = model.predict("sua_imagem.jpg")
```

Caso prefira treinar do zero, todo o pipeline é determinístico (seed = 42) e reproduz os resultados em hardware com CUDA 12.4 + PyTorch 2.5.1.




## 📊 Receita de treino

| Hiperparâmetro            | Valor                                |
|---------------------------|--------------------------------------|
| Arquitetura               | YOLO11 (YAML puro, **from scratch**) |
| Resolução                 | 640 × 640                            |
| Épocas                    | 150 (early stopping patience = 30)   |
| Otimizador                | SGD, lr<sub>0</sub> = 0,01, cos_lr   |
| Batch                     | AutoBatch (≈ 14 na RTX 3060 Ti)      |
| Augmentations             | Default Ultralytics                  |
| AMP                       | Ativado                              |
| Seed                      | 42                                   |

Hiperparâmetros e tempos por variante: ver `EXPERIMENT_LOG.md`.


## 📖 Citação

Se este código for útil ao seu trabalho, por favor cite:

```bibtex
@misc{miranda2026yolo11,
  title  = {Data-Centric Benchmarking of {YOLO11} Variants for Crop--Weed Detection
            Under Edge-Oriented Constraints},
  author = {Miranda, C. E. and Lima, M. and de Jesus, R. T. and Costa, D. G.},
  year   = {2026},
  howpublished = {Proceedings of the 17th International Conference on Precision
                  Agriculture and 11th Brazilian Congress on Precision and Digital
                  Agriculture, Porto Alegre, Brazil},
  institution  = {Instituto Federal de Goi{\'a}s -- Campus Jata{\'i}}
}
```

Não esqueça de também citar o dataset original (Tetila et al. 2025) e o framework Ultralytics.

---

## 📜 Licença

Código deste repositório: **MIT** (veja [LICENSE](LICENSE)).

Dataset: não redistribuído aqui. Consulte os termos de uso no [repositório oficial do WEED6C](https://github.com/EvertonTetila/WEED6C-Dataset).

---
