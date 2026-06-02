# Experiment Log — YOLO11 Crop-Weed Benchmark

Projeto de TCC de Emanuel Castro Miranda e Mateus Lima (IFG), aceito no ICPA 2026 / ConBAP 2026.

---

## 2026-04-17 — FASE 0: Diagnostico do dataset

### Hardware detectado
- CPU: (Windows 11 Pro)
- GPU: NVIDIA GeForce RTX 3060 Ti, 8 GB VRAM, driver 595.79 / CUDA 13.2
- Python disponivel: 3.14.3 (system) e 3.12.10 (escolhido para o venv por compatibilidade com Ultralytics/PyTorch)

### Dataset WEED6C-Dataset - milho
- 1391 imagens .jpg, todas em resolucao uniforme 5472 x 3648 (imagem aerea de drone)
- 9967 bounding boxes no total, zero malformadas
- Formato de anotacao NAO padrao: arquivo unico `_annotations.txt` com linhas do tipo:
  `nome.jpg x1,y1,x2,y2,class_id x1,y1,x2,y2,class_id ...` (coordenadas absolutas em pixels, formato xyxy). Export tipico do Roboflow "Multi-Label Classification Format".
- 6 classes no `_classes.txt`:
  - 0 Cardamine_bonariensis  — 1541 bboxes
  - 1 Digitaria_insularis    — 1454 bboxes
  - 2 Cocos_nucifera         —  719 bboxes  ← erro obvio de rotulacao (coqueiro em campo de milho)
  - 3 Dysphania_ambrosioides — 2598 bboxes
  - 4 Glycine_max            — 3064 bboxes  ← erro taxonomico: visualmente e MILHO (Zea mays), nao soja
  - 5 Sorghum_halepense      —  591 bboxes

### Decisoes tomadas (com o usuario)
1. **Mapeamento binario crop/weed:**
   - `Glycine_max` (erro de rotulacao — na verdade Zea_mays, milho) -> crop (classe 0), 3064 bboxes
   - `Cardamine_bonariensis`, `Digitaria_insularis`, `Dysphania_ambrosioides`, `Sorghum_halepense` -> weed (classe 1), 6184 bboxes
   - `Cocos_nucifera` -> descartar (719 bboxes removidos)
   - Total final: ~9248 bboxes, proporcao ~33% crop / 67% weed
   - Justificativa: reanotar 1391 imagens consumiria 2–4 semanas sem ganho real, pois as caixas ja estao geometricamente corretas — apenas o rotulo taxonomico esta errado
2. **Treino local** na RTX 3060 Ti 8 GB — estimado 8–9 h para os 3 modelos
3. **Venv com Python 3.12.10** (Ultralytics 8.3.x compatibilidade)
4. **Nota para o paper:** o abstract do poster ICPA 2026 precisa ser corrigido para refletir que o dataset e de milho, nao "maize field dataset" vindo de WEED6C — esclarecer a origem e a etapa de curadoria manual que fizemos.

### Proximos passos (FASE 1)
- [x] Criar estrutura de pastas
- [x] Criar venv Python 3.12
- [x] Instalar dependencias (torch 2.5.1+cu124, ultralytics 8.3.40, gradio 5.6.0)
- [x] Validar torch+CUDA+ultralytics (GPU reconhecida, tensor na VRAM OK)

**Conflito resolvido:** gradio 5.6 x huggingface_hub 1.11 (HfFolder removido na 1.x).
Pinado `huggingface_hub>=0.26,<0.30` no requirements.

---

## 2026-04-17 — FASE 2: Curadoria data-centric

### Scripts criados em src/data_curation/
- `_common.py` — constantes e parser do formato Roboflow
- `01_inventory.py` — CSV com path/dimensoes/MD5/bboxes por classe
- `02_detect_issues.py` — bboxes invalidas + duplicatas MD5 + pHash
- `03_normalize_classes.py` — aplica CLASS_MAPPING (6->2) e descarta Cocos_nucifera
- `04_convert_to_yolo.py` — xyxy absoluto -> cx,cy,w,h normalizado
- `05_split.py` — split estratificado 70/15/15 com seed=42 + data.yaml

### Resultados do pipeline
Dataset chegou **extremamente limpo**:
- 0 bboxes fora da imagem
- 0 bboxes com area zero ou invertidas
- 0 duplicatas MD5
- 0 duplicatas pHash (threshold=5)
- 0 imagens sem anotacao

### Pos-normalizacao binaria (Cocos_nucifera descartado)
- 9248 bboxes totais (9967 - 719 Cocos_nucifera)
- crop (milho/Glycine_max renomeado): 3064 bboxes
- weed (4 daninhas): 6184 bboxes
- 85 imagens viraram background (so tinham Cocos_nucifera) — **MANTIDAS** como background images

### Split final
- Buckets: 85 bg / 1117 so weed / 77 so crop / 112 crop+weed
- Train: 971 (69.8%)
- Val  : 210 (15.1%)
- Test : 210 (15.1%)
- Labels efetivos: 912 train + 197 val + 197 test = 1306 (+ 85 bg imgs)

### Validacao Ultralytics
`check_det_dataset('configs/data.yaml')` ACEITOU o dataset. Pipeline de dados pronto para FASE 3 (treino).

---

## 2026-04-18 — FASE 3: Treinamento

### Bug corrigido durante smoke test
- Ultralytics 8.3.40 usa `np.trapz` que foi removido no numpy 2.4. Atualizado para `ultralytics==8.4.38`. Requirements atualizado com comentario.
- Ultralytics 8.4 por padrao baixa pesos do YOLO26 (modelo novo de 2026) ao chamar `.load()`, mesmo pedindo YOLO11. Removida a chamada `.load()` — usamos `YOLO(f"{m}.yaml")` puro para treino "from scratch" alinhado com o abstract do paper.

### Configuracao final do treino
- Arquitetura: YOLO11 (yaml direto, pesos randomizados — "from scratch")
- imgsz=640, epochs=150, patience=30, batch=auto, optimizer=SGD, lr0=0.01, cos_lr=True, seed=42
- Augmentations: default do Ultralytics (mosaic, hsv, flip horizontal/vertical)
- Hardware: RTX 3060 Ti 8GB, AutoBatch escolheu batch=14 (~5 GB VRAM usada)

### Smoke test
- yolo11n, 1 epoch: 64s total (21s treino + 3s val + ~40s overhead)
- Pipeline de dados e treino 100% validados

### Treino completo iniciado
- 2026-04-18 03:32 (start)
- train_all.py rodando em background (id `bglucreqp`)
- Ordem: yolo11n -> yolo11s -> yolo11m
- Estimativa total: ~7-9 horas

### Treino completo — concluido
- 2026-04-18 03:37 → 06:31 (2h54m total, antes da estimativa de ~9h)
- yolo11n: 0h34m57s — best mAP@50 (val) = 0.7828
- yolo11s: 0h39m50s — best mAP@50 (val) = 0.8035
- yolo11m: 1h39m24s — best mAP@50 (val) = 0.8040
- AutoBatch escolheu batch=14, ~5 GB VRAM
- Padrao classico de retornos decrescentes ja visivel no val: m nao supera s

---

## 2026-04-18 — FASE 4: Avaliacao + Benchmark

### evaluate.py
Rodou `model.val(split='test')` nos 3 modelos. Saida em `results/tables/evaluation_test.csv` + matrizes de confusao copiadas para `results/figures/`.

Test set mAP@50 (global):
- yolo11n: 0.7877
- yolo11s: 0.8054
- yolo11m: 0.8041

### benchmark_speed.py — bugs e fixes
1. `find_runs()` pegou `yolo11n_test_eval` em vez da run de treino.
   Fix: regex estrito `^yolo11[nsm]_\d{8}_\d{6}$` em `_common.py`.
2. Tempos inflados (129ms/imagem na GPU para yolo11n) por causa do `cv2.imread` de JPEGs 5472×3648 (~5MB) dentro do loop de medicao.
   Fix: pre-load das 220 imagens em RAM antes da medicao + uso do dict `results[0].speed` da Ultralytics que separa preprocess/inference/postprocess.
3. `cv2.imread` retornava `None` em todos os paths.
   Causa: em-dash (–) no diretorio raiz quebra OpenCV no Windows.
   Fix: `np.fromfile` + `cv2.imdecode`.

### Resultados finais (batch=1, imgsz=640, FP32)

| Modelo | Params | GFLOPs | Size | mAP@50 | FPS GPU | FPS CPU | VRAM |
|--------|-------:|-------:|-----:|-------:|--------:|--------:|-----:|
| n | 2.6M | 6.3 | 5.2 MB | 0.788 | 99.4 | 26.9 | 85 MB |
| s | 9.4M | 21.3 | 18.3 MB | 0.805 | 75.6 | 16.4 | 182 MB |
| m | 20.0M | 67.7 | 38.7 MB | 0.804 | 75.5 | 7.8 | 453 MB |

### generate_report.py
Consolidou tabelas + gerou 3 plots 300dpi + copiou curvas P/R/F1/PR do Ultralytics. Saida em `results/tables/benchmark_final.{csv,xlsx}` e `results/figures/`.

---

## 2026-04-18 — FASE 5: Demo Gradio

### src/demo/app.py
Gradio Blocks com 3 modelos carregados em paralelo, sliders de confidence e IoU NMS, 3 imagens anotadas lado-a-lado e tabela HTML comparativa (latencia, FPS, n_detections por classe).

### Bugs resolvidos
1. `ValueError: When localhost is not accessible` — probe interno do Gradio falha em alguns ambientes Windows. Fix: `share=True` + `server_name="0.0.0.0"`.
2. `TypeError: argument of type 'bool' is not iterable` em `gradio_client/utils.py` (esquemas booleanos JSON Schema crasham). Fix: monkey-patch em `get_type` e `_json_schema_to_python_type` no topo de `app.py`.
3. `gr.Dataframe` agravava o bug acima. Fix: substituido por `gr.HTML` com tabela CSS custom.

### Como subir
```
launch_demo.bat
```
URLs:
- Local: http://localhost:7860
- Publico: https://*.gradio.live (valido ~72h, gerado a cada launch)

---

## 2026-04-18 — FASE 6: Documentacao final

- README.md reescrito com tabela de resultados, mensagem central do paper, citacao bibtex
- .gitignore criado (data raw, weights, .venv, runs)
- EXPERIMENT_LOG.md fechado com este resumo

**Status final do TCC:** pipeline completo, resultados consolidados, demo no ar, prontos para escrever o paper/poster do ICPA 2026.
