"""Utilidades compartilhadas entre os scripts de curadoria."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR      = PROJECT_ROOT / "data" / "raw" / "WEED6C-original"
INTERIM_DIR  = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIGS_DIR  = PROJECT_ROOT / "configs"
RESULTS_DIR  = PROJECT_ROOT / "results"

# Mapeamento ORIGINAL (com erros taxonomicos do dataset):
#   0 Cardamine_bonariensis
#   1 Digitaria_insularis
#   2 Cocos_nucifera          <- erro obvio, descartar
#   3 Dysphania_ambrosioides
#   4 Glycine_max              <- erro de rotulacao, e Zea_mays (milho)
#   5 Sorghum_halepense
ORIGINAL_CLASSES = [
    "Cardamine_bonariensis",
    "Digitaria_insularis",
    "Cocos_nucifera",
    "Dysphania_ambrosioides",
    "Glycine_max",
    "Sorghum_halepense",
]

# Mapeamento binario crop/weed:
#   crop (0) = milho (Zea_mays, erroneamente chamado de Glycine_max)
#   weed (1) = 4 daninhas
#   descartar Cocos_nucifera (classe original 2)
CLASS_MAPPING = {
    0: 1,   # Cardamine_bonariensis      -> weed
    1: 1,   # Digitaria_insularis        -> weed
    2: None,# Cocos_nucifera             -> DESCARTAR
    3: 1,   # Dysphania_ambrosioides     -> weed
    4: 0,   # Glycine_max (= Zea_mays)   -> crop
    5: 1,   # Sorghum_halepense          -> weed
}

BINARY_CLASSES = ["crop", "weed"]


def parse_annotations(anno_file: Path):
    """Parse _annotations.txt do Roboflow.
    Retorna dict {filename: [(x1,y1,x2,y2,class_id), ...]}."""
    data = {}
    with open(anno_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ")
            img = parts[0]
            boxes = []
            for b in parts[1:]:
                coords = b.split(",")
                if len(coords) != 5:
                    continue
                x1, y1, x2, y2, c = map(int, coords)
                boxes.append((x1, y1, x2, y2, c))
            data[img] = boxes
    return data
