# src/index_df2.py
import json, csv, re                    # json: leer anotaciones; csv: escribir índice; re: regex para filtrar claves
from pathlib import Path                # Path: manejo de rutas multiplataforma (Windows/Linux/Mac)

def build_index(split_dir: Path, out_csv: Path, max_items: int|None=None, allow_cats: set|None=None):
    # split_dir: carpeta del split (train/validation) que debe tener subcarpetas 'annos' y 'image'
    # out_csv: ruta del CSV de salida
    # max_items: tope opcional de filas (para crear índices ligeros)
    # allow_cats: conjunto opcional de category_id permitidos (para filtrar categorías)

    annos = split_dir/"annos"; images = split_dir/"image"   # rutas a anotaciones .json y a imágenes .jpg
    assert annos.exists() and images.exists(), f"Estructura no válida: {split_dir}"  # sanity check

    rows, count = [], 0                                     # acumulador de filas y contador global
    for jf in sorted(annos.glob("*.json")):                 # recorremos todos los json de anotaciones
        data = json.loads(Path(jf).read_text(encoding="utf-8"))  # cargamos el json como dict
        img_path = images/(jf.stem + ".jpg")                # construimos la ruta a la imagen correspondiente
        if not img_path.exists(): continue                  # si falta la imagen, saltamos

        for k, v in data.items():                           # el json puede tener varias entradas: item1, item2, ...
            if not re.fullmatch(r"item\d+", k): continue    # nos quedamos solo con claves tipo 'item123'
            cat = int(v.get("category_id", -1))             # leemos category_id (-1 por defecto si no está)
            if allow_cats and cat not in allow_cats: continue  # filtrado opcional por categorías permitidas

            bbox = v.get("bounding_box", None)              # bounding box en forma [x1,y1,x2,y2]
            if not bbox or len(bbox)!=4: continue           # si no hay bbox o está mal, saltamos
            x1,y1,x2,y2 = bbox
            if x2<=x1 or y2<=y1: continue                   # descartamos cajas degeneradas/invertidas

            # guardamos: ruta absoluta/relativa a la imagen, bbox y la categoría
            rows.append([str(img_path), int(x1),int(y1),int(x2),int(y2), cat])
            count += 1
            if max_items and count>=max_items: break        # respetamos el tope si se definió
        if max_items and count>=max_items: break            # rompemos también el bucle exterior si ya llegamos

    out_csv.parent.mkdir(parents=True, exist_ok=True)       # aseguramos la carpeta de salida
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # cabecera del CSV + todas las filas recolectadas
        w.writerow(["image_path","x1","y1","x2","y2","category_id"])
        w.writerows(rows)

    print(f"✓ {out_csv} ({len(rows)} items)")               # log amigable al final

if __name__=="__main__":
    # Raíz del dataset DeepFashion2 con subcarpetas: data/deepfashion2/train/{annos,image} y validation/{...}
    root = Path("data/deepfashion2")

    # Generamos índices acotados (útiles para entrenamiento rápido en CPU)
    build_index(root/"train",      Path("data/df2_train.csv"), max_items=50000)
    build_index(root/"validation", Path("data/df2_val.csv"),   max_items=5000)
