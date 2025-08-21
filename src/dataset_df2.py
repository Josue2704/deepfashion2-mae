# src/dataset_df2.py
import tensorflow as tf           # pipeline tf.data, lectura/decodificación y ops de imagen
import pandas as pd               # leer CSV con rutas y bboxes
from pathlib import Path          # manejo de rutas portable

# --- Decodifica un archivo JPG a tensor float32 en [0,1] ---
def _decode(path):
    img = tf.io.read_file(path)                          # lee bytes del archivo
    img = tf.image.decode_jpeg(img, channels=3)          # decodifica a tensor RGB (H,W,3)
    img = tf.image.convert_image_dtype(img, tf.float32)  # normaliza a [0,1]
    return img

# --- Aumentación leve para generalizar (solo en train) ---
def _augment(img):
    img = tf.image.random_flip_left_right(img)           # espejado horizontal aleatorio
    img = tf.image.random_brightness(img, 0.1)           # brillo ±0.1
    img = tf.image.random_contrast(img, 0.9, 1.1)        # contraste [0.9,1.1]
    return img

# --- Recorte centrado a cuadrado y resize (para datasets sin bbox) ---
def _center_square_resize(img, size=(128,128)):
    h, w = tf.shape(img)[0], tf.shape(img)[1]            # alto y ancho actuales
    s = tf.minimum(h, w)                                  # lado del recorte cuadrado
    img = tf.image.resize_with_crop_or_pad(img, s, s)     # recorta/“padea” al centro
    return tf.image.resize(img, size, method="area")      # reescala al tamaño objetivo

# --- Recorte por bounding box y resize (para datasets con bbox) ---
def _crop_bbox_resize(img, bbox, size=(128,128)):
    h = tf.shape(img)[0]; w = tf.shape(img)[1]            # alto y ancho
    x1,y1,x2,y2 = tf.unstack(tf.cast(bbox, tf.int32))     # bbox en enteros
    # límites seguros dentro de la imagen
    x1 = tf.clip_by_value(x1,0,w-1); x2 = tf.clip_by_value(x2,1,w)
    y1 = tf.clip_by_value(y1,0,h-1); y2 = tf.clip_by_value(y2,1,h)
    img = img[y1:y2, x1:x2, :]                             # recorte (H',W',3)
    return tf.image.resize(img, size, method="area")       # resize a (size)

# --- Loader usando CSV (rutas + bboxes). Devuelve (dataset, shape_de_imagen) ---
def load_df2_from_csv(csv_path, img_size=(128,128), batch=64, shuffle=True, augment=False):
    df = pd.read_csv(csv_path)                             # lee tabla con columnas image_path,x1,y1,x2,y2
    paths = df["image_path"].astype(str).tolist()          # lista de rutas
    bboxes = df[["x1","y1","x2","y2"]].values.astype("int32")  # array de bboxes

    ds = tf.data.Dataset.from_tensor_slices((paths, bboxes))   # dataset de tuplas (path,bbox)
    AUT = tf.data.AUTOTUNE

    def _map(path, bbox):
        img = _decode(path)                                 # decodifica
        img = _crop_bbox_resize(img, bbox, img_size)        # recorta por bbox y reescala
        return img                                          # produce imagen (H,W,3) en [0,1]

    ds = ds.map(_map, num_parallel_calls=AUT)               # mapea en paralelo → ahora ds es de imágenes
    if augment:
        ds = ds.map(lambda img: _augment(img), num_parallel_calls=AUT)  # augment solo si se pide
    if shuffle:
        ds = ds.shuffle(4096, reshuffle_each_iteration=True) # mezcla para romper correlaciones
    ds = ds.batch(batch).prefetch(AUT)                       # batching y prefetch para rendimiento

    sample = next(iter(ds.take(1)))                          # primer batch para inferir shape
    return ds, sample.shape[1:]                              # (dataset, (H,W,C))

# --- Loader leyendo directamente desde carpetas (sin CSV/bboxes) ---
def load_df2_from_dir(root="data/deepfashion2/train", img_size=(128,128), batch=64, shuffle=True, augment=False):
    paths = tf.io.gfile.glob(str(Path(root)/"image/*.jpg"))  # lista de archivos JPG
    ds = tf.data.Dataset.from_tensor_slices(paths)           # dataset de rutas
    AUT = tf.data.AUTOTUNE
    # decodifica, recorta centrado a cuadrado y reescala
    ds = ds.map(lambda p: _center_square_resize(_decode(p), img_size), num_parallel_calls=AUT)
    if augment:
        ds = ds.map(lambda img: _augment(img), num_parallel_calls=AUT)  # augment opcional
    if shuffle:
        ds = ds.shuffle(4096, reshuffle_each_iteration=True)            # mezcla
    ds = ds.batch(batch).prefetch(AUT)                                   # batching + prefetch
    sample = next(iter(ds.take(1)))                                      # primer batch
    return ds, sample.shape[1:]                                          # (dataset, (H,W,C))
