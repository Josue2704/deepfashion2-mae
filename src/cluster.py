# src/cluster.py

import numpy as np, matplotlib.pyplot as plt, tensorflow as tf         # NumPy para arrays, Matplotlib para graficar, TF para cargar el encoder
from sklearn.cluster import KMeans                                     # K-means: clustering no supervisado
from sklearn.decomposition import PCA                                  # PCA: reducir de 64D a 2D para visualizar
from pathlib import Path                                               # Manejo de rutas multiplataforma
from dataset_df2 import load_df2_from_csv, load_df2_from_dir           # Loaders del dataset (con/sin bbox)
import argparse                                                        # Parseo de argumentos por consola

if __name__=="__main__":                                               # Punto de entrada del script
    ap = argparse.ArgumentParser()                                     # Definimos argumentos CLI
    ap.add_argument("--use_bbox", action="store_true")                 # Si se pasa, usa CSV con bboxes; si no, lee del directorio
    ap.add_argument("--csv",  default="data/df2_val.csv")              # Ruta al CSV (validación) cuando --use_bbox
    ap.add_argument("--root", default="data/deepfashion2/validation")  # Carpeta raíz de imágenes cuando NO hay CSV
    args = ap.parse_args()

    # Carga del dataset de validación, sin barajar (shuffle=False) para reproducibilidad.
    # batch=128 para eficiencia; el loader ya hace decode, recorte/resize y normaliza a [0,1].
    ds, _ = (load_df2_from_csv(args.csv,  batch=128, shuffle=False) if args.use_bbox
             else load_df2_from_dir(args.root, batch=128, shuffle=False))

    # Cargamos el ENCODER entrenado (parte izquierda del autoencoder). No necesitamos compilar.
    enc = tf.keras.models.load_model("artifacts/encoder.keras", compile=False)

    # Tomamos hasta 5000 imágenes del dataset (unbatch -> batch(5000)) para formar un lote grande.
    # Nota: si hay menos de 5000, tomará todas las disponibles.
    X = next(iter(ds.unbatch().batch(5000)))   # X: (N, H, W, C)

    # Proyección al espacio latente con el encoder. Z es típicamente de 64 dimensiones (latent_dim).
    Z = enc.predict(X, verbose=0)              # Z: (N, 64)

    # --------- Clustering no supervisado en el latente ----------
    km = KMeans(n_clusters=10, n_init=10, random_state=42).fit(Z)  # 10 grupos; n_init=10 para estabilidad

    # Reducimos Z de 64D a 2D con PCA SOLO para poder dibujarlo.
    Z2 = PCA(n_components=2, random_state=42).fit_transform(Z)     # Z2: (N, 2)

    # --------- Gráfico y guardado ----------
    plt.figure(figsize=(6,6))
    # Dibujamos cada punto en 2D coloreado por el cluster asignado
    plt.scatter(Z2[:,0], Z2[:,1], s=6, c=km.labels_, cmap="tab10")
    Path("outputs").mkdir(exist_ok=True)                           # Asegura que exista la carpeta de salida
    plt.title("K-means sobre latente (PCA a 2D)")
    plt.tight_layout()
    plt.savefig("outputs/latent_kmeans.png", dpi=150)              # Imagen final para el informe
    plt.close()
    print("✓ outputs/latent_kmeans.png")                            # Mensaje de éxito
