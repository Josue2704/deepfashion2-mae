import numpy as np, matplotlib.pyplot as plt, tensorflow as tf   # NumPy p/arrays, Matplotlib p/graficar, TF p/cargar el modelo
from pathlib import Path                                         # Rutas multiplataforma
from dataset_df2 import load_df2_from_csv, load_df2_from_dir     # Loaders: con/sin bounding boxes
from masks import make_block_mask_np                             # Generador de máscaras por bloques (np)
import argparse                                                  # Argumentos por consola

def show_grid(auto, ds, ratio=0.6, n=10, out="outputs/grid.png"):
    x = next(iter(ds.unbatch().batch(n)))                        # Toma n imágenes (tensor o np) del dataset
    H,W,C = x.shape[1:]                                          # Dimensiones de la imagen (sin batch)
    m = make_block_mask_np(n, H,W, ratio)                        # Máscara (n,H,W,1) con ~ratio del área tapada
    xm = x.numpy().copy()                                        # A NumPy (copiamos por seguridad)
    xm *= (1.0 - m)                                              # Aplica máscara con broadcasting → zonas ocultas a 0 (negro)
    xr = auto.predict(xm, verbose=0)                             # Pide al modelo reconstruir desde imagen enmascarada
    fig, axs = plt.subplots(3, n, figsize=(2*n,6))               # Figura 3 filas × n columnas
    for i in range(n):
        axs[0,i].imshow(xm[i]); axs[0,i].axis("off")             # Fila 0: enmascarada
        axs[1,i].imshow(xr[i]); axs[1,i].axis("off")             # Fila 1: reconstrucción del modelo
        axs[2,i].imshow(x[i]);  axs[2,i].axis("off")             # Fila 2: original (redimensionada)
    axs[0,0].set_ylabel("Enmasc."); axs[1,0].set_ylabel("Recon."); axs[2,0].set_ylabel("Original")
    Path(out).parent.mkdir(parents=True, exist_ok=True)          # Crea carpeta de salida si no existe
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()   # Ajusta, guarda PNG y cierra
    print("✓", out)                                              # Log amigable

def heatmaps(auto, ds, ratio=0.6, k=10, out="outputs/heatmaps.png"):
    import numpy as np, matplotlib.pyplot as plt                  # Imports locales (no estrictamente necesarios)
    from pathlib import Path

    x = next(iter(ds.unbatch().batch(200))).numpy()              # Hasta 200 imágenes a NumPy: (B,H,W,C)
    B, H, W, C = x.shape

    m = make_block_mask_np(B, H, W, ratio)                       # Máscara (B,H,W,1)
    xm = x * (1.0 - m)                                           # Aplica máscara (broadcasting)

    xr = auto.predict(xm, verbose=0)                             # Reconstrucciones
    mse = np.mean((x - xr)**2, axis=(1,2,3))                     # Error MSE por imagen (promedio en pixeles y canales)
    worst = np.argsort(-mse)[:k]                                 # Índices de las k peores reconstrucciones

    fig, axs = plt.subplots(3, k, figsize=(2*k, 6))              # 3 filas × k columnas
    for i, idx in enumerate(worst):
        err = np.mean((x[idx] - xr[idx])**2, axis=-1)            # MSE por píxel (promedia canales) → heatmap 2D
        axs[0,i].imshow(xm[idx]); axs[0,i].axis("off")           # Enmascarada
        im = axs[1,i].imshow(err, cmap="inferno"); axs[1,i].axis("off")  # Heatmap de error
        axs[2,i].imshow(xr[idx]); axs[2,i].axis("off")           # Reconstruida

    Path(out).parent.mkdir(parents=True, exist_ok=True)          # Asegura carpeta
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()   # Guarda figura y cierra
    print("✓", out)                                              # Log

if __name__=="__main__":
    ap = argparse.ArgumentParser()                               # CLI
    ap.add_argument("--use_bbox", action="store_true")           # Si se pasa, usa CSV (recorte por bbox)
    ap.add_argument("--csv", default="data/df2_val.csv")         # CSV por defecto para validación
    ap.add_argument("--root", default="data/deepfashion2/validation")  # Carpeta si NO hay CSV
    ap.add_argument("--ratio", type=float, default=0.6)          # Porcentaje de área a ocultar
    args = ap.parse_args()

    # Carga dataset de validación, sin barajar (reproducible)
    ds, _ = (load_df2_from_csv(args.csv, batch=64, shuffle=False) if args.use_bbox
             else load_df2_from_dir(args.root, batch=64, shuffle=False))

    auto = tf.keras.models.load_model("artifacts/autoencoder.keras", compile=False)  # Carga modelo
    show_grid(auto, ds, ratio=args.ratio, out="outputs/grid.png")                    # Grilla de ejemplos
    heatmaps(auto, ds, ratio=args.ratio, k=10, out="outputs/heatmaps.png")           # Heatmaps top-k peores
