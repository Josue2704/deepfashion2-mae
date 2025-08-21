import tensorflow as tf          # Usamos TF para la versión en gráfico de la loss (masked_mse)
import numpy as np               # NumPy para generar máscaras en CPU de forma sencilla

def make_block_mask_np(batch, H, W, ratio=0.6, min_sz=None, max_sz=None, seed=None):
    rng = np.random.default_rng(seed)                  # Generador aleatorio (OJO: semilla fija por defecto)
    if min_sz is None: min_sz = max(8, H//8)          # Tamaño mínimo de bloque (relativo a H)
    if max_sz is None: max_sz = max(16, H//3)         # Tamaño máximo de bloque (relativo a H)
    mask = np.zeros((batch, H, W, 1), dtype=np.float32)  # Máscara de salida (B,H,W,1) en [0,1]
    target = int(H*W*ratio)                           # Nº de píxeles a cubrir (aprox.) según ratio
    for i in range(batch):                            # Para cada imagen del batch
        filled = 0                                    # Píxeles cubiertos hasta ahora
        while filled < target:                        # Suma bloques hasta alcanzar el área objetivo
            h = int(rng.integers(min_sz, max_sz+1))   # Alto del bloque
            w = int(rng.integers(min_sz, max_sz+1))   # Ancho del bloque
            r = int(rng.integers(0, max(1, H-h+1)))   # Fila de inicio del bloque
            c = int(rng.integers(0, max(1, W-w+1)))   # Col de inicio del bloque
            mask[i, r:r+h, c:c+w, 0] = 1.0            # Marca el bloque como “oculto”
            filled = int(mask[i].sum())               # Actualiza píxeles cubiertos (≈ área en 1.0)
    return mask                                       # Devuelve (B,H,W,1)

@tf.function
def masked_mse(y_true, y_pred, mask, alpha=3.0):
    # Penaliza más en la zona oculta: peso = alpha donde mask==1, y 1.0 donde mask==0
    # Broadcasting: (B,H,W,1) * (B,H,W,C) aplica el peso a todos los canales.
    return tf.reduce_mean(tf.square(y_true - y_pred) * (alpha*mask + (1.0 - mask)))

