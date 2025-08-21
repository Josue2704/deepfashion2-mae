# src/train.py
import argparse                    # Parseo de argumentos por CLI (--mode, --epochs, etc.)
import numpy as np                 # Promedios/operaciones numéricas fuera de TF
import tensorflow as tf            # TensorFlow/Keras: modelo, optimizador, tf.data
from dataset_df2 import load_df2_from_csv, load_df2_from_dir   # Loaders (con/sin bboxes)
from model import build_unet_autoencoder                        # U-Net autoencoder (definición)
from masks import make_block_mask_np  # Generador de máscaras en NumPy para el modo MAE

# ---------- Pérdida para RECON (sin máscara): L1 + SSIM ----------
def l1_ssim_loss(y_true, y_pred):
    l1   = tf.reduce_mean(tf.abs(y_true - y_pred))            # Error L1 promedio en todos los píxeles/canales
    ssim = tf.image.ssim(y_true, y_pred, max_val=1.0)         # Similitud estructural (1 = idéntico)
    return 0.85 * l1 + 0.15 * (1.0 - tf.reduce_mean(ssim))    # Mezcla: prioriza detalle + coherencia estructural

def main(
    mode="recon",                           # "recon": x->x (copiar) | "mae": xm->x (rellenar zonas)
    use_bbox=False,                         # Si True, usa CSV con bboxes; si False, carga por carpeta
    csv_train="data/df2_train.csv",         # Rutas CSV (cuando use_bbox=True)
    csv_val="data/df2_val.csv",
    root_train="data/deepfashion2/train",   # Rutas de carpetas (cuando use_bbox=False)
    root_val="data/deepfashion2/validation",
    img_size=128,                           # Tamaño de entrada (H=W)
    batch=64,                               # Tamaño de batch
    epochs=25,                              # Épocas de entrenamiento
    lr=1e-3,                                # Learning rate (Adam)
    mask_ratio=0.6,                         # Porcentaje de área a ocultar (MAE)
    alpha=3.0,                              # Peso extra en píxeles ocultos (MAE)
    latent_dim=64,                          # Dimensión del vector latente z
):
    AUT = tf.data.AUTOTUNE                  # Paralelismo automático en pipeline tf.data

    # ---------- Carga de datasets (una sola vez) ----------
    if use_bbox:
        # Carga desde CSV: decodifica, recorta por bbox, resize, normaliza; augment sólo en train
        ds_tr, shape = load_df2_from_csv(csv_train, img_size=(img_size, img_size),
                                         batch=batch, shuffle=True, augment=True)
        ds_va, _     = load_df2_from_csv(csv_val,   img_size=(img_size, img_size),
                                         batch=batch, shuffle=False, augment=False)
    else:
        # Carga desde directorio: square-center crop + resize; augment sólo en train
        ds_tr, shape = load_df2_from_dir(root_train, img_size=(img_size, img_size),
                                         batch=batch, shuffle=True, augment=True)
        ds_va, _     = load_df2_from_dir(root_val,   img_size=(img_size, img_size),
                                         batch=batch, shuffle=False, augment=False)

    H, W, C = shape                         # Forma de las imágenes (altura, ancho, canales)

    # ---------- Modelo ----------
    auto, enc = build_unet_autoencoder(shape, latent_dim=latent_dim)  # U-Net AE + encoder (z)
    opt = tf.keras.optimizers.Adam(lr)                                 # Optimizador

    if mode == "mae":
        # -------- MAE: (x) -> (xm, y=x, m) --------
        # add_mask transforma el dataset de imágenes x en (x_masked, x, mask)
        def add_mask(x):
            b = tf.shape(x)[0]                                         # Tamaño de batch dinámico
            # make_block_mask_np(B,H,W, ratio) -> (B,H,W,1) float32; se invoca vía numpy_function
            m = tf.numpy_function(
                lambda n: make_block_mask_np(int(n), H, W, ratio=mask_ratio),
                inp=[b],
                Tout=tf.float32,
            )
            m.set_shape((None, H, W, 1))                               # B desconocido, pero fija (H,W,1)
            xm = x * (1.0 - m)                                         # Aplica máscara (zonas ocultas a 0)
            return xm, x, m                                            # Input= xm; Target= x; Extra= m (para loss)

        ds_tr = ds_tr.map(add_mask, num_parallel_calls=AUT)            # Train: (xm,y,m)
        ds_va = ds_va.map(add_mask, num_parallel_calls=AUT)            # Val:   (xm,y,m)

        # -------- Loss: L1 ponderada en zona oculta + SSIM --------
        @tf.function
        def train_step(xm, y, m):
            with tf.GradientTape() as tape:
                yhat = auto(xm, training=True)                         # Predicción desde imagen enmascarada
                w = alpha * m + (1.0 - m)                              # Pesa más donde m==1 (oculto)
                masked_l1 = tf.reduce_mean(tf.abs(y - yhat) * w)       # L1 ponderada por w
                ssim_term = 1.0 - tf.reduce_mean(tf.image.ssim(y, yhat, max_val=1.0))  # 1-SSIM
                loss = 0.8 * masked_l1 + 0.2 * ssim_term               # Mezcla final
            grads = tape.gradient(loss, auto.trainable_variables)       # Gradientes
            opt.apply_gradients(zip(grads, auto.trainable_variables))   # Paso de optimización
            return loss

        @tf.function
        def val_step(xm, y, m):
            yhat = auto(xm, training=False)                            # Forward sin actualizar pesos
            w = alpha * m + (1.0 - m)
            masked_l1 = tf.reduce_mean(tf.abs(y - yhat) * w)
            ssim_term = 1.0 - tf.reduce_mean(tf.image.ssim(y, yhat, max_val=1.0))
            return 0.8 * masked_l1 + 0.2 * ssim_term                   # Devuelve val_loss

        # -------- Loop de entrenamiento sencillo con early stop --------
        best = 1e9                     # Mejor val_loss observado
        patience = 4                   # Paciencia de early stopping
        wait = 0
        for epoch in range(1, epochs + 1):
            tr_losses = []
            for batch_data in ds_tr:                                   # Recorre batches de train
                tr_losses.append(float(train_step(*batch_data)))       # (xm,y,m) -> loss
            va_losses = []
            for batch_data in ds_va:                                   # Recorre batches de val
                va_losses.append(float(val_step(*batch_data)))
            tr, va = np.mean(tr_losses), np.mean(va_losses)            # Promedios por época
            print(f"Epoch {epoch:02d} - loss {tr:.4f} - val_loss {va:.4f}")

            if va < best:                                              # Si mejora, guarda checkpoint MAE
                best = va
                wait = 0
                auto.save("artifacts/autoencoder_mae.keras")           # Checkpoint separado para MAE
            else:
                wait += 1
            if wait >= patience:                                       # Corta si no mejora varias épocas
                break

    else:
        # -------- RECON: (x) -> (x) con L1+SSIM --------
        ds_tr = ds_tr.map(lambda x: (x, x), num_parallel_calls=AUT)    # Input y target iguales
        ds_va = ds_va.map(lambda x: (x, x), num_parallel_calls=AUT)

        auto.compile(optimizer=opt, loss=l1_ssim_loss)                 # Compila con la loss definida arriba
        cb = [
            tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),   # Early stopping
            tf.keras.callbacks.ModelCheckpoint("artifacts/autoencoder.keras", save_best_only=True),  # Mejor modelo
        ]
        auto.fit(ds_tr, validation_data=ds_va, epochs=epochs, callbacks=cb)            # Entrenamiento supervisado-dummy

    # ---------- Guardar encoder (común a ambos modos) ----------
    enc.save("artifacts/encoder.keras")                                # Útil para embeddings/clustering
    print("✓ Modelos guardados en artifacts/")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()                                      # Definición de flags CLI
    ap.add_argument("--mode", choices=["recon", "mae"], default="recon")
    ap.add_argument("--use_bbox", action="store_true")
    ap.add_argument("--csv_train", default="data/df2_train.csv")
    ap.add_argument("--csv_val", default="data/df2_val.csv")
    ap.add_argument("--root_train", default="data/deepfashion2/train")
    ap.add_argument("--root_val", default="data/deepfashion2/validation")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mask_ratio", type=float, default=0.6)
    ap.add_argument("--alpha", type=float, default=3.0)
    ap.add_argument("--latent_dim", type=int, default=64)
    args = ap.parse_args()
    main(**vars(args))                                                  # Ejecuta con los argumentos parseados
