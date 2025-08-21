# app/mae_app.py
import time                      # medir tiempo de inferencia
import numpy as np               # arrays y operaciones numéricas
import streamlit as st           # UI web ligera para la demo
from PIL import Image            # lectura y manejo de imágenes
import tensorflow as tf          # carga del modelo Keras/TensorFlow
from pathlib import Path         # rutas portables
import matplotlib.pyplot as plt  # gráficos (heatmap)
from streamlit_drawable_canvas import st_canvas  # componente para dibujar máscaras

# ------------------------- Carga de modelo -------------------------
BASE = Path(__file__).resolve().parents[1]                  # raíz del proyecto (un nivel arriba)
MODEL_PATH = BASE / "artifacts" / "autoencoder_mae.keras"   # checkpoint entrenado en modo MAE
if not MODEL_PATH.exists():
    st.error(f"No encuentro {MODEL_PATH}. Entrena con src/train.py --mode mae primero.")
    st.stop()                                               # corta la app si no hay modelo

auto = tf.keras.models.load_model(str(MODEL_PATH), compile=False)  # carga el modelo sin recompilar
H, W, C = auto.input_shape[1:]                                   # dimensiones esperadas (alto, ancho, canales)

st.title("Reconstrucción / Inpainting — DeepFashion2 (MAE)")      # título de la app
st.caption(f"Modelo: entrada {H}×{W}×{C}. Sube una imagen y elige cómo marcar la zona dañada.")  # ayuda

# ------------------------- Controles UI -------------------------
col1, col2 = st.columns([2, 1])        # layout: dos columnas (2/3 y 1/3)
with col1:
    mode = st.radio(                   # selector de modo de máscara
        "Modo de máscara",
        [
            "Aleatoria (bloques)",                 # máscara tipo bloques aleatorios (como entrenamiento MAE)
            "Detectar daño (auto)",                # detecta píxeles sospechosos por brillo
            "Subir máscara (PNG blanco = daño)",   # el usuario sube una máscara binaria
            "Dibujar (pincel)",                    # el usuario pinta directamente en un canvas
        ],
        horizontal=True,
    )
with col2:
    seed = st.number_input("Seed (solo Aleatoria)", min_value=0, value=42, step=1)  # semilla para bloques

save_out = st.checkbox("Guardar resultados en /outputs", value=False)                # toggle para exportar PNGs
up = st.file_uploader("Imagen JPG/PNG (dañada o limpia)", type=["jpg", "jpeg", "png"])  # input de imagen

# Controles específicos por modo
up_mask = None
if mode == "Aleatoria (bloques)":
    ratio = st.slider("Porcentaje oculto (bloques)", 0.1, 0.9, 0.6, 0.05)   # proporción de área a ocultar
elif mode == "Detectar daño (auto)":
    lo, hi = st.slider("Umbrales oscuro / claro", 0.0, 1.0, (0.05, 0.95), 0.01)  # rangos extremos de luminancia
    dil = st.slider("Dilatar máscara (px)", 0, 12, 3)                            # dilatación morfológica
elif mode == "Subir máscara (PNG blanco = daño)":
    up_mask = st.file_uploader("Máscara (blanco = zona a reconstruir)", type=["png", "jpg", "jpeg"], key="mask")
elif mode == "Dibujar (pincel)":
    brush_color = st.color_picker("Color del pincel", "#ffffff")  # color de trazo (sólo visual)
    brush_size  = st.slider("Grosor del pincel (px)", 3, 80, 24)  # grosor del pincel
    invert_draw = st.checkbox("Invertir máscara pintada", value=False)  # invierte selección si se desea

# ------------------------- Utilidades -------------------------
def preprocess_pil(pil: Image.Image) -> np.ndarray:
    # Convierte a RGB o L según el modelo; redimensiona a (W,H); normaliza a [0,1]; añade batch (1, H, W, C)
    pil = pil.convert("L") if C == 1 else pil.convert("RGB")
    pil = pil.resize((W, H))
    x = np.asarray(pil, dtype=np.float32) / 255.0
    if C == 1:
        x = np.expand_dims(x, -1)
    return x[None, ...]  # (1,H,W,C)

def save_png(arr: np.ndarray, path: Path):
    # Guarda un array [0,1] como PNG (crea carpetas si no existen)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype("uint8")).save(str(path))

def make_block_mask(B: int, ratio: float, seed_val: int) -> np.ndarray:
    # Genera máscara de bloques (B,H,W,1) con ~ratio de área en 1 usando un RNG reproducible
    rng = np.random.default_rng(int(seed_val))
    mask = np.zeros((B, H, W, 1), dtype=np.float32)
    target = int(H * W * ratio)
    min_sz = max(8, H // 8); max_sz = max(16, H // 3)
    for i in range(B):
        filled = 0
        while filled < target:
            h = int(rng.integers(min_sz, max_sz + 1))
            w = int(rng.integers(min_sz, max_sz + 1))
            r = int(rng.integers(0, max(1, H - h + 1)))
            c = int(rng.integers(0, max(1, W - w + 1)))
            mask[i, r:r + h, c:c + w, 0] = 1.0
            filled = int(mask[i].sum())
    return mask

def auto_mask_damage(x: np.ndarray, lo_thr: float, hi_thr: float, dilate_px: int) -> np.ndarray:
    # Máscara por intensidad: marca como daño píxeles muy oscuros o muy claros (en gris)
    if C == 1:
        g = x[..., 0:1]
    else:
        g = 0.299 * x[..., 0:1] + 0.587 * x[..., 1:2] + 0.114 * x[..., 2:3]  # luminancia aproximada
    m = ((g <= lo_thr) | (g >= hi_thr)).astype(np.float32)                   # binaria (1 = dañado)
    if dilate_px > 0:
        k = 2 * dilate_px + 1                                                # tamaño del kernel
        # Max-pool 2D = dilatación morfológica (amplía la zona dañada)
        m = tf.nn.max_pool2d(tf.convert_to_tensor(m), ksize=k, strides=1, padding="SAME").numpy()
        m = (m > 0.5).astype(np.float32)
    return m  # (1,H,W,1)

def load_mask_image(pil_mask: Image.Image) -> np.ndarray:
    # Carga una máscara subida por el usuario; blanco=1, negro=0; devuelve (1,H,W,1)
    m = np.asarray(pil_mask.convert("L").resize((W, H)), dtype=np.float32) / 255.0
    m = (m > 0.5).astype(np.float32)
    return m[None, ..., None]

def draw_mask_on_canvas(pil_bg: Image.Image, stroke_color: str, stroke_width: int, invert: bool=False) -> np.ndarray:
    """
    Muestra un canvas interactivo sobre la imagen de fondo para que el usuario pinte.
    Devuelve una máscara binaria (1=trazo) comparando el lienzo resultante vs. el fondo.
    """
    bg = pil_bg.convert("RGB").resize((W, H))  # fondo al tamaño del modelo
    canvas = st_canvas(
        fill_color="rgba(255, 255, 255, 0.0)",  # sin relleno por defecto
        stroke_color=stroke_color,              # color del pincel (visual)
        background_image=bg,                    # usa la imagen subida como fondo
        update_streamlit=True,
        height=H,
        width=W,
        drawing_mode="freedraw",                # modo dibujo libre
        stroke_width=int(stroke_width),         # grosor del pincel
        key="canvas_draw",                      # clave para el estado del widget
    )
    if canvas.image_data is None:
        return np.zeros((1, H, W, 1), dtype=np.float32)  # si no se dibuja nada, máscara vacía

    can = np.array(canvas.image_data, dtype=np.uint8)    # imagen RGBA del canvas (H,W,4)
    bg3 = np.array(bg, dtype=np.uint8)                   # fondo original (H,W,3)
    # Detecta píxeles pintados: diferencia entre canvas y fondo en RGB
    diff = np.linalg.norm(can[..., :3].astype(np.int16) - bg3.astype(np.int16), axis=-1)
    m = (diff > 6).astype(np.float32)                    # umbral (>6) para considerar que hay trazo
    if invert:
        m = 1.0 - m                                      # opción para invertir la selección pintada
    return m[None, ..., None]                            # devuelve (1,H,W,1)

# ------------------------- Lógica principal -------------------------
if up is not None:
    pil = Image.open(up)              # abre la imagen subida
    x = preprocess_pil(pil)           # normaliza y ajusta a (1,H,W,C)

    # Elegir máscara según modo
    if mode == "Aleatoria (bloques)":
        m = make_block_mask(1, ratio, seed)              # máscara de bloques aleatorios
    elif mode == "Detectar daño (auto)":
        m = auto_mask_damage(x, lo, hi, dil)             # máscara por intensidad con dilatación
    elif mode == "Subir máscara (PNG blanco = daño)":
        if up_mask is None:
            st.warning("Sube una máscara (blanco = zona a reconstruir).")
            st.stop()                                     # no continúa sin máscara
        m = load_mask_image(Image.open(up_mask))          # máscara binaria desde archivo
    else:  # Dibujar (pincel)
        st.info("Pinta sobre la imagen las regiones a reconstruir. Sugerencia: usa blanco o un color vivo.")
        m = draw_mask_on_canvas(Image.open(up), brush_color, brush_size, invert_draw)  # máscara desde canvas

    # Construye la versión enmascarada: zonas con m==1 se ponen a 0 (como en entrenamiento MAE)
    xm = x * (1.0 - m)

    # Inferencia
    t0 = time.time()
    xr = auto.predict(xm, verbose=0)  # predicción del autoencoder (imagen completa)
    dt = time.time() - t0

    # Inpainting visible: mezcla predicción solo en la zona dañada; fuera mantiene el original
    inpainted = xr * m + x * (1.0 - m)

    # Métricas de diagnóstico simples: cuánto cambia en zona dañada vs. zona no dañada
    d_mask   = float(np.mean(np.abs((xr - x) * m)))
    d_unmask = float(np.mean(np.abs((xr - x) * (1.0 - m))))
    st.markdown(f"**Δ zona OCULTA:** `{d_mask:.6f}` · **Δ zona VISIBLE:** `{d_unmask:.6f}`")

    # Heatmap del cambio aplicado (útil si no existe ground-truth limpio)
    err_map = ((inpainted - x) ** 2)[0].mean(axis=-1)  # promedio sobre canales → mapa 2D

    # Mostrar resultados lado a lado
    c1, c2, c3 = st.columns(3)
    c1.subheader("Enmascarada");        c1.image(xm[0], clamp=True)        # input con máscara aplicada
    c2.subheader("Reconstruida");       c2.image(inpainted[0], clamp=True) # resultado fusionado
    c3.subheader("Original (subida)");  c3.image(x[0], clamp=True)         # imagen de entrada

    st.subheader("Mapa del cambio aplicado")
    fig, ax = plt.subplots()
    ax.imshow(err_map, cmap="inferno"); ax.axis("off")   # heatmap del cambio
    st.pyplot(fig)

    st.caption(f"Inferencia en {dt:.2f}s · Modo: {mode}")  # tiempo de inferencia y modo usado

    # Guardar salidas si el usuario lo activó
    if save_out:
        ts = time.strftime("%Y%m%d-%H%M%S")
        base = Path("outputs") / ts
        save_png(xm[0],        base.with_name(base.name + "_masked.png"))       # imagen enmascarada
        save_png(inpainted[0], base.with_name(base.name + "_recon.png"))        # reconstrucción
        save_png(x[0],         base.with_name(base.name + "_input.png"))        # input redimensionado
        hm = (err_map - err_map.min()) / (err_map.ptp() + 1e-8)                 # normaliza heatmap a [0,1]
        save_png(hm,           base.with_name(base.name + "_change_heatmap.png"))
        st.success(f"Guardado en outputs/ con prefijo {ts}_")
