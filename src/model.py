from tensorflow.keras import layers, Model  # Capas de Keras y clase Model para construir redes

def _double_conv(x, ch):
    # Bloque conv-conv clásico de U-Net: dos convoluciones 3x3 con ReLU
    x = layers.Conv2D(ch, 3, padding="same", activation="relu")(x)  # mantiene tamaño espacial (padding="same")
    x = layers.Conv2D(ch, 3, padding="same", activation="relu")(x)  # refina características con el mismo # de filtros
    return x

def build_unet_autoencoder(input_shape=(128,128,3), latent_dim=128):
    inp = layers.Input(shape=input_shape)  # Tensor de entrada, p.ej. 128x128x3 en [0,1]

    # ---------------------------- Encoder (contracción) ----------------------------
    # Cada nivel: doble conv para extraer rasgos + max-pool para reducir a la mitad H y W
    c1 = _double_conv(inp, 64);  p1 = layers.MaxPooling2D()(c1)         # 128x128 -> 64x64
    c2 = _double_conv(p1, 128);  p2 = layers.MaxPooling2D()(c2)         # 64x64  -> 32x32
    c3 = _double_conv(p2, 256);  p3 = layers.MaxPooling2D()(c3)         # 32x32  -> 16x16
    c4 = _double_conv(p3, 512);  p4 = layers.MaxPooling2D()(c4)         # 16x16  -> 8x8

    # ---------------------------- Bottleneck ----------------------------
    b  = _double_conv(p4, 512)                   # Bloque más profundo (8x8, muchos canales)
    z  = layers.GlobalAveragePooling2D()(b)      # Global Average Pooling: 8x8x512 -> vector 512
    z  = layers.Dense(latent_dim, activation="relu", name="z")(z)  # Latente (p.ej. 128 neuronas)
    x  = layers.Dense(8*8*512, activation="relu")(z)               # Expansión: vuelve a un mapa 8x8x512
    x  = layers.Reshape((8,8,512))(x)                              # (8*8*512,) -> (8,8,512)

    # ---------------------------- Decoder (expansión) con skips ----------------------------
    # Upsampling x2 en cada nivel + concatenación con la salida del encoder (skip connections)
    u4 = layers.UpSampling2D()(x);  u4 = layers.Concatenate()([u4, c4]); d4 = _double_conv(u4, 512)  # 8x8->16x16
    u3 = layers.UpSampling2D()(d4); u3 = layers.Concatenate()([u3, c3]); d3 = _double_conv(u3, 256)  # 16x16->32x32
    u2 = layers.UpSampling2D()(d3); u2 = layers.Concatenate()([u2, c2]); d2 = _double_conv(u2, 128)  # 32x32->64x64
    u1 = layers.UpSampling2D()(d2); u1 = layers.Concatenate()([u1, c1]); d1 = _double_conv(u1, 64)   # 64x64->128x128

    # Capa de salida 1x1: proyecta a los canales finales; sigmoid para [0,1] (coincide con normalización de entrada)
    out = layers.Conv2D(3, 1, activation="sigmoid", name="recon")(d1)    # 3 canales (RGB)

    # Modelos: autoencoder completo (entrada->reconstrucción) y encoder solo (entrada->latente z)
    auto = Model(inp, out, name="unet_autoencoder")
    enc  = Model(inp, z,   name="encoder")
    return auto, enc
