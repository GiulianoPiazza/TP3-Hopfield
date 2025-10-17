import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------
# 1. DEFINIR LOS PATRONES DIRECTAMENTE EN MATRICES 10x10
# -----------------------------------------------------
# Aros en 4 posiciones distintas
p1 = np.array([
 [0,0,0,1,1,0,0,0,0,0],
 [0,0,1,1,1,1,0,0,0,0],
 [0,1,1,0,0,1,1,0,0,0],
 [1,1,0,0,0,0,1,1,0,0],
 [1,1,0,0,0,0,1,1,0,0],
 [0,1,1,0,0,1,1,0,0,0],
 [0,0,1,1,1,1,0,0,0,0],
 [0,0,0,1,1,0,0,0,0,0],
 [0,0,0,0,0,0,0,0,0,0],
 [0,0,0,0,0,0,0,0,0,0]
])

p2 = np.roll(p1, shift=3, axis=1)  # desplazado a la derecha
p3 = np.roll(p1, shift=3, axis=0)  # desplazado hacia abajo
p4 = np.roll(p1, shift=(3,3), axis=(0,1))  # desplazado abajo y derecha

patrones = [p1, p2, p3, p4]
centros = [(3,3), (3,6), (6,3), (6,6)]

# -----------------------------------------------------
# 2. FUNCIONES AUXILIARES
# -----------------------------------------------------
def agregar_ruido_aleatorio(imagen, nivel_ruido=0.1):
    img = imagen.copy()
    num_pix = int(nivel_ruido * img.size)
    for _ in range(num_pix):
        x = np.random.randint(0, img.shape[0])
        y = np.random.randint(0, img.shape[1])
        img[x, y] = 1 - img[x, y]  # invierte el pixel
    return img

def binarizar_a_bipolar(img):
    return np.where(img.flatten()==0, -1, 1).reshape(-1,1)

def bipolar_a_imagen(v, tamaño=(10,10)):
    return np.where(v.reshape(tamaño)==-1, 0, 1)

def regla_hebb(patrones_bipolares):
    n = patrones_bipolares[0].size
    W = np.zeros((n,n))
    for p in patrones_bipolares:
        W += p @ p.T
    np.fill_diagonal(W, 0)
    return W

def actualizar_asincrono(W, estado, max_iter=200):
    s = estado.copy().reshape(-1)
    n = len(s)
    for _ in range(max_iter):
        i = np.random.randint(0,n)
        net = W[i,:] @ s
        s[i] = 1 if net >= 0 else -1
    return s.reshape(-1,1)

def similitud(a,b):
    return np.sum(a==b)

# -----------------------------------------------------
# 3. ENTRENAMIENTO
# -----------------------------------------------------
patrones_bip = [binarizar_a_bipolar(p) for p in patrones]
W = regla_hebb(patrones_bip)

# -----------------------------------------------------
# 4. PRUEBA CON IMAGEN RUIDOSA
# -----------------------------------------------------
idx = np.random.randint(0,4)  # elijo un patrón al azar
imagen_original = patrones[idx]
imagen_ruido = agregar_ruido_aleatorio(imagen_original, 0.15)

estado_inicial = binarizar_a_bipolar(imagen_ruido)
estado_final = actualizar_asincrono(W, estado_inicial, max_iter=500)
imagen_recuperada = bipolar_a_imagen(estado_final)

# -----------------------------------------------------
# 5. BUSCAR EL PATRÓN MÁS PARECIDO
# -----------------------------------------------------
mejor_sim, mejor_idx = -1, None
for i, p in enumerate(patrones):
    sim = similitud(imagen_recuperada, p)
    if sim > mejor_sim:
        mejor_sim, mejor_idx = sim, i

centro_identificado = centros[mejor_idx]

# -----------------------------------------------------
# 6. VISUALIZAR RESULTADOS
# -----------------------------------------------------
fig, axs = plt.subplots(2,2, figsize=(7,7))
axs[0,0].imshow(imagen_original, cmap='gray', vmin=0, vmax=1)
axs[0,0].set_title("Imagen original")
axs[0,0].axis('off')

axs[0,1].imshow(imagen_ruido, cmap='gray', vmin=0, vmax=1)
axs[0,1].set_title("Imagen con ruido")
axs[0,1].axis('off')

axs[1,0].imshow(imagen_recuperada, cmap='gray', vmin=0, vmax=1)
axs[1,0].set_title("Imagen recuperada por Hopfield")
axs[1,0].axis('off')

axs[1,1].imshow(patrones[mejor_idx], cmap='gray', vmin=0, vmax=1)
axs[1,1].set_title(f"Patrón más parecido\nCentro: {centro_identificado}")
axs[1,1].axis('off')

plt.tight_layout()
plt.show()

print(f"Patrón identificado: {mejor_idx+1}  |  Centro: {centro_identificado}  |  Similitud: {mejor_sim}")
