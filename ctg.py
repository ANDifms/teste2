import cv2
import numpy as np

# === 1. Carrega a imagem ===
img = cv2.imread('imag1.jpeg')  # coloque o arquivo na mesma pasta do script

# === 2. Redimensiona para processamento mais rápido (opcional) ===
escala_proc = 0.8
img = cv2.resize(img, (0, 0), fx=escala_proc, fy=escala_proc)

# === 3. Converte para HSV ===
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# === 4. Intervalos de vermelho otimizados para pingos e bolinhas ===
lower_red1 = np.array([0, 90, 60])
upper_red1 = np.array([12, 255, 255])
lower_red2 = np.array([160, 90, 60])
upper_red2 = np.array([180, 255, 255])

# === 5. Cria a máscara vermelha ===
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = cv2.add(mask1, mask2)

# === 6. Remove ruído e fecha bolinhas ===
mask = cv2.GaussianBlur(mask, (5, 5), 0)
kernel = np.ones((3, 3), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

# === 7. Encontra contornos ===
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

contador = 0
for c in contours:
    area = cv2.contourArea(c)
    if 6 < area < 2500:  # ajustado pra pingos + bolinhas
        contador += 1
        cv2.drawContours(img, [c], -1, (0, 255, 0), 2)

print(f"Pontos vermelhos detectados: {contador}")

# === 8. Redimensiona imagem e máscara pra exibição lado a lado ===
escala = 0.5
img_small = cv2.resize(img, (0, 0), fx=escala, fy=escala)
mask_small = cv2.resize(mask, (0, 0), fx=escala, fy=escala)
combined = np.hstack((img_small, cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)))

# === 9. Mostra resultado com janela redimensionável ===
cv2.namedWindow('Original e Mascara', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Original e Mascara', 900, 700)
cv2.imshow('Original e Mascara', combined)
cv2.waitKey(0)
cv2.destroyAllWindows()