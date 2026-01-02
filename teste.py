import cv2
import numpy as np
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.graphics.texture import Texture
from kivy.clock import Clock

class Detector(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(orientation='vertical', **kwargs)
        self.image = Image()
        self.add_widget(self.image)

        self.btn = Button(text='📸 Tirar Foto e Contar Pontos', size_hint_y=None, height=60)
        self.btn.bind(on_press=self.capturar)
        self.add_widget(self.btn)

    def capturar(self, instance):
        # Captura da câmera (funciona no Pydroid e no Android)
        cap = cv2.VideoCapture(0)
        ret, img = cap.read()
        cap.release()

        if not ret:
            print("Erro ao acessar a câmera")
            return

        # Redimensiona imagem para processamento mais rápido
        escala_proc = 0.8
        img = cv2.resize(img, (0, 0), fx=escala_proc, fy=escala_proc)

        # Converte para HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Intervalos de vermelho
        lower_red1 = np.array([0, 90, 60])
        upper_red1 = np.array([12, 255, 255])
        lower_red2 = np.array([160, 90, 60])
        upper_red2 = np.array([180, 255, 255])

        # Cria a máscara
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.add(mask1, mask2)

        # Remove ruído
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Encontra os contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        contador = 0
        for c in contours:
            area = cv2.contourArea(c)
            if 6 < area < 2500:
                contador += 1
                cv2.drawContours(img, [c], -1, (0, 255, 0), 2)

        print(f"Pontos vermelhos detectados: {contador}")

        # Mostra imagem processada no app
        buf = cv2.flip(img, 0).tobytes()
        texture = Texture.create(size=(img.shape[1], img.shape[0]), colorfmt='bgr')
        texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
        self.image.texture = texture

class ContaBichoApp(App):
    def build(self):
        return Detector()

if __name__ == '__main__':
    ContaBichoApp().run()