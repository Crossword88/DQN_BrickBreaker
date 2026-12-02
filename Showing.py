import numpy as np
import cv2
import pygetwindow as gw
import ctypes


BG = (22, 22, 22)
RED = (70, 70, 255)      # BGR: вес вырос
BLUE = (255, 150, 60)    # BGR: вес уменьшился


def _blend(color, t):
    # t от 0 до 1: 0 = цвет фона, 1 = полный цвет
    return tuple(int(BG[i] + (color[i] - BG[i]) * t) for i in range(3))

class NetViz:
    """
    Рисует сеть: нейроны - кружки, веса - линии между ними.
    Цвет линии: красный = вес вырос с момента старта, синий = уменьшился.
    Насыщенность (яркость) = насколько сильно изменился.
    Кружки (кроме входных) закрашены по изменению bias.
    """

    def __init__(self, net, input_names=None, output_names=None,
                 size=(550, 560), window="network"):
        self.net = net
        self.window = window
        self.w_img, self.h_img = size

        W, B = self._snapshot()
        self.W0 = [w.copy() for w in W]
        self.B0 = [b.copy() for b in B]

        # Размеры слоёв: вход, потом выход каждого Linear
        sizes = [W[0].shape[1]] + [w.shape[0] for w in W]
        n_layers = len(sizes)
        xs = np.linspace(110, self.w_img - 110, n_layers)

        self.pos = []
        for x, n in zip(xs, sizes):
            ys = np.linspace(70, self.h_img - 50, n) if n > 1 else [self.h_img / 2]
            self.pos.append([(int(x), int(y)) for y in ys])

        # Радиус кружка зависит от плотности нейронов в слое
        self.radius = []
        for n in sizes:
            step = (self.h_img - 120) / max(n - 1, 1)
            self.radius.append(int(max(3, min(14, step * 0.42))))

        self.input_names = input_names
        self.output_names = output_names
        self.base = self._make_base()

    def _snapshot(self):
        W, B = [], []
        for _, p in self.net.named_parameters():
            arr = p.detach().cpu().numpy()
            (W if arr.ndim == 2 else B).append(arr)
        return W, B

    def _make_base(self):
        # Неподвижная часть: фон, бледные линии связей, подписи. Рисуется один раз.
        img = np.full((self.h_img, self.w_img, 3), BG, dtype=np.uint8)
        faint = (42, 42, 42)
        for k in range(len(self.pos) - 1):
            for p1 in self.pos[k]:
                for p2 in self.pos[k + 1]:
                    cv2.line(img, p1, p2, faint, 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        if self.input_names:
            for (x, y), name in zip(self.pos[0], self.input_names):
                cv2.putText(img, name, (x - 100, y + 5), font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        if self.output_names:
            for (x, y), name in zip(self.pos[-1], self.output_names):
                cv2.putText(img, name, (x + 25, y + 5), font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    def draw(self, total_reward, dy, ball, games_lost, counter, epsilon, episode, saved):
        W, B = self._snapshot()
        img = self.base.copy()
        dW = [w - w0 for w, w0 in zip(W, self.W0)]
        dB = [b - b0 for b, b0 in zip(B, self.B0)]

        # Автомасштаб: самый сильно изменившийся вес = полный цвет (но не меньше 0.02, чтобы шум не раздувался)
        scale = max(0.02, max(float(np.abs(d).max()) for d in dW))

        for k, d in enumerate(dW):
            m = np.clip(np.abs(d) / scale, 0, 1)
            o_idx, i_idx = np.nonzero(m > 0.06)          # слабые изменения не рисуем
            order = np.argsort(m[o_idx, i_idx])           # слабые первыми, сильные поверх
            for o, i in zip(o_idx[order], i_idx[order]):
                t = float(m[o, i])
                col = _blend(RED if d[o, i] > 0 else BLUE, t)
                cv2.line(img, self.pos[k][i], self.pos[k + 1][o], col,
                         2 if t > 0.7 else 1, cv2.LINE_AA)

        # Нейроны
        b_scale = max(0.02, max((float(np.abs(b).max()) for b in dB), default=0.02))
        for layer, pts in enumerate(self.pos):
            r = self.radius[layer]
            for j, p in enumerate(pts):
                if layer == 0:
                    fill = (70, 70, 70)                   # входы без bias
                else:
                    v = float(dB[layer - 1][j])
                    fill = _blend(RED if v > 0 else BLUE, min(abs(v) / b_scale, 1.0)) \
                        if abs(v) / b_scale > 0.06 else (60, 60, 60)
                cv2.circle(img, p, r, fill, -1, cv2.LINE_AA)
                cv2.circle(img, p, r, (150, 150, 150), 1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, f"red = weight grew, blue = weight shrank (since start); Total Rew: {round(total_reward, 3)}", (20, 28),
                    font, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(img, f"full color = change of {scale:.3f}", (20, 50),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"dy = {dy:.3f}", (300, 50),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"ball y = {ball['y']:.3f}", (440, 50),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"lost games = {games_lost}", (440, 120),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"left moves: {counter[0]}", (430, 170),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"right moves: {counter[1]}", (430, 200),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"stop moves: {counter[2]}", (430, 230),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"epsilon: {round(epsilon,3)}", (430, 340),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"episode: {round(episode, 3)}", (430, 390),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, f"saved: {saved}", (430, 420),
                    font, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        return img

    def show(self, total_reward, dy, ball, games_lost, counter, epsilon, episode, saved):

        cv2.imshow(self.window, self.draw(total_reward, dy, ball, games_lost, counter, epsilon, episode, saved))
        cv2.waitKey(1)

        cv2.setWindowProperty(self.window, cv2.WND_PROP_TOPMOST, 1)        #pin window

