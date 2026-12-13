"""
TennisBot — компьютерное зрение, версия 6 (тест на веб-камере ПК).

Что изменилось по сравнению с v5
  * Мощнее модель: на ПК с NVIDIA-видеокартой yolo11m@960, без видеокарты yolo11s@640.
  * Цвет мяча теперь АДАПТИВНЫЙ: узкий стартовый диапазон (жёлто-салатовый, без
    зелёного) + самообучение по уверенным детекциям YOLO (оттенок не может уйти
    дальше HUE_ENVELOPE от опорного) + ручная калибровка кликом по мячу.
  * Круглость блоба проверяется по контуру, а не по рамке; вокруг мяча должен быть
    «нецветной» фон (кусок большой жёлтой/зелёной поверхности отбрасывается).
  * Автоподсветка тёмного кадра (гамма) — YOLO и маска лучше работают в полумраке.
  * Единый 2D-трекер (Kalman по x и y) с воротами вокруг прогноза: ложные пятна
    вдали от мяча игнорируются, цветной детектор больше не может «захватить»
    цель сам по себе мгновенно (нужны подтверждения).
  * Если мяч пропал, YOLO добирается до него на увеличенном кропе вокруг прогноза.

Установка (один раз):
    pip install -U ultralytics opencv-python numpy
    pip install pyserial            # только если подключаете Arduino
  Для NVIDIA-видеокарты поставьте PyTorch с CUDA по команде с pytorch.org
  (раздел Get Started), иначе всё будет считаться на процессоре.

Запуск:
    python TennisBot_v6.py                       # камера 0, модель выбирается сама
    python TennisBot_v6.py yolo11l.pt 1          # своя модель и камера №1
    python TennisBot_v6.py yolo11s.pt test.mp4   # прогон по видеофайлу

Клавиши в окне:  клик мышью по мячу = калибровка цвета,  c = сброс цвета,
                 m = окно с маской,  s = сохранить кадр,  q = выход.

Протокол на Arduino (если SERIAL_ENABLED=True): "<error_x>,<radius>\n",
  1488,0 = мяча нет — как в v4/v5.
"""

import os
import sys
import threading
import time

import cv2
import numpy as np

# ---------------- Источник кадров ----------------
SOURCE = 0                    # индекс камеры или "test.mp4"
FRAME_W, FRAME_H = 640, 480
CAM_FPS = 30
CAM_FIX_WB = False            # True = попытаться отключить авто-баланс белого (если камера умеет)
CAMERA_TIMEOUT = 1.0

# ---------------- Связь с Arduino ----------------
SERIAL_ENABLED = False        # для теста на ПК не нужна
SERIAL_PORT = None            # None = автопоиск; или "COM4" / "/dev/ttyUSB0"
BAUD = 115200
SEND_HZ = 60
NF = 1488

# ---------------- Нейросеть ----------------
MODEL_PATH = None             # None = авто: GPU -> MODEL_GPU, иначе MODEL_CPU
MODEL_GPU = "yolo11m.pt"      # можно "yolo11l.pt" / "yolo11x.pt" на сильной видеокарте
MODEL_CPU = "yolo11s.pt"
YOLO_IMGSZ_GPU = 960
YOLO_IMGSZ_CPU = 640
BALL_CLASS_IDS = [32]         # COCO 32 = "sports ball"
YOLO_CONF = 0.15              # низкий порог: дальше фильтруют цвет и трекер
YOLO_MAX_DET = 8
YOLO_EVERY = 1                # на медленном процессоре поставьте 2: между кадрами работает цвет+трекер
MIN_BOX_SIDE = 5
MAX_ASPECT = 2.0

# ---------------- Цветовая модель мяча ----------------
COLOR_ENABLED = True          # False = только YOLO (для не-цветного/белого мяча)
DEFAULT_HSV = (34, 150, 170)  # оттенок "optic yellow" (OpenCV H: 0..179)
HUE_TOL = 9                   # полуширина диапазона по оттенку
HUE_ENVELOPE = 12             # насколько далеко от опорного оттенка может "уплыть" модель
S_MIN_ABS, V_MIN_ABS = 45, 45
LEARN_ALPHA = 0.08            # скорость самообучения цвета
LEARN_CONF = 0.50             # учимся только на детекциях YOLO не ниже этого conf
CLICK_S_MIN = 50              # при клике по менее насыщенному пикселю цвет отключается

# Жёлтый гейт для рамок YOLO
GATE_MIN_COV = 0.12           # мин. доля цветных пикселей в рамке ...
GATE_TRUST_CONF = 0.60        # ... если conf ниже этого
GATE_MAX_COV = 0.92           # круг заполняет ~0.78 рамки; ~1.0 = сплошная поверхность

# Цветные блобы
BLOB_MIN_AREA = 30
BLOB_MIN_FILL = 0.60          # площадь / площадь описанной окружности
BLOB_MIN_CIRC = 0.55          # 4*pi*S/P^2 (проверяется для площади > 80)
BLOB_RING_MAX = 0.30          # доля цвета в кольце вокруг блоба
MAX_RADIUS_FRAC = 0.30        # макс. радиус мяча в долях высоты кадра
COLOR_BASE = 0.35             # "уверенность" чисто цветной находки

# ---------------- Яркость ----------------
GAMMA_TARGET = 110.0          # если кадр темнее — подсвечиваем до такой средней яркости

# ---------------- Трекинг ----------------
YOLO_HIT, COLOR_HIT = 2, 1
CONFIRM_STRENGTH = 4          # YOLO+YOLO, либо 4 цветных кадра подряд
COLOR_CAN_START = True        # False = цель может быть захвачена только с участием YOLO
COLOR_ONLY_FRAMES = 8         # чисто цветная цель подтверждается после стольких кадров
TENTATIVE_MAX_MISS = 2
LOSE_S = 1.0                  # сколько держим потерянную цель, ища рядом с прогнозом
HOLD_S = 0.15                 # сколько отдаём на Arduino прогноз без измерения
MAX_PRED_S = 0.12
GATE_BASE_PX = 60
GATE_R_MULT = 2.5
GATE_MISS_PX = 15
SIZE_RATIO_MAX = 2.5
REACQ_CONF = 0.50             # YOLO с таким conf может перехватить цель вне ворот
REACQ_MISSED = 3
VEL_DAMP = 0.85               # затухание скорости при потере
KF_ACC_STD = 600.0
KF_MEAS_STD = 4.0
MAX_VEL = 2500.0

# ---------------- Поиск на кропе (recovery) ----------------
ROI_SIZE = 240
ROI_IMGSZ = 640
ROI_CONF = 0.10
ROI_EVERY = 2

# ---------------- Интерфейс ----------------
SHOW_WINDOW = True
WIN = "TennisBot v6"
DATASET_DIR = "dataset_raw"

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# ======================================================================
# Kalman 2D (постоянная скорость)
# ======================================================================
class Kalman2D:
    """Состояние s = [x, y, vx, vy]."""

    def __init__(self, x, y):
        self.s = np.array([x, y, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([KF_MEAS_STD ** 2, KF_MEAS_STD ** 2, 400.0 ** 2, 400.0 ** 2])

    def predict(self, dt):
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = KF_ACC_STD ** 2
        d2, d3, d4 = dt * dt, dt ** 3, dt ** 4
        Q = q * np.array([[d4 / 4, 0, d3 / 2, 0],
                          [0, d4 / 4, 0, d3 / 2],
                          [d3 / 2, 0, d2, 0],
                          [0, d3 / 2, 0, d2]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q

    def update(self, x, y):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.eye(2) * KF_MEAS_STD ** 2
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.array([x, y]) - H @ self.s)
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.s[2:] = np.clip(self.s[2:], -MAX_VEL, MAX_VEL)


# ======================================================================
# Автоподсветка тёмного кадра
# ======================================================================
class AutoGamma:
    def __init__(self):
        self.m = None
        self.g = None
        self.lut = None

    def apply(self, frame):
        m = float(frame[::4, ::4].mean())
        self.m = m if self.m is None else 0.9 * self.m + 0.1 * m
        if self.m >= GAMMA_TARGET:
            return frame
        g = np.log(GAMMA_TARGET / 255.0) / np.log(max(self.m, 5.0) / 255.0)
        g = float(np.clip(g, 0.4, 1.0))
        if self.lut is None or abs(g - self.g) > 0.03:
            self.g = g
            self.lut = np.array([((i / 255.0) ** g) * 255.0 for i in range(256)],
                                dtype=np.uint8)
        return cv2.LUT(frame, self.lut)


# ======================================================================
# Адаптивная цветовая модель мяча
# ======================================================================
class ColorModel:
    def __init__(self):
        self.reset()

    def reset(self):
        self.h0 = float(DEFAULT_HSV[0])     # опорный оттенок (якорь)
        self.off = 0.0                      # текущее смещение от якоря
        self.s = float(DEFAULT_HSV[1])
        self.v = float(DEFAULT_HSV[2])
        self.enabled = COLOR_ENABLED
        self.calibrated = False

    @property
    def h(self):
        return (self.h0 + self.off) % 180.0

    def bgr(self):
        px = np.uint8([[[int(self.h) % 180, int(min(self.s, 255)), int(min(self.v, 255))]]])
        b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
        return int(b), int(g), int(r)

    def mask(self, hsv):
        s_lo = int(np.clip(0.5 * self.s, S_MIN_ABS, 130))
        v_lo = int(np.clip(0.4 * self.v, V_MIN_ABS, 130))
        lo, hi = self.h - HUE_TOL, self.h + HUE_TOL

        def rng(a, b):
            return cv2.inRange(hsv, (int(round(a)), s_lo, v_lo), (int(round(b)), 255, 255))

        if lo < 0:                           # диапазон переходит через 0 (красный мяч)
            m = cv2.bitwise_or(rng(0, hi), rng(lo + 180, 179))
        elif hi > 179:
            m = cv2.bitwise_or(rng(lo, 179), rng(0, hi - 180))
        else:
            m = rng(lo, hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K3)     # убрать шум
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K5)    # заделать шов/блик на мяче
        return m

    def learn(self, hsv, cx, cy, rad):
        """Подстройка под освещение по центральной части уверенной детекции."""
        if not self.enabled:
            return
        r = max(int(rad * 0.6), 2)
        H_, W_ = hsv.shape[:2]
        x1, x2 = max(int(cx) - r, 0), min(int(cx) + r + 1, W_)
        y1, y2 = max(int(cy) - r, 0), min(int(cy) + r + 1, H_)
        patch = hsv[y1:y2, x1:x2].reshape(-1, 3)
        if len(patch) < 12:
            return
        off = ((patch[:, 0].astype(np.float32) - self.h0 + 90.0) % 180.0) - 90.0
        good = ((patch[:, 1] >= S_MIN_ABS) & (patch[:, 2] >= V_MIN_ABS)
                & (np.abs(off) <= HUE_ENVELOPE))
        n = int(good.sum())
        if n < 12 or n < 0.3 * len(patch):
            return
        a = LEARN_ALPHA
        self.off += a * (float(np.median(off[good])) - self.off)
        self.s += a * (float(np.median(patch[good, 1])) - self.s)
        self.v += a * (float(np.median(patch[good, 2])) - self.v)

    def from_click(self, hsv, x, y):
        """Ручная калибровка по клику. True = цвет принят."""
        H_, W_ = hsv.shape[:2]
        patch = hsv[max(y - 4, 0):min(y + 5, H_), max(x - 4, 0):min(x + 5, W_)].reshape(-1, 3)
        if len(patch) == 0:
            return False
        ref = float(patch[len(patch) // 2, 0])
        off = ((patch[:, 0].astype(np.float32) - ref + 90.0) % 180.0) - 90.0
        h = (ref + float(np.median(off))) % 180.0
        s = float(np.median(patch[:, 1]))
        v = float(np.median(patch[:, 2]))
        if s < CLICK_S_MIN or v < 40:
            self.enabled = False             # белый/серый/чёрный мяч: цвет бесполезен
            self.calibrated = False
            return False
        self.h0, self.off, self.s, self.v = h, 0.0, s, v
        self.enabled = True
        self.calibrated = True
        return True


# ======================================================================
# Камера в отдельном потоке (индекс или видеофайл)
# ======================================================================
class LatestFrame:
    def __init__(self, source, w, h):
        self.is_cam = isinstance(source, int)
        if self.is_cam and sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(source)
        self.file_fps = 30.0
        if self.is_cam:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if CAM_FIX_WB:
                self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        else:
            self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.lock = threading.Lock()
        self.frame = None
        self.fresh = False
        self.stamp = time.time()
        self.running = True
        self.ended = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        if self.cap.isOpened():
            self.thread.start()

    def opened(self):
        return self.cap.isOpened()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                t = time.time()
                with self.lock:
                    self.frame, self.fresh, self.stamp = f, True, t
                if not self.is_cam:
                    time.sleep(1.0 / self.file_fps)
            else:
                if not self.is_cam:
                    self.ended = True
                    break
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if not self.fresh:
                return None
            self.fresh = False
            return self.frame, self.stamp

    def age(self):
        return time.time() - self.stamp

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# ======================================================================
# Состояние цели для потока отправки
# ======================================================================
class Target:
    def __init__(self):
        self.lock = threading.Lock()
        self.found = False
        self.x = 0.0
        self.vx = 0.0
        self.rad = 0
        self.t = 0.0
        self.cx_frame = FRAME_W / 2.0

    def update(self, x, rad, vx, t, cx_frame):
        with self.lock:
            self.x, self.rad, self.vx, self.t = float(x), int(rad), float(vx), t
            self.cx_frame = float(cx_frame)
            self.found = True

    def clear(self):
        with self.lock:
            self.found = False

    def sample(self, now):
        """(err_x, radius) с экстраполяцией; NF если цель давно не обновлялась."""
        with self.lock:
            if not self.found:
                return NF, 0
            age = now - self.t
            if age > HOLD_S:
                return NF, 0
            x = self.x + self.vx * min(age, MAX_PRED_S)
            err = float(np.clip(x - self.cx_frame, -FRAME_W, FRAME_W))
            return int(round(err)), self.rad


# ======================================================================
# Связь с Arduino
# ======================================================================
def find_port():
    from serial.tools import list_ports
    for p in list_ports.comports():
        d = f"{p.description} {p.manufacturer} {p.device}".lower()
        if any(k in d for k in ("arduino", "ch340", "wch", "ttyacm", "usb serial")):
            return p.device
    return None


class ArduinoLink:
    def __init__(self, port, baud):
        self.port = port
        self.baud = baud
        self.ser = None
        self.last_try = 0.0
        self.rx = b""
        self.telemetry = ""
        self.connect()

    def connect(self):
        self.last_try = time.time()
        port = self.port or find_port()
        if port is None:
            print("Arduino не найдена (проверьте кабель / SERIAL_PORT)")
            return
        try:
            import serial as _serial_mod
            self.ser = _serial_mod.Serial(port, self.baud, timeout=0, write_timeout=0.05)
            time.sleep(2)
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
            print(f"Arduino подключена: {port}")
        except Exception as e:
            self.ser = None
            print(f"Не удалось открыть {port}: {e}")

    def _drop(self):
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.last_try = time.time()

    def send(self, err, radius):
        if self.ser is None:
            if time.time() - self.last_try > 2.0:
                self.connect()
            return False
        try:
            self.ser.write(f"{int(err)},{int(radius)}\n".encode())
            self._poll()
            return True
        except Exception as e:
            print(f"Ошибка отправки: {e}")
            self._drop()
            return False

    def _poll(self):
        n = self.ser.in_waiting
        if n:
            self.rx = (self.rx + self.ser.read(n))[-512:]
            while b"\n" in self.rx:
                line, _, self.rx = self.rx.partition(b"\n")
                text = line.decode(errors="ignore").strip()
                if text.startswith("T,"):
                    self.telemetry = text

    def close(self):
        if self.ser is not None:
            try:
                self.ser.write(f"{NF},0\n".encode())
                self.ser.close()
            except Exception:
                pass


class Sender(threading.Thread):
    def __init__(self, link, target, hz):
        super().__init__(daemon=True)
        self.link, self.target = link, target
        self.period = 1.0 / hz
        self.running = True
        self.last = (NF, 0)

    def run(self):
        nxt = time.time()
        while self.running:
            now = time.time()
            self.last = self.target.sample(now)
            if self.link is not None:
                self.link.send(*self.last)
            nxt += self.period
            delay = nxt - time.time()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.time()


# ======================================================================
# Детекторы
# ======================================================================
def yolo_detect(model, img, imgsz, conf, dev_kw, ox=0, oy=0, full_w=FRAME_W, full_h=FRAME_H):
    """YOLO по картинке (весь кадр или кроп со смещением ox, oy). Координаты — в полном кадре."""
    res = model.predict(img, imgsz=imgsz, conf=conf, classes=BALL_CLASS_IDS,
                        max_det=YOLO_MAX_DET, verbose=False, **dev_kw)[0]
    out = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    for (a, b, c, d), cf in zip(xyxy, confs):
        x1, y1 = int(max(a + ox, 0)), int(max(b + oy, 0))
        x2, y2 = int(min(c + ox, full_w)), int(min(d + oy, full_h))
        bw, bh = x2 - x1, y2 - y1
        if bw < MIN_BOX_SIDE or bh < MIN_BOX_SIDE:
            continue
        asp = bw / float(bh)
        if asp > MAX_ASPECT or asp < 1.0 / MAX_ASPECT:
            continue
        out.append({"src": "yolo", "box": (x1, y1, x2, y2),
                    "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0,
                    "rad": max(int(round((bw + bh) / 4.0)), 2),
                    "conf": float(cf), "fit": 1.0})
    return out


def gate_yolo(dets, mask, color_enabled):
    """Цветовой гейт: в рамке должен быть цвет мяча, но не сплошная заливка."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        area = max((x2 - x1) * (y2 - y1), 1)
        cov = cv2.countNonZero(mask[y1:y2, x1:x2]) / float(area)
        d["cov"] = cov
        if color_enabled:
            if cov > GATE_MAX_COV:
                continue
            if cov < GATE_MIN_COV and d["conf"] < GATE_TRUST_CONF:
                continue
            d["fit"] = min(cov / 0.35, 1.0)
        out.append(d)
    return out


def color_candidates(mask):
    """Круглые цветные блобы с чистым фоном вокруг."""
    H, W = mask.shape
    r_max = MAX_RADIUS_FRAC * H
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < BLOB_MIN_AREA:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r > r_max:
            continue
        fill = area / (np.pi * r * r)
        if fill < BLOB_MIN_FILL:
            continue
        circ = 1.0
        if area > 80:
            per = cv2.arcLength(c, True)
            circ = 4.0 * np.pi * area / (per * per) if per > 0 else 0.0
            if circ < BLOB_MIN_CIRC:
                continue
        x, y, bw, bh = cv2.boundingRect(c)
        pad = max(4, int(0.6 * max(bw, bh)))
        x1, y1 = max(x - pad, 0), max(y - pad, 0)
        x2, y2 = min(x + bw + pad, W), min(y + bh + pad, H)
        outer = mask[y1:y2, x1:x2]
        ring_pix = outer.size - bw * bh
        if ring_pix > 0:
            ring_on = cv2.countNonZero(outer) - cv2.countNonZero(mask[y:y + bh, x:x + bw])
            if ring_on / float(ring_pix) > BLOB_RING_MAX:
                continue
        q = 0.5 * min(fill / 0.8, 1.0) + 0.5 * min(circ, 1.0)
        out.append({"src": "color", "box": (x, y, x + bw, y + bh),
                    "cx": float(cx), "cy": float(cy), "rad": max(int(round(r)), 2),
                    "conf": COLOR_BASE, "q": q, "fit": 1.0})
    out.sort(key=lambda d: -d["q"] * d["rad"])
    return out[:10]


def inside_any(c, dets):
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        if x1 <= c["cx"] <= x2 and y1 <= c["cy"] <= y2:
            return True
    return False


# ======================================================================
# Трекер: одна цель, ворота вокруг прогноза, подтверждение по кадрам
# ======================================================================
def base_score(c):
    if c["src"] == "yolo":
        return c["conf"] * (0.6 + 0.4 * c.get("fit", 1.0))
    return COLOR_BASE * (0.5 + 0.5 * c.get("q", 0.5))


class Track:
    def __init__(self, c, stamp):
        self.kf = Kalman2D(c["cx"], c["cy"])
        self.r = float(c["rad"])
        self.t = stamp
        self.last_seen = stamp
        self.strength = 0
        self.n = 0
        self.yolo_hits = 0
        self.missed = 0
        self.confirmed = False
        self.src = c["src"]
        self.conf = c["conf"]


class Tracker:
    def __init__(self):
        self.tr = None

    def reset(self):
        self.tr = None

    def gate_radius(self):
        tr = self.tr
        return GATE_BASE_PX + GATE_R_MULT * tr.r + GATE_MISS_PX * min(tr.missed, 10)

    def _hit(self, c, stamp):
        tr = self.tr
        if tr.n > 0:
            tr.kf.update(c["cx"], c["cy"])
            tr.r = 0.7 * tr.r + 0.3 * c["rad"]
        else:
            tr.r = float(c["rad"])
        tr.n += 1
        if c["src"] == "yolo":
            tr.yolo_hits += 1
        tr.strength = min(tr.strength + (YOLO_HIT if c["src"] == "yolo" else COLOR_HIT), 8)
        tr.missed = 0
        tr.last_seen = stamp
        tr.src, tr.conf = c["src"], c["conf"]
        if tr.strength >= CONFIRM_STRENGTH and (
                tr.yolo_hits >= 1 or (COLOR_CAN_START and tr.n >= COLOR_ONLY_FRAMES)):
            tr.confirmed = True

    def _pick(self, cands):
        tr = self.tr
        best, bs = None, 0.0
        if tr is None:
            for c in cands:
                s = base_score(c) * np.sqrt(c["rad"])
                if s > bs:
                    best, bs = c, s
            return best
        px, py = tr.kf.s[0], tr.kf.s[1]
        G = self.gate_radius()
        for c in cands:
            d = float(np.hypot(c["cx"] - px, c["cy"] - py))
            if d > G:
                continue
            ratio = max(c["rad"], 1.0) / max(tr.r, 1.0)
            if ratio > SIZE_RATIO_MAX or ratio < 1.0 / SIZE_RATIO_MAX:
                continue
            s = base_score(c) * np.exp(-0.5 * (d / (0.5 * G)) ** 2)
            if s > bs:
                best, bs = c, s
        return best

    def step(self, stamp, cands):
        """Один кадр. Возвращает кандидата, с которым сопоставилась цель (или None)."""
        tr = self.tr
        if tr is not None:
            tr.kf.predict(min(max(stamp - tr.t, 0.0), 0.3))
            tr.t = stamp
        c = self._pick(cands)
        if tr is None:
            if c is not None:
                self.tr = Track(c, stamp)
                self._hit(c, stamp)
            return c
        if c is not None:
            self._hit(c, stamp)
            return c

        # В воротах ничего. Может быть, YOLO уверенно видит мяч в другом месте?
        yb = None
        for d in cands:
            if d["src"] == "yolo" and d["conf"] >= REACQ_CONF and (
                    yb is None or d["conf"] > yb["conf"]):
                yb = d
        if yb is not None and (not tr.confirmed or tr.missed >= REACQ_MISSED):
            self.tr = Track(yb, stamp)
            self._hit(yb, stamp)
            return yb

        tr.missed += 1
        tr.kf.s[2:] *= VEL_DAMP
        if (not tr.confirmed and tr.missed > TENTATIVE_MAX_MISS) or \
                (tr.confirmed and stamp - tr.last_seen > LOSE_S):
            self.tr = None
        return None


# ======================================================================
# Модель
# ======================================================================
def load_model(path):
    from ultralytics import YOLO
    cuda = mps = False
    try:
        import torch
        cuda = torch.cuda.is_available()
        mps = (not cuda) and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except Exception:
        pass
    if path is None:
        path = MODEL_GPU if cuda else MODEL_CPU
    imgsz = YOLO_IMGSZ_GPU if cuda else YOLO_IMGSZ_CPU
    dev_kw = {"half": True, "device": 0} if cuda else ({"device": "mps"} if mps else {})
    try:
        model = YOLO(path)
    except Exception as e:
        print(f"Не удалось загрузить {path}: {e}")
        print("Пробую yolov8s.pt (если yolo11 не находится: pip install -U ultralytics)")
        path = "yolov8s.pt"
        model = YOLO(path)
    # прогрев, чтобы первый кадр не тормозил
    model.predict(np.zeros((FRAME_H, FRAME_W, 3), np.uint8), imgsz=imgsz,
                  verbose=False, **dev_kw)
    dev = "GPU" if cuda else ("MPS" if mps else "CPU")
    print(f"Модель: {path} | устройство: {dev} | imgsz={imgsz}")
    return model, dev_kw, imgsz


# ======================================================================
# HUD
# ======================================================================
def draw_hud(img, cands, tr, gate, cm, fps, mode, err):
    h, w = img.shape[:2]
    cxf, cyf = w // 2, h // 2
    cv2.drawMarker(img, (cxf, cyf), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

    for c in cands:
        x1, y1, x2, y2 = c["box"]
        col = (0, 200, 255) if c["src"] == "yolo" else (190, 190, 190)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)

    if tr is None:
        cv2.putText(img, "SEARCHING...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        px, py, r = int(tr.kf.s[0]), int(tr.kf.s[1]), max(int(tr.r), 3)
        if tr.confirmed:
            col = (0, 255, 0) if tr.missed == 0 else (0, 165, 255)
        else:
            col = (0, 255, 255)
        cv2.circle(img, (px, py), int(gate), (90, 90, 90), 1)
        cv2.circle(img, (px, py), r, col, 2)
        cv2.drawMarker(img, (px, py), col, cv2.MARKER_CROSS, max(r * 2, 22), 2)
        cv2.line(img, (cxf, cyf), (px, py), col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{mode}  X={err:+d}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        src = "YOLO" if tr.src == "yolo" else "COLOR"
        cv2.putText(img, f"{src} conf {tr.conf:.2f}  r={r}px  {fps:.0f} fps",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)

    # образец текущего цвета мяча
    cv2.rectangle(img, (w - 70, 10), (w - 10, 40), cm.bgr(), -1)
    cv2.rectangle(img, (w - 70, 10), (w - 10, 40), (255, 255, 255), 1)
    label = ("color: click" if cm.calibrated else "color: auto") if cm.enabled else "color: OFF"
    cv2.putText(img, label, (w - 130, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(img, "click=color  c=reset  m=mask  s=save  q=quit",
                (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


# ======================================================================
# Основной цикл
# ======================================================================
def main():
    model_path = MODEL_PATH
    source = SOURCE
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    if len(sys.argv) > 2:
        try:
            source = int(sys.argv[2])
        except ValueError:
            source = sys.argv[2]

    model, dev_kw, imgsz = load_model(model_path)
    cam = LatestFrame(source, FRAME_W, FRAME_H)
    if not cam.opened():
        print(f"Ошибка: не удалось открыть источник {source}")
        return
    os.makedirs(DATASET_DIR, exist_ok=True)

    color = ColorModel()
    gamma = AutoGamma()
    tracker = Tracker()
    target = Target()
    link = ArduinoLink(SERIAL_PORT, BAUD) if SERIAL_ENABLED else None
    sender = Sender(link, target, SEND_HZ)
    sender.start()

    ui = {"hsv": None}
    show_mask = False

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and ui["hsv"] is not None:
            ok = color.from_click(ui["hsv"], x, y)
            tracker.reset()
            if ok:
                print(f"Цвет мяча откалиброван: H={color.h:.0f} S={color.s:.0f} V={color.v:.0f}")
            else:
                print("Тут нет насыщенного цвета (белый/серый мяч?): цветовой фильтр отключён, "
                      "работает только YOLO. Клавиша c вернёт цвет по умолчанию.")

    if SHOW_WINDOW:
        cv2.namedWindow(WIN)
        cv2.setMouseCallback(WIN, on_mouse)

    tick = 0
    fps, t_fps, n_fps = 0.0, time.time(), 0
    next_print = 0.0

    try:
        while True:
            got = cam.read()
            if got is None:
                if cam.ended:
                    break
                if cam.age() > CAMERA_TIMEOUT:
                    tracker.reset()
                    target.clear()
                time.sleep(0.001)
                if SHOW_WINDOW and (cv2.waitKey(1) & 0xFF == ord("q")):
                    break
                continue

            frame, stamp = got
            h, w = frame.shape[:2]
            cx_frame = w // 2
            tick += 1

            work = gamma.apply(frame)
            hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
            ui["hsv"] = hsv
            mask = color.mask(hsv) if color.enabled else np.zeros((h, w), np.uint8)

            # ---------- кандидаты ----------
            cands = []
            if tick % YOLO_EVERY == 0:
                dets = yolo_detect(model, work, imgsz, YOLO_CONF, dev_kw, 0, 0, w, h)
                cands += gate_yolo(dets, mask, color.enabled)

            tr = tracker.tr
            if tr is not None and tr.missed >= 1 and tick % ROI_EVERY == 0:
                # мяч только что пропал: ищем увеличенным кропом вокруг прогноза
                px, py = int(tr.kf.s[0]), int(tr.kf.s[1])
                half = ROI_SIZE // 2
                x1, y1 = max(px - half, 0), max(py - half, 0)
                x2, y2 = min(px + half, w), min(py + half, h)
                if x2 - x1 >= 40 and y2 - y1 >= 40:
                    roi = yolo_detect(model, work[y1:y2, x1:x2], ROI_IMGSZ, ROI_CONF,
                                      dev_kw, x1, y1, w, h)
                    cands += gate_yolo(roi, mask, color.enabled)

            if color.enabled:
                yolo_boxes = [c for c in cands if c["src"] == "yolo"]
                for b in color_candidates(mask):
                    if not inside_any(b, yolo_boxes):
                        cands.append(b)

            # ---------- трекинг ----------
            matched = tracker.step(stamp, cands)
            tr = tracker.tr

            if matched is not None and matched["src"] == "yolo" and matched["conf"] >= LEARN_CONF:
                color.learn(hsv, matched["cx"], matched["cy"], matched["rad"])

            if tr is None:
                target.clear()
            elif tr.confirmed and matched is not None:
                target.update(tr.kf.s[0], tr.r, tr.kf.s[2], stamp, cx_frame)

            # ---------- статистика ----------
            n_fps += 1
            now = time.time()
            if now - t_fps >= 1.0:
                fps = n_fps / (now - t_fps)
                n_fps, t_fps = 0, now

            if tr is None:
                mode = "SEARCH"
            elif not tr.confirmed:
                mode = "TENT"
            else:
                mode = "TRACK" if tr.missed == 0 else "COAST"

            if now >= next_print:
                e, r_ = sender.last
                tl = link.telemetry if link is not None else ""
                print(f"-> err={e:>5} r={r_:>3} {mode:6s} | {fps:4.1f} fps | "
                      f"gamma={gamma.g or 1.0:.2f} {tl}")
                next_print = now + 1.0

            # ---------- окно ----------
            if SHOW_WINDOW:
                view = frame.copy()
                e_val = sender.last[0]
                draw_hud(view, cands, tr, tracker.gate_radius() if tr else 0, color, fps, mode,
                         e_val if e_val != NF else 0)
                cv2.imshow(WIN, view)
                if show_mask:
                    cv2.imshow("mask", mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    color.reset()
                    tracker.reset()
                    print("Цвет сброшен на стандартный")
                elif key == ord("m"):
                    show_mask = not show_mask
                    if not show_mask:
                        cv2.destroyWindow("mask")
                elif key == ord("s"):
                    path = os.path.join(DATASET_DIR, f"{int(time.time() * 1000)}.jpg")
                    cv2.imwrite(path, frame)
                    print(f"Сохранён кадр: {path}")

    except KeyboardInterrupt:
        pass
    finally:
        sender.running = False
        time.sleep(0.05)
        if link is not None:
            link.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()