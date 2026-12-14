/*
 * TennisBot Car — управление машинкой (Arduino IDE)
 * =====================================================
 * Протокол от Python (TennisBot_v5, Sender ~60 Гц):
 *     "<err_x>,<radius>\n"      err_x = смещение мяча от центра кадра в px
 *                                (+) правее, (-) левее;  "1488,0" = мяч не найден
 * Ответ телеметрии обратно (Python печатает строки "T,..."):
 *     "T,<режим>,<err>,<r>\n"   раз в ~300 мс
 *
 * Логика:
 *  SEARCH — медленное вращение вокруг своей оси, пока нет мяча. Направление
 *           берётся по знаку последней ошибки; SPIN_FLIP_MS — автосмена стороны.
 *  TRACK  — P-регулятор по err_x со сглаживанием:
 *           - EMA-фильтр ошибки (убирает дёргание детекции между кадрами);
 *           - мёртвая зона DEADBAND (около центра не крутим, едем прямо);
 *           - SLEW_MAX — ограничение скорости изменения руления, поэтому
 *             колёса всегда плавно разгоняются/тормозят, а не прыгают.
 *  Оба колеса всегда вперёд: L = BASE + steer, R = BASE - steer (steer знаковый).
 */

// ---------------- Пины ----------------
const uint8_t PIN_SPEED_L = 5;   // PWM скорости левого мотора
const uint8_t PIN_DIR_L   = 4;   // направление левого
const uint8_t PIN_SPEED_R = 6;   // PWM правого
const uint8_t PIN_DIR_R   = 7;   // направление правого
const uint8_t PIN_LED     = 13;

// Направление "вперёд" на уровне DIR-пина. Если мотор стоит назад —
// поменяй LOW/HIGH здесь, а не в функциях setL/setR:
const uint8_t FWD_L = HIGH, REV_L = LOW;   // левый мотор
const uint8_t FWD_R = HIGH, REV_R = LOW;   // правый мотор

// ---------------- Настройки поиска ----------------
int  SPIN_SPEED    = 90;          // медленное вращение вокруг своей оси (0..255)
unsigned long SPIN_FLIP_MS = 3000;  // нет мяча дольше — меняем направление вращения
unsigned long spinFlipAt = 0;

// ---------------- Настройки преследования ----------------
int  BASE_SPEED   = 170;           // скорость обоих колёс при err=0 (зазор от 255)
int  DIFF_MAX     = 90;            // макс. steer у края кадра
const int HALF_FIELD_PX = 320;     // половина ширины кадра Python (640/2)
int    MIN_WHEEL   = 40;           // min скорость колеса (не задний ход)

// Сглаживание и плавность:
float  EMA_A       = 0.35f;        // коэффициент EMA ошибки (0..1, меньше — плавнее)
int    DEADBAND   = 18;            // px около центра, где не крутим (едем прямо)
uint8_t SLEW_MAX   = 6;             // макс. изменение steer за один шаг (~60 Гц)

unsigned long LOST_TIMEOUT_MS = 500; // тишина на линии дольше — считаем потерей
const int NF = 1488;               // sentinel "мяч не найден" от Python

// ---------------- Состояние ----------------
enum State { TRACK, SEARCH };
State state = SEARCH;

int errX   = 0;             // последняя ошибка по X (px)
int lastGoodErr = 0;        // последняя ошибка при найденном мяче (для спина)
int radius = 0;             // радиус мяча (px), для телеметрии/HUD
unsigned long lastRxMs = 0; // время последнего пакета
int spinDir  = -1;          // направление вращения при поиске (+/-)
float errF   = 0;           // сглаженная ошибка (EMA)
bool  filterValid = false;  // EMA инициализирована?
int steer    = 0;           // текущее руление (-DIFF_MAX..+DIFF_MAX), slew-лимит

void spinDirReset(int dir) { spinDir = dir; }

char lineBuf[24];
uint8_t bufLen = 0;
unsigned long nextTelemMs = 0;

// ---------------- Моторы ----------------
void setL(int s) {            // signed speed -255..255
    if (s >= 0) { digitalWrite(PIN_DIR_L, FWD_L); analogWrite(PIN_SPEED_L, s); }
    else        { digitalWrite(PIN_DIR_L, REV_L); analogWrite(PIN_SPEED_L, -s); }
}
void setR(int s) {
    if (s >= 0) { digitalWrite(PIN_DIR_R, FWD_R); analogWrite(PIN_SPEED_R, s); }
    else        { digitalWrite(PIN_DIR_R, REV_R); analogWrite(PIN_SPEED_R, -s); }
}

void stopAll() { setL(0); setR(0); }

// ---------------- Парсер ----------------
bool parseLine(char *buf) {
    int e, r;
    if (sscanf(buf, "%d,%d", &e, &r) != 2) return false;
    if (abs(e) > 3000 || abs(r) > 1000)   return false; // мусор в буфере
    errX = e; radius = r;
    lastRxMs = millis();

    // EMA-фильтр по каждому пакету (~60 Гц) — главное лекарство от "дёргано"
    if (e != NF && abs(e) < HALF_FIELD_PX + 200) {
        errF += EMA_A * ((float)e - errF);   // errF = errF*(1-a) + e*a
        filterValid = true;
        lastGoodErr = e;                     // сырое значение — для спина
    } else if (!filterValid && abs(e) < HALF_FIELD_PX + 200) {
        errF = e;                            // первый пакет после поиска
        filterValid = true;
    }
    return true;
}

void feedChar(char c) {
    if (c == '\n' || bufLen >= sizeof(lineBuf) - 1) {
        lineBuf[bufLen] = '\0';
        parseLine(lineBuf);
        bufLen = 0;
    } else if (c != '\r') {
        lineBuf[bufLen++] = c;
    }
}

// ---------------- Логика движения ----------------
int targetSteer() {
    // знаковое руление: мяч правее (e>0) → steer > 0 → левое колесо быстрее
    float e = errF;
    int ae = (int)(abs(e));                       // |e| после EMA
    if (ae <= DEADBAND) return 0;                 // мёртвая зона — едем прямо
    if (ae > HALF_FIELD_PX) ae = HALF_FIELD_PX;   // обрезка по границе кадра
    int s = map(ae, DEADBAND, HALF_FIELD_PX, 0, DIFF_MAX);
    return (e < 0) ? -s : +s;
}

void applyMotors() {
    unsigned long now = millis();
    bool lostByTimeout = (now - lastRxMs) > LOST_TIMEOUT_MS;

    if (state == TRACK && (errX >= NF || lostByTimeout)) {
        // потеряли мяч → в поиск, направление по последней ошибке
        int base = (abs(lastGoodErr) < HALF_FIELD_PX + 200) ? lastGoodErr : errX;
        spinDirReset(base > 0 ? +1 : -1);         // крутимся туда, где теряли мяч
        state    = SEARCH;
        spinFlipAt = now + SPIN_FLIP_MS;
        filterValid = false;                      // сброс фильтра при повторе
        steer = 0;
    }

    if (state == TRACK) {
        int target = targetSteer();

        // slew-лимит: steer меняется не больше SLEW_MAX за цикл → плавные ходы
        if      (target > steer + (int)SLEW_MAX) steer += SLEW_MAX;
        else if (target < steer - (int)SLEW_MAX) steer -= SLEW_MAX;
        else                                     steer  = target;

        int leftSpeed  = constrain(BASE_SPEED + steer, MIN_WHEEL, 255);
        int rightSpeed = constrain(BASE_SPEED - steer, MIN_WHEEL, 255);
        setL(leftSpeed);
        setR(rightSpeed);
    } else { // SEARCH — медленное вращение вокруг своей оси
        if (now >= spinFlipAt) {                 // крутимся слишком долго — меняем сторону
            spinDir = -spinDir;
            spinFlipAt = now + SPIN_FLIP_MS;
        }
        int s = SPIN_SPEED;
        setL(spinDir > 0 ?  s : -s);             // вращение на месте
        setR(spinDir > 0 ? -s :  s);
    }
}

// ---------------- setup / loop ----------------
void setup() {
  Serial.begin(115200);
  pinMode(PIN_SPEED_L, OUTPUT); pinMode(PIN_DIR_L, OUTPUT);
  pinMode(PIN_SPEED_R, OUTPUT); pinMode(PIN_DIR_R, OUTPUT);
  pinMode(PIN_LED, OUTPUT);
  stopAll();
}

void loop() {
    // 1) приём
    while (Serial.available() > 0) feedChar(Serial.read());

    unsigned long now = millis();   // единый снимок времени на весь цикл

    // 2) SEARCH -> TRACK при первом нормальном измерении
    if (state == SEARCH && errX != NF && (now - lastRxMs) < LOST_TIMEOUT_MS) {
        state = TRACK;
    }

    applyMotors();

    // 3) LED и телеметрия (Python печатает "T,..." в консоль)
    digitalWrite(PIN_LED, state == TRACK ? HIGH : LOW);
    if (now >= nextTelemMs) {
        char tbuf[24];
        snprintf(tbuf, sizeof(tbuf), "T,%s,%d,%d\n",
                 state == TRACK ? "track" : "search", errX, radius);
        Serial.print(tbuf);
        nextTelemMs = now + 300;
    }
}