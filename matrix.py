import cv2
import mediapipe as mp
import numpy as np
import random
import time
import math


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

CAMARA_ID = 0

TIEMPO_LIMITE_OBJETIVO = 8.0
VELOCIDAD_ESCANEO = 34.0
VELOCIDAD_PERDIDA = 18.0

TAMANO_MINIMO_AGENTE = 75
TAMANO_MAXIMO_AGENTE = 125

COLOR_VERDE = (0, 255, 0)
COLOR_VERDE_OSCURO = (0, 90, 0)
COLOR_VERDE_CLARO = (170, 255, 170)
COLOR_AMARILLO = (0, 255, 255)
COLOR_ROJO = (0, 0, 255)
COLOR_NEGRO = (0, 0, 0)


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.65
)


# ============================================================
# CÁMARA
# ============================================================

cap = cv2.VideoCapture(CAMARA_ID)

if not cap.isOpened():
    raise RuntimeError("No fue posible abrir la cámara.")


# ============================================================
# VARIABLES DEL JUEGO
# ============================================================

progreso_escaneo = 0.0
nivel_amenaza = 0.0
puntuacion = 0

objetivo_x = 320
objetivo_y = 240
tamano_agente = 100

inicio_objetivo = time.time()
ultimo_tiempo = time.time()

estado_actual = "BUSCANDO"
mensaje_temporal = ""
fin_mensaje_temporal = 0.0

cursor_visible = False
cursor_x = 0
cursor_y = 0

columnas_lluvia = []


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def limitar(valor, minimo, maximo):
    return max(minimo, min(valor, maximo))


def calcular_distancia(p1, p2, ancho, alto):
    x1 = int(p1.x * ancho)
    y1 = int(p1.y * alto)

    x2 = int(p2.x * ancho)
    y2 = int(p2.y * alto)

    return math.hypot(x2 - x1, y2 - y1)


def texto_matrix(
    imagen,
    texto,
    posicion,
    escala=0.55,
    color=COLOR_VERDE,
    grosor=1
):
    x, y = posicion

    cv2.putText(
        imagen,
        texto,
        (x + 2, y + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        COLOR_NEGRO,
        grosor + 3,
        cv2.LINE_AA
    )

    cv2.putText(
        imagen,
        texto,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        color,
        grosor,
        cv2.LINE_AA
    )


def dibujar_barra(
    imagen,
    x,
    y,
    ancho,
    alto,
    porcentaje,
    etiqueta,
    color
):
    porcentaje = limitar(porcentaje, 0, 100)

    texto_matrix(
        imagen,
        f"{etiqueta}: {int(porcentaje)}%",
        (x, y - 8),
        0.45,
        COLOR_VERDE_CLARO,
        1
    )

    cv2.rectangle(
        imagen,
        (x, y),
        (x + ancho, y + alto),
        (10, 35, 10),
        cv2.FILLED
    )

    ancho_actual = int(ancho * porcentaje / 100)

    cv2.rectangle(
        imagen,
        (x, y),
        (x + ancho_actual, y + alto),
        color,
        cv2.FILLED
    )

    cv2.rectangle(
        imagen,
        (x, y),
        (x + ancho, y + alto),
        COLOR_VERDE,
        1
    )


def crear_columnas_lluvia(ancho):
    columnas_lluvia.clear()

    separacion = 22

    for x in range(0, ancho, separacion):
        columnas_lluvia.append({
            "x": x,
            "y": random.randint(-500, 0),
            "velocidad": random.randint(4, 11),
            "longitud": random.randint(4, 14)
        })


def dibujar_lluvia_matrix(imagen):
    alto, ancho, _ = imagen.shape

    if len(columnas_lluvia) == 0:
        crear_columnas_lluvia(ancho)

    caracteres = "01ABCDEFGHIJKLMNOPQRSTUVWXYZ#$%"

    capa = imagen.copy()

    for columna in columnas_lluvia:

        for i in range(columna["longitud"]):
            y = int(columna["y"] - i * 18)

            if 0 <= y < alto:
                caracter = random.choice(caracteres)

                brillo = max(
                    35,
                    210 - i * 17
                )

                cv2.putText(
                    capa,
                    caracter,
                    (columna["x"], y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, brillo, 0),
                    1,
                    cv2.LINE_AA
                )

        columna["y"] += columna["velocidad"]

        if columna["y"] - columna["longitud"] * 18 > alto:
            columna["y"] = random.randint(-300, -20)
            columna["velocidad"] = random.randint(4, 11)
            columna["longitud"] = random.randint(4, 14)

    cv2.addWeighted(
        capa,
        0.22,
        imagen,
        0.78,
        0,
        imagen
    )


def aplicar_tinte_matrix(imagen):
    capa_verde = np.zeros_like(imagen)

    capa_verde[:, :, 1] = imagen[:, :, 1]

    cv2.addWeighted(
        imagen,
        0.80,
        capa_verde,
        0.35,
        0,
        imagen
    )


def nueva_posicion_objetivo(ancho, alto):
    global objetivo_x
    global objetivo_y
    global tamano_agente
    global inicio_objetivo
    global progreso_escaneo
    global estado_actual

    margen_x = 150
    margen_superior = 150
    margen_inferior = 130

    tamano_agente = random.randint(
        TAMANO_MINIMO_AGENTE,
        TAMANO_MAXIMO_AGENTE
    )

    objetivo_x = random.randint(
        margen_x,
        max(margen_x + 1, ancho - margen_x)
    )

    objetivo_y = random.randint(
        margen_superior,
        max(margen_superior + 1, alto - margen_inferior)
    )

    progreso_escaneo = 0.0
    inicio_objetivo = time.time()
    estado_actual = "BUSCANDO"


def crear_mascara_agente(ancho, alto):
    mascara = np.zeros(
        (alto, ancho),
        dtype=np.uint8
    )

    escala = tamano_agente

    cabeza_centro = (
        objetivo_x,
        objetivo_y - int(escala * 0.48)
    )

    radio_cabeza_x = int(escala * 0.18)
    radio_cabeza_y = int(escala * 0.22)

    cv2.ellipse(
        mascara,
        cabeza_centro,
        (radio_cabeza_x, radio_cabeza_y),
        0,
        0,
        360,
        255,
        cv2.FILLED
    )

    torso = np.array([
        [
            objetivo_x - int(escala * 0.36),
            objetivo_y - int(escala * 0.20)
        ],
        [
            objetivo_x + int(escala * 0.36),
            objetivo_y - int(escala * 0.20)
        ],
        [
            objetivo_x + int(escala * 0.48),
            objetivo_y + int(escala * 0.58)
        ],
        [
            objetivo_x - int(escala * 0.48),
            objetivo_y + int(escala * 0.58)
        ]
    ], dtype=np.int32)

    cv2.fillPoly(
        mascara,
        [torso],
        255
    )

    brazo_izquierdo = np.array([
        [
            objetivo_x - int(escala * 0.34),
            objetivo_y - int(escala * 0.12)
        ],
        [
            objetivo_x - int(escala * 0.56),
            objetivo_y + int(escala * 0.50)
        ],
        [
            objetivo_x - int(escala * 0.43),
            objetivo_y + int(escala * 0.55)
        ],
        [
            objetivo_x - int(escala * 0.20),
            objetivo_y + int(escala * 0.04)
        ]
    ], dtype=np.int32)

    brazo_derecho = np.array([
        [
            objetivo_x + int(escala * 0.34),
            objetivo_y - int(escala * 0.12)
        ],
        [
            objetivo_x + int(escala * 0.56),
            objetivo_y + int(escala * 0.50)
        ],
        [
            objetivo_x + int(escala * 0.43),
            objetivo_y + int(escala * 0.55)
        ],
        [
            objetivo_x + int(escala * 0.20),
            objetivo_y + int(escala * 0.04)
        ]
    ], dtype=np.int32)

    cv2.fillPoly(
        mascara,
        [brazo_izquierdo, brazo_derecho],
        255
    )

    return mascara


def dibujar_agente(imagen, mascara):
    capa = np.zeros_like(imagen)

    capa[mascara > 0] = (0, 85, 0)

    cv2.addWeighted(
        imagen,
        1.0,
        capa,
        0.75,
        0,
        imagen
    )

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        imagen,
        contornos,
        -1,
        COLOR_VERDE,
        2
    )

    # Gafas del Agente
    escala = tamano_agente

    ojos_y = objetivo_y - int(escala * 0.50)

    cv2.rectangle(
        imagen,
        (
            objetivo_x - int(escala * 0.16),
            ojos_y - int(escala * 0.04)
        ),
        (
            objetivo_x - int(escala * 0.02),
            ojos_y + int(escala * 0.04)
        ),
        COLOR_NEGRO,
        cv2.FILLED
    )

    cv2.rectangle(
        imagen,
        (
            objetivo_x + int(escala * 0.02),
            ojos_y - int(escala * 0.04)
        ),
        (
            objetivo_x + int(escala * 0.16),
            ojos_y + int(escala * 0.04)
        ),
        COLOR_NEGRO,
        cv2.FILLED
    )

    cv2.line(
        imagen,
        (
            objetivo_x - int(escala * 0.02),
            ojos_y
        ),
        (
            objetivo_x + int(escala * 0.02),
            ojos_y
        ),
        COLOR_NEGRO,
        2
    )

    # Líneas de escaneo
    limite_superior = objetivo_y - int(escala * 0.72)
    limite_inferior = objetivo_y + int(escala * 0.58)

    posicion_scan = int(
        limite_superior
        + (
            limite_inferior - limite_superior
        ) * progreso_escaneo / 100
    )

    cv2.line(
        imagen,
        (
            objetivo_x - int(escala * 0.60),
            posicion_scan
        ),
        (
            objetivo_x + int(escala * 0.60),
            posicion_scan
        ),
        COLOR_VERDE_CLARO,
        2
    )

    # Ruido interno de la silueta
    for _ in range(15):
        ruido_x = random.randint(
            objetivo_x - int(escala * 0.45),
            objetivo_x + int(escala * 0.45)
        )

        ruido_y = random.randint(
            objetivo_y - int(escala * 0.65),
            objetivo_y + int(escala * 0.55)
        )

        if (
            0 <= ruido_x < mascara.shape[1]
            and 0 <= ruido_y < mascara.shape[0]
            and mascara[ruido_y, ruido_x] > 0
        ):
            longitud = random.randint(4, 20)

            cv2.line(
                imagen,
                (ruido_x, ruido_y),
                (ruido_x + longitud, ruido_y),
                (0, random.randint(80, 240), 0),
                1
            )

    texto_matrix(
        imagen,
        "SEÑAL DE AGENTE",
        (
            objetivo_x - int(escala * 0.55),
            objetivo_y + int(escala * 0.82)
        ),
        0.42,
        COLOR_VERDE_CLARO,
        1
    )


def cursor_dentro_objetivo(mascara, x, y):
    alto, ancho = mascara.shape

    if x < 0 or x >= ancho:
        return False

    if y < 0 or y >= alto:
        return False

    return mascara[y, x] > 0


def aplicar_glitch(imagen, intensidad):
    alto, ancho, _ = imagen.shape

    cantidad = int(1 + intensidad / 15)

    for _ in range(cantidad):

        if random.random() > intensidad / 100:
            continue

        fila_inicio = random.randint(0, alto - 10)
        grosor = random.randint(4, 25)
        fila_fin = min(alto, fila_inicio + grosor)

        desplazamiento = random.randint(-25, 25)

        fragmento = imagen[
            fila_inicio:fila_fin,
            :
        ].copy()

        matriz = np.float32([
            [1, 0, desplazamiento],
            [0, 1, 0]
        ])

        fragmento = cv2.warpAffine(
            fragmento,
            matriz,
            (ancho, fila_fin - fila_inicio)
        )

        imagen[
            fila_inicio:fila_fin,
            :
        ] = fragmento


def establecer_mensaje(texto, duracion=1.5):
    global mensaje_temporal
    global fin_mensaje_temporal

    mensaje_temporal = texto
    fin_mensaje_temporal = time.time() + duracion


# ============================================================
# BUCLE PRINCIPAL
# ============================================================

primer_frame = True

while cap.isOpened():

    correcto, frame = cap.read()

    if not correcto:
        print("No fue posible capturar el fotograma.")
        break

    frame = cv2.flip(frame, 1)

    alto, ancho, _ = frame.shape

    if primer_frame:
        nueva_posicion_objetivo(ancho, alto)
        crear_columnas_lluvia(ancho)
        primer_frame = False

    tiempo_actual = time.time()
    delta_time = tiempo_actual - ultimo_tiempo
    ultimo_tiempo = tiempo_actual

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    resultados = hands.process(rgb_frame)

    cursor_visible = False

    # --------------------------------------------------------
    # DETECCIÓN DE LA MANO
    # --------------------------------------------------------

    if resultados.multi_hand_landmarks:

        mano = resultados.multi_hand_landmarks[0]

        indice = mano.landmark[8]
        pulgar = mano.landmark[4]

        cursor_x = int(indice.x * ancho)
        cursor_y = int(indice.y * alto)

        cursor_visible = True

        distancia_pinza = calcular_distancia(
            pulgar,
            indice,
            ancho,
            alto
        )

        # Cursor más pequeño al cerrar la pinza
        radio_cursor = int(
            limitar(distancia_pinza * 0.10, 8, 20)
        )

    else:
        radio_cursor = 12

    # --------------------------------------------------------
    # CREACIÓN DEL OBJETIVO
    # --------------------------------------------------------

    mascara_agente = crear_mascara_agente(
        ancho,
        alto
    )

    rastreando = False

    if cursor_visible:
        rastreando = cursor_dentro_objetivo(
            mascara_agente,
            cursor_x,
            cursor_y
        )

    # --------------------------------------------------------
    # ACTUALIZACIÓN DEL ESCANEO
    # --------------------------------------------------------

    if rastreando:

        progreso_escaneo += VELOCIDAD_ESCANEO * delta_time
        estado_actual = "RASTREANDO"

    else:

        progreso_escaneo -= VELOCIDAD_PERDIDA * delta_time

        if cursor_visible:
            estado_actual = "OBJETIVO PERDIDO"
        else:
            estado_actual = "SEÑAL DE MANO PERDIDA"

    progreso_escaneo = limitar(
        progreso_escaneo,
        0,
        100
    )

    tiempo_transcurrido = (
        tiempo_actual - inicio_objetivo
    )

    tiempo_restante = max(
        0,
        TIEMPO_LIMITE_OBJETIVO - tiempo_transcurrido
    )

    # --------------------------------------------------------
    # OBJETIVO COMPLETADO
    # --------------------------------------------------------

    if progreso_escaneo >= 100:

        puntuacion += 1
        nivel_amenaza -= 12

        nivel_amenaza = limitar(
            nivel_amenaza,
            0,
            100
        )

        establecer_mensaje(
            "RASTREO COMPLETADO",
            1.2
        )

        nueva_posicion_objetivo(
            ancho,
            alto
        )

    # --------------------------------------------------------
    # OBJETIVO ESCAPÓ
    # --------------------------------------------------------

    elif tiempo_restante <= 0:

        nivel_amenaza += 22

        nivel_amenaza = limitar(
            nivel_amenaza,
            0,
            100
        )

        establecer_mensaje(
            "CONEXIÓN PERDIDA",
            1.5
        )

        nueva_posicion_objetivo(
            ancho,
            alto
        )

    # --------------------------------------------------------
    # EFECTOS VISUALES
    # --------------------------------------------------------

    aplicar_tinte_matrix(frame)

    dibujar_lluvia_matrix(frame)

    dibujar_agente(
        frame,
        mascara_agente
    )

    # --------------------------------------------------------
    # CURSOR DE LA MANO
    # --------------------------------------------------------

    if cursor_visible:

        color_cursor = (
            COLOR_VERDE_CLARO
            if rastreando
            else COLOR_AMARILLO
        )

        cv2.circle(
            frame,
            (cursor_x, cursor_y),
            radio_cursor + 7,
            color_cursor,
            1
        )

        cv2.circle(
            frame,
            (cursor_x, cursor_y),
            radio_cursor,
            color_cursor,
            2
        )

        cv2.line(
            frame,
            (cursor_x - 25, cursor_y),
            (cursor_x + 25, cursor_y),
            color_cursor,
            1
        )

        cv2.line(
            frame,
            (cursor_x, cursor_y - 25),
            (cursor_x, cursor_y + 25),
            color_cursor,
            1
        )

    # --------------------------------------------------------
    # HUD
    # --------------------------------------------------------

    cv2.rectangle(
        frame,
        (15, 15),
        (360, 205),
        (0, 20, 0),
        cv2.FILLED
    )

    cv2.rectangle(
        frame,
        (15, 15),
        (360, 205),
        COLOR_VERDE,
        1
    )

    texto_matrix(
        frame,
        "SISTEMA DE VIGILANCIA MATRIX",
        (30, 45),
        0.55,
        COLOR_VERDE_CLARO,
        1
    )

    texto_matrix(
        frame,
        f"ESTADO: {estado_actual}",
        (30, 75),
        0.46,
        COLOR_VERDE,
        1
    )

    texto_matrix(
        frame,
        f"AGENTES RASTREADOS: {puntuacion}",
        (30, 102),
        0.46,
        COLOR_VERDE,
        1
    )

    texto_matrix(
        frame,
        f"TEMPORIZADOR DE FUGA: {tiempo_restante:04.1f}",
        (30, 129),
        0.46,
        (
            COLOR_ROJO
            if tiempo_restante < 2.5
            else COLOR_VERDE
        ),
        1
    )

    dibujar_barra(
        frame,
        30,
        155,
        300,
        14,
        progreso_escaneo,
        "RASTREO",
        COLOR_VERDE
    )

    dibujar_barra(
        frame,
        ancho - 290,
        52,
        250,
        14,
        nivel_amenaza,
        "NIVEL DE AMENAZA",
        (
            COLOR_ROJO
            if nivel_amenaza >= 65
            else COLOR_AMARILLO
        )
    )

    texto_matrix(
        frame,
        "MUEVE EL DEDO ÍNDICE SOBRE EL OBJETIVO",
        (ancho - 365, alto - 48),
        0.43,
        COLOR_VERDE_CLARO,
        1
    )

    texto_matrix(
        frame,
        "ESC / Q: DESCONECTAR",
        (ancho - 260, alto - 20),
        0.42,
        COLOR_VERDE,
        1
    )

    # --------------------------------------------------------
    # MENSAJE CENTRAL
    # --------------------------------------------------------

    if tiempo_actual < fin_mensaje_temporal:

        tamano_texto, _ = cv2.getTextSize(
            mensaje_temporal,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            2
        )

        texto_x = int(
            ancho / 2 - tamano_texto[0] / 2
        )

        texto_matrix(
            frame,
            mensaje_temporal,
            (texto_x, 80),
            0.85,
            (
                COLOR_ROJO
                if "PERDIDA" in mensaje_temporal or "PERDIDO" in mensaje_temporal
                else COLOR_VERDE_CLARO
            ),
            2
        )

    # --------------------------------------------------------
    # DERROTA
    # --------------------------------------------------------

    if nivel_amenaza >= 100:

        capa_derrota = frame.copy()

        cv2.rectangle(
            capa_derrota,
            (0, 0),
            (ancho, alto),
            (0, 0, 0),
            cv2.FILLED
        )

        cv2.addWeighted(
            capa_derrota,
            0.70,
            frame,
            0.30,
            0,
            frame
        )

        texto_matrix(
            frame,
            "ACCESO DE AGENTE CONCEDIDO",
            (
                int(ancho / 2) - 240,
                int(alto / 2)
            ),
            1.0,
            COLOR_ROJO,
            3
        )

        texto_matrix(
            frame,
            "CONEXIÓN TERMINADA",
            (
                int(ancho / 2) - 170,
                int(alto / 2) + 50
            ),
            0.75,
            COLOR_ROJO,
            2
        )

    aplicar_glitch(
        frame,
        nivel_amenaza
    )

    # --------------------------------------------------------
    # MOSTRAR VENTANA
    # --------------------------------------------------------

    cv2.imshow(
        "MATRIX // RASTREO DE AGENTE",
        frame
    )

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == 27 or tecla == ord("q"):
        break

    if nivel_amenaza >= 100:
        time.sleep(2)
        break


# ============================================================
# CIERRE
# ============================================================

cap.release()
hands.close()
cv2.destroyAllWindows()