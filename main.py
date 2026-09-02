import sys
import os
import time
import cv2
import math
import random
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from rich.console import Console
from rich.text import Text
from rich.panel import Panel

console = Console()

img_peace = cv2.imread('img/peace.png')
img_angry = cv2.imread('img/angry.png')

base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

LOGO_ART = r"""[bold green]
▀█▀ █▀█ ▄▀█ █▄▀ █ █▄ █ █▀▀ █▄▀ ▄▀█ █   █
 █  █▀▄ █▀█ █ █ █ █ ▀█ █▄█ █ █ █▀█ █▄▄ █
[/bold green]"""

HANDS_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (2, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]

def place_image_direct(backround, overlay, x, y, size=(100, 100)):
    if overlay is None:
        return backround

    overlay_resized = cv2.resize(overlay, size)
    h_bg, w_bg, _ = backround.shape
    h_ol, w_ol, _ = overlay_resized.shape

    x1, x2 = max(0, x), min(w_bg, x + w_ol)
    y1, y2 = max(0, y), min(h_bg, y + h_ol)

    ol_x1 = max(0, -x)
    ol_x2 = ol_x1 + (x2 - x1)
    ol_y1 = max(0, -y)
    ol_y2 = ol_y1 + (y2 - y1)

    if x1 < x2 and y1 < y2:
        backround[y1:y2, x1:x2] = overlay_resized[ol_y1:ol_y2, ol_x1:ol_x2]

    return backround

confetti_particles = []
celebrate_start_time = 0
celebrate_duration = 2.5

def create_confetti(frame_w, frame_h, count=80):
    particles = []
    color = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), 
        (0, 255, 255), (255, 255, 0), (255, 0, 255)
    ]
    for _ in range(count):
        particles.append({
            'x': random.randint(0, frame_w),
            'y': random.randint(-frame_w, 0),
            'size': random.randint(5, 10),
            'color': random.choice(color),
            'speed_y': random.randint(4, 10),
            'speed_x': random.randint(-2, 2)
        })
    return particles

def draw_confetti(frame, particles):
    h, w, _ = frame.shape
    for p in particles:
        p['y'] += p['speed_y']
        p['x'] += p['speed_x']

        if p['y'] > h:
            p['y'] = random.randint(-50, -10)
            p['x'] = random.randint(0, w)

        cv2.circle(frame, (p['x'], p['y']), p['size'], p['color'], cv2.FILLED)

def check_open_finger(landmarks, hand_label = None):
    status = []

    tips_ids = [8, 12, 16, 20]
    pips_ids = [7, 11, 15, 19]

    if hand_label:
        if hand_label == 'Right':
            if landmarks[4].x >= landmarks[2].x:
                status.append(1)
            else:
                status.append(0)
        else:
            if landmarks[4].x <= landmarks[2].x:
                status.append(1)
            else:
                status.append(0)

    for tip, pip in zip(tips_ids, pips_ids):
        if landmarks[tip].y <= landmarks[pip].y:
            status.append(1)
        else:
            status.append(0)

    return status

def mode_besic_image(frame, detection_result):
    if not detection_result.hand_landmarks:
        return frame

    h, w, _= frame.shape

    for hand_landmarks in detection_result.hand_landmarks:
        pixel_points = []
        for landmark in hand_landmarks:
            px = int(landmark.x * w)
            py = int(landmark.y * h)
            pixel_points.append((px, py))
        
            cv2.circle(frame, (px, py), 5, (0, 255, 0), cv2.FILLED)
        
        for connection in HANDS_CONNECTIONS:
            start_idx = connection[0]
            end_idx = connection[1]
            cv2.line(frame, pixel_points[start_idx], pixel_points[end_idx], (255, 0, 0,), 2)

    return frame

def mode_gesture_image(frame, detection_result):
    frame = mode_besic_image(frame, detection_result)

    if not detection_result.hand_landmarks:
        return frame

    h, w, _ = frame.shape

    for hand_landmarks in detection_result.hand_landmarks:
        finger_status = check_open_finger(hand_landmarks)

        if finger_status == [1, 1, 0, 0]:
            frame = place_image_direct(frame, img_peace, 20, 20)
        elif finger_status == [0, 0, 0, 0]:
            frame = place_image_direct(frame, img_angry, 20, 20)

    return frame

def mode_count_finger(frame, detection_result):
    frame = mode_besic_image(frame, detection_result)

    if not detection_result.hand_landmarks:
        return frame

    total_finger_all = 0

    if detection_result.hand_landmarks:
        for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
            hand_label = "Right"
            if detection_result.handedness and idx < len(detection_result.handedness):
                hand_label = detection_result.handedness[idx][0].category_name

            finger_status = check_open_finger(hand_landmarks, hand_label)
            total_finger = finger_status.count(1)
            total_finger_all += total_finger

    h, w, _ = frame.shape

    cv2.putText(frame, str(total_finger_all), (40, 60), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 255, 0), 4)

    return frame

canvas = None
prev_x, prev_y = 0, 0

def mode_air_canvas(frame, detection_result):
    global canvas, prev_x, prev_y

    h, w, c = frame.shape

    if canvas is None or canvas.shape != frame.shape:
        canvas = np.zeros((h, w, c), dtype=np.uint8)

    frame = mode_besic_image(frame, detection_result)

    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            finger_status = check_open_finger(hand_landmarks)

            curr_x = int(hand_landmarks[8].x * w)
            curr_y = int(hand_landmarks[8].y * h)

            if finger_status == [1, 0, 0, 0]:
                cv2.circle(frame, (curr_x, curr_y), 8, (0, 0, 255), cv2.FILLED)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = curr_x, curr_y

                cv2.line(canvas, (prev_x, prev_y), (curr_x, curr_y), (0, 0, 255), 5)
                prev_x, prev_y = curr_x, curr_y
            elif finger_status == [1, 1, 1, 1]:
                canvas = np.zeros((h, w, c), dtype=np.uint8)
                prev_x, prev_y = 0, 0
            else:
                prev_x, prev_y = 0, 0

    else:
        prev_x, prev_y = 0, 0

    frame = cv2.addWeighted(frame, 1, canvas, 0.8, 0)

    cv2.putText(frame, "Angkat Telunjuk: Gambar | Buka Semua Jari: Hapus", (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

    return frame

puzzle_state = "Unsolved"
puzzle_piece = []
puzzle_initialized = False
selected_piece = None

def init_puzzle(image_path, frame_w, frame_h):
    global puzzle_piece, puzzle_initialized

    img = cv2.imread(image_path)
    if img is None:
        img = np.zeros((300, 300), dtype=np.uint8)
        cv2.putText(img, "PUZZLE", (50, 160), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
    else:
        img = cv2.resize(img, (300, 300))

    puzzle_piece = []
    piece_h, piece_w = 100, 100

    start_target_x = (frame_w // 2) - 150
    start_target_y = (frame_h // 2) - 150

    positions = [
        (15, 40),   (15, 180),  (15, 320),   # 3 Keping di Sisi Kiri
        (525, 40),  (525, 180), (525, 320),  # 3 Keping di Sisi Kanan
        (130, 370), (270, 370), (410, 370)   # 3 Keping di Bawah Bingkai (Y=370, Aman < 480)
    ]

    random.shuffle(positions)

    idx = 0
    for r in range(3):
        for c in range(3):
            crop = img[r*piece_h:(r+1)*piece_h, c*piece_w:(c+1)*piece_w]

            target_x = start_target_x + (c * piece_w)
            target_y = start_target_y + (r * piece_h)

            puzzle_piece.append({
                'img': crop,
                'x': positions[idx][0],
                'y': positions[idx][1],
                'target_x': target_x,
                'target_y': target_y,
                'w': piece_w,
                'h': piece_h,
                'locked': False,
            })
            idx += 1

    puzzle_initialized = True

def mode_puzzle(frame, detection_result):
    global puzzle_piece, puzzle_initialized, selected_piece, celebrate_duration, celebrate_start_time, confetti_particles, puzzle_state

    h, w, _ = frame.shape

    if not puzzle_initialized:
        init_puzzle('img/puzzle.png', w, h)

    frame = mode_besic_image(frame, detection_result)

    if puzzle_state == "Unsolved":
        start_target_x = (w // 2) - 150
        start_target_y = (h // 2) - 150
        cv2.rectangle(frame, (start_target_x, start_target_y), (start_target_x + 300, start_target_y + 300), (255, 255, 255), 2)

        cursor_x, cursor_y = 0, 0
        is_pinching = False

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                thumb_x, thumb_y = int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h)
                index_x, index_y = int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)

                cursor_x, cursor_y = (thumb_x + index_x) // 2, (thumb_y + index_y) // 2

                distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

                if distance < 35:
                    is_pinching = True
                    cv2.circle(frame, (cursor_x, cursor_y), 10, (0, 255, 0), cv2.FILLED)
                else:
                    cv2.circle(frame, (cursor_x, cursor_y), 10, (0, 255, 0), cv2.FILLED)

        if is_pinching:
            if selected_piece is None:
                for piece in puzzle_piece:
                    if not piece['locked']:
                        if (piece['x'] < cursor_x < piece['x'] + piece['w']) and (piece['y'] < cursor_y < piece['y'] + piece['h']):
                            selected_piece = piece
                            break
            else:
                selected_piece['x'] = cursor_x - (selected_piece['w'] // 2)
                selected_piece['y'] = cursor_y - (selected_piece['h'] // 2)
        else:
            if selected_piece is not None:
                dist_to_target = math.hypot(selected_piece['x'] - selected_piece['target_x'], selected_piece['y'] - selected_piece['target_y'])

                if dist_to_target < 40:
                    selected_piece['x'] = selected_piece['target_x']
                    selected_piece['y'] = selected_piece['target_y']
                    selected_piece['locked'] = True

                selected_piece = None

        all_locked = True
        for piece in puzzle_piece:
            frame = place_image_direct(frame, piece['img'], piece['x'], piece['y'], size=(piece['w'], piece['h']))

            color = (0, 255, 0) if piece['locked'] else (0, 0, 255)
            cv2.rectangle(frame, (piece['x'], piece['y']), (piece['x'] + piece['w'], piece['y'] + piece['h']), color, 2)

            if not piece['locked']:
                all_locked = False

        if all_locked:
            puzzle_state = "Solved"
            celebrate_start_time = time.time()
            confetti_particles = create_confetti(w, h, 100)
            cv2.putText(frame, "PUZZLE SELESAI!", (w // 2 - 140, h - 50), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

        cv2.putText(frame, "Cubit (Jempol + Telunjuk) untuk Drag Kepingan", (10, 30), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
    elif puzzle_state == "Solved":
        draw_confetti(frame, confetti_particles)

        cv2.putText(frame, "Puzzle Terselesaikan!", (w // 2 - 160, h //2), cv2.FONT_HERSHEY_COMPLEX, 1.2, (0, 255, 0), 3)

        elapsed = time.time() - celebrate_start_time
        if elapsed >= celebrate_duration:
            init_puzzle("img/puzzle.png", w, h)
            puzzle_state = "Unsolved"

    return frame

quiz_state = "Playing"
quiz_initialized = False
quiz_items = []
soal = None
selected_item = None

def init_quiz(frame_w, frame_h):
    global quiz_items, quiz_initialized, soal

    soal = None
    quiz_items = []

    numA = random.randint(1, 10)
    numB = random.randint(1, 10)
    jawaban = numA + numB

    soal = {"text":f"{numA} + {numB} =", "target_x": frame_w // 2 - 50, "target_y": 150, "correct_val": jawaban}

    options = [
        jawaban,
        jawaban + random.choice([-3, -2, -1, 1, 2, 3]),
        jawaban + random.choice([-5, -4, 4, 5]),
    ]

    position_x = [120, 280, 440]

    random.shuffle(position_x)

    for i, opt in enumerate(options):
        img_box = np.zeros((80, 80, 3), dtype=np.uint8)
        img_box[:] = (200, 100, 50)

        text_size = cv2.getTextSize(str(opt), cv2.FONT_HERSHEY_COMPLEX, 1, 2)[0]
        text_x = (80 - text_size[0]) // 2
        text_Y = (80 + text_size[1]) // 2
        cv2.putText(img_box, str(opt), (text_x, text_Y), cv2.FONT_HERSHEY_COMPLEX, 1.2, (255, 255, 255), 2)

        quiz_items.append({
            'img': img_box,
            'val': opt,
            'x': position_x[i],
            'y': 360,
            'start_x': position_x[i],
            'start_y': 360,
            'target_x': soal['target_x'],
            'target_y': soal['target_y'],
            'is_correct': opt == soal['correct_val'],
            'w': 80,
            'h': 80,
            'locked': False
        })

    quiz_initialized = True

def mode_math_quiz(frame, detection_result):
    global quiz_items, quiz_initialized, selected_item, soal, confetti_particles, quiz_state, celebrate_start_time, celebrate_duration

    h, w, _ = frame.shape
    if not quiz_initialized:
        init_quiz(w, h)

    frame = mode_besic_image(frame, detection_result)

    if quiz_state == "Playing":
        (text_w, text_h), baseline = cv2.getTextSize(soal['text'], cv2.FONT_HERSHEY_COMPLEX, 1, 2)
        cv2.putText(frame, soal['text'], (int((w - text_w) / 2), 100), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        target_x, target_y = w // 2 - 50, 150
        cv2.rectangle(frame, (target_x, target_y), (target_x + 80, target_y + 80), (255, 255, 0), 2)

        cursor_x, cursor_y = 0, 0
        is_pinching = False

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                thumb = (int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h))
                index = (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h))
                cursor_x, cursor_y = (thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2

                if math.hypot(index[0] - thumb[0], index[1] - thumb[1]) < 35:
                    is_pinching = True
                    cv2.circle(frame, (cursor_x, cursor_y), 8, (0, 255, 0), cv2.FILLED)

        if is_pinching:
            if selected_item is None:
                for item in quiz_items:
                    if not item['locked']:
                        if (item['x'] < cursor_x < item['x'] + item['w']) and (item['y'] < cursor_y < item['y'] + item['h']):
                            selected_item = item
                            break
            else:
                selected_item['x'] = cursor_x - (selected_item['w'] // 2)
                selected_item['y'] = cursor_y - (selected_item['h'] // 2)
        else:
            if selected_item is not None:
                dist = math.hypot(selected_item['x'] - selected_item['target_x'], selected_item['y'] - selected_item['target_y'])

                if dist < 50:
                    if selected_item['is_correct']:
                        selected_item['x'] = selected_item['target_x']
                        selected_item['y'] = selected_item['target_y']
                        selected_item['locked'] = True

                        quiz_state = "Celebrate"
                        celebrate_start_time = time.time()
                        confetti_particles = create_confetti(w, h, count=100)
                    else:
                        selected_item['x'] = selected_item['start_x']
                        selected_item['y'] = selected_item['start_y']

                selected_item = None

        for item in quiz_items:
            frame = place_image_direct(frame, item['img'], item['x'], item['y'], size=(item['w'], item['h']))
            color = (0, 255, 0) if item['locked'] else (255, 0, 0)
            cv2.rectangle(frame, (item['x'], item['y']), (item['x'] + item['w'], item['y'] + item['h']), color, 2)
    elif quiz_state == 'Celebrate':
        draw_confetti(frame, confetti_particles)

        cv2.putText(frame, "JAWABAN BENAR!", (w // 2 - 160, h //2), cv2.FONT_HERSHEY_COMPLEX, 1.2, (0, 255, 0), 3)

        elapsed = time.time() - celebrate_start_time
        if elapsed >= celebrate_duration:
            init_quiz(w, h)
            quiz_state = "Playing"

    return frame

def run_camera(mode):
    cap = cv2.VideoCapture(0)

    console.print("[bold yellow]Membuka Webcam... Tekan 'q' pada jendela kamera untuk kembali ke menu.[/bold yellow]")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print('[bold red]Kamera Tidak Ditemukan[/bold red]')
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            timestamp_ms = int(time.time() * 1000)

            detection_result = detector.detect_for_video(mp_image, timestamp_ms)

            if mode == '1':
                frame = mode_besic_image(frame, detection_result)
            elif mode == '2':
                frame = mode_gesture_image(frame, detection_result)
            elif mode == '3':
                frame = mode_count_finger(frame, detection_result)
            elif mode == '4':
                frame = mode_air_canvas(frame, detection_result)
            elif mode == '5':
                frame = mode_puzzle(frame, detection_result)
            elif mode == '6':
                frame = mode_math_quiz(frame, detection_result)

            cv2.imshow("Finger Tracker", frame)

            if cv2.waitKey(2) & 0xff == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

def main_menu():
    global puzzle_initialized, quiz_initialized

    try:
        while True:
            os.system('cls' if os.name == 'nt' else 'clear')

            console.print(LOGO_ART)

            menu_text = (
                "[cyan]Pilih fitur yang ingin dijalankan:[/cyan] \n"
                "[cyan] [1] Basic Finger Tracking[/cyan] \n"
                "[cyan] [2] Gesture Detector[/cyan] \n"
                "[cyan] [3] Finger Count[/cyan] \n"
                "[cyan] [4] Mengambar Dengan Jari[/cyan] \n"
                "[cyan] [5] Puzzle Drag & Drop[/cyan] \n"
                "[cyan] [6] Math Quizz Drag & Drop[/cyan] \n"
                "[cyan] [0] Keluar Dari Program[/cyan] \n"
            )

            console.print(Panel(menu_text, title="[bold green]🖐 TRACKING KALI SYSTEM 🖐[/bold green]", subtitle="[dim]Gunakan Angka untuk Memilih[/dim]", border_style="green", width=60))

            pilihan = console.input("[bold yellow]Masukan Pilihan Anda: [/bold yellow]").strip()

            if pilihan == '1':
                run_camera(mode='1')
            elif pilihan == '2':
                run_camera(mode='2')
            elif pilihan == '3':
                run_camera(mode='3')
            elif pilihan == '4':
                run_camera(mode='4')
            elif pilihan == '5':
                puzzle_initialized = False
                run_camera(mode='5')
            elif pilihan == '6':
                quiz_initialized = False
                run_camera(mode='6')
            elif pilihan == '0':
                os.system('cls' if os.name == 'nt' else 'clear')
                console.print('\n[bold green]Terimakasih telah mengunakan program ini! Sampai Jumpa 🖐[/bold green]')
                sys.exit()
            else:
                os.system('cls' if os.name == 'nt' else 'clear')
                console.print('\n[bold yellow][!] Pilihan tidak valid. Silahkan masukan angka yang valid.[/bold yellow]')
                time.sleep(2)
    except KeyboardInterrupt:
        os.system('cls' if os.name == 'nt' else 'clear')
        console.print('\n[bold green]Terimakasih telah mengunakan program ini! Sampai Jumpa 🖐[/bold green]')
        sys.exit()

if __name__ == "__main__":
    main_menu()