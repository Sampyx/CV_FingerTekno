import cv2
import csv
import os
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pandas as pd

def collect_data():
    """
    Script per raccogliere i dati delle coordinate 3D dei landmark della mano
    tramite la nuova MediaPipe Tasks API (compatibile con versioni >= 0.10.30).
    """
    model_path = 'DataSet/hand_landmarker.task'
    if not os.path.exists(model_path):
        print(f"Errore: File modello '{model_path}' non trovato nella cartella del progetto.")
        print("Scaricalo da: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
        return

    # Inizializzazione MediaPipe HandLandmarker (Modalità Video)
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )
    detector = vision.HandLandmarker.create_from_options(options)

    HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
    )

    # Mappatura delle classi dei gesti
    CLASSES = {
        '0': 'thumbs_down',
        '1': 'index_down',
        '2': 'middle_down',
        '3': 'ring_down',
        '4': 'pinky_down',
        '5': 'idle',
        '6': 'pinch'
    }

    csv_file = 'DataSet/gesture_dataset.csv'
    file_exists = os.path.isfile(csv_file)

    print("="*60)
    print("RACCOLTA DATI GESTI MANO (MediaPipe Tasks API)")
    print("="*60)
    print("Controlli tastiera durante l'anteprima webcam:")
    print(" Premere '0', '1', '2', '3', '4', '5', '6' per registrare i campioni")
    print(" Premere 'q' per uscire dal programma")
    print("="*60)
    cap = cv2.VideoCapture(0 if os.name == 'nt' else 1) # 0 Windows - 1 Mac/Linux
    if not cap.isOpened():
        print("Errore: impossibile accedere alla webcam.")
        return

    count_samples = {k: 0 for k in CLASSES.keys()}
    timestamp_ms = 0
    df = pd.read_csv(csv_file)
    samples = df.iloc[:,0].value_counts().sort_index()
    for row in samples.index:
        count_samples[str(row)] = samples[row]

    with open(csv_file, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ['label'] + [f'landmark_{i}_{c}' for i in range(21) for c in ['x', 'y', 'z']]
            writer.writerow(header)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Specchio del frame per naturalezza d'uso
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Con versione in formato MediaPipe Image e gestione timestamp obbligatoria per video
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms += 33  # Incremento approssimativo per 30 FPS (~33ms)
            
            result = detector.detect_for_video(mp_image, timestamp_ms)

            current_landmarks = []

            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    # Disegno manuale dei pallini dei landmark sul frame
                    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                    for start, end in HAND_CONNECTIONS:
                        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
                    for point in points:
                        cv2.circle(frame, point, 4, (0, 0, 255), -1)  
                    #for lm in hand_landmarks:
                    #    cx, cy = int(lm.x * w), int(lm.y * h)
                    #    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

                    # Estrazione e Normalizzazione delle coordinate rispetto al Polso (Landmark 0)
                    wrist = hand_landmarks[0]
                    coords = []
                    for lm in hand_landmarks:
                        coords.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
                    current_landmarks.append(coords)

            # Testo a schermo
            cv2.putText(frame, "Premi 0, 1, 2, 3, 4, 5, 6 per salvare. 'q' per uscire.", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            y_pos = 60
            for k, label_name in CLASSES.items():
                cv2.putText(frame, f"[{k}] {label_name}: {count_samples[k]} campioni", 
                            (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 20

            cv2.imshow("Raccolta Dati Gesti Mano - AI LAB", frame)
            key = cv2.waitKey(1) & 0xFF            
                
            if key == ord('q') or key==ord('Q'):
                break
            elif chr(key) in CLASSES and current_landmarks:
                class_id = int(chr(key))
                for landmarks in current_landmarks:
                    writer.writerow([class_id] + landmarks)
                    count_samples[chr(key)] += 1
                print(
                    f"{len(current_landmarks)} campioni salvati per classe "
                    f"{CLASSES[chr(key)]} (Totale: {count_samples[chr(key)]})"
                )

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print(f"\nRaccolta completata! Dataset aggiornato in '{csv_file}'.")

if __name__ == "__main__":
    collect_data()