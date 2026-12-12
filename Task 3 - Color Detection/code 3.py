import cv2
import numpy as np

def get_color_name(h, s, v):
    # OpenCV: H من 0 لـ 179
    if v < 50:
        return "Black"
    if s < 40:
        return "White" if v > 200 else "Gray"
    if h < 10 or h >= 170:
        return "Red"
    if h < 22:
        return "Orange"
    if h < 35:
        return "Yellow"
    if h < 85:
        return "Green"
    if h < 100:
        return "Cyan"
    if h < 130:
        return "Blue"
    if h < 150:
        return "Purple"
    return "Pink"

ROWS, COLS = 4, 6   # عدد النقط: صفوف x أعمدة (غيّرهم زي ما تحب)
PATCH = 5           # حجم المربع الصغير اللي بياخد منه متوسط اللون حوالين كل نقطة

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_img, w_img = frame.shape[:2]

    for i in range(ROWS):
        for j in range(COLS):
            # توزيع النقط بالتساوي على الصورة
            y = int((i + 0.5) * h_img / ROWS)
            x = int((j + 0.5) * w_img / COLS)

            # متوسط HSV حوالين النقطة (أدق من بكسل واحد)
            patch = hsv[y - PATCH:y + PATCH, x - PATCH:x + PATCH]
            h, s, v = patch.reshape(-1, 3).mean(axis=0)

            name = get_color_name(h, s, v)

            cv2.circle(frame, (x, y), 6, (255, 255, 255), -1)
            cv2.circle(frame, (x, y), 6, (0, 0, 0), 1)
            cv2.putText(frame, name, (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(frame, name, (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Multi-point Color Detector", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()