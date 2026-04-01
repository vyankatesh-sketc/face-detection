import cv2
import numpy as np
from twilio.rest import Client
import time

# ==============================
# 🔧 TWILIO CREDENTIALS
# ==============================
TWILIO_SID   = "YOUR_TWILIO_SID"
TWILIO_AUTH  = "YOUR_TWILIO_AUTH_TOKEN"
TWILIO_PHONE = "+14067294081"       # Your Twilio number
TARGET_PHONE = "+91XXXXXXXXXX"      # ← YOUR MOBILE NUMBER HERE

client = Client(TWILIO_SID, TWILIO_AUTH)

# ==============================
# ⏱️ SMS ALERT SETTINGS
# ==============================
last_sms_time = 0
SMS_INTERVAL  = 10  # seconds between SMS

def send_alert(alert_msg):
    global last_sms_time
    current = time.time()
    if current - last_sms_time >= SMS_INTERVAL:
        try:
            message = client.messages.create(
                body=f"Alert: {alert_msg} detected!",
                from_=TWILIO_PHONE,
                to=TARGET_PHONE
            )
            print(f"✅ SMS Sent: {message.sid}")
            last_sms_time = current
        except Exception as e:
            print(f"❌ SMS Error: {e}")

# ==============================
# 👁️ LOAD OPENCV FACE + EYE DETECTORS
# ==============================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# ==============================
# 🧠 FACE ORIENTATION DETECTION
# ==============================
def get_orientation(face_x, face_w, frame_w, eyes):
    face_center_x = face_x + face_w // 2
    frame_center_x = frame_w // 2

    offset = face_center_x - frame_center_x
    threshold = frame_w * 0.12  # 12% of frame width

    # If eyes are detected, use their position for more accuracy
    if len(eyes) == 2:
        eye1_x = eyes[0][0]
        eye2_x = eyes[1][0]
        eye_center = (eye1_x + eye2_x) / 2
        face_half  = face_w / 2

        if eye_center < face_half * 0.45:
            return "Looking Right"
        elif eye_center > face_half * 0.55:
            return "Looking Left"
        else:
            return "Normal"

    elif len(eyes) == 1:
        # Only one eye visible → looking to one side
        eye_x = eyes[0][0]
        if eye_x < face_w * 0.4:
            return "Looking Right"
        else:
            return "Looking Left"

    else:
        # No eyes detected → use face position in frame
        if offset > threshold:
            return "Looking Right"
        elif offset < -threshold:
            return "Looking Left"
        else:
            return "Looking Away"

# ==============================
# 🎨 DRAW OVERLAY (matching screenshot style)
# ==============================
def draw_overlay(frame, status, is_normal):
    h, w = frame.shape[:2]

    # Top dark bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if is_normal:
        color = (0, 255, 0)
        label = "Normal Activity"
    else:
        color = (0, 0, 255)
        label = f"Abnormal: {status}"

    cv2.putText(frame, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)

    # Bottom status bar
    cv2.rectangle(frame, (0, h - 35), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, f"Status: {status}  |  ESC to quit",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

# ==============================
# 🚀 MAIN PROGRAM
# ==============================
def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Cannot open webcam.")
        return

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("✅ Activity Monitor started. Press ESC to quit.")

    while True:
        success, frame = cap.read()
        if not success:
            print("⚠️ Failed to grab frame.")
            break

        # Mirror effect
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # improve detection in dim light

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        if len(faces) > 0:
            # Use the largest face
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            x, y, fw, fh = faces[0]

            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 255, 0), 2)

            # Detect eyes within face ROI
            face_gray = gray[y:y+fh, x:x+fw]
            face_roi  = frame[y:y+fh, x:x+fw]

            eyes = eye_cascade.detectMultiScale(
                face_gray,
                scaleFactor=1.1,
                minNeighbors=10,
                minSize=(20, 20)
            )

            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 2)

            # Get orientation
            status    = get_orientation(x, fw, w, eyes)
            is_normal = (status == "Normal")

            draw_overlay(frame, status, is_normal)

            if not is_normal:
                send_alert(status)

        else:
            # No face detected
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, "No face detected", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 165, 255), 3, cv2.LINE_AA)

        cv2.imshow("Activity Monitor", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Activity Monitor closed.")

if __name__ == "__main__":
    main()
