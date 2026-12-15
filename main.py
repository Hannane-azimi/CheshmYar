import math
import cv2 as cv  
import mediapipe as mp

CAMERA_INDEX = 0
WINDOW_NAME = "CheshmYar"

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def eye_ratio(face, points):
    p1, p2, p3, p4, p5, p6 = [face[i] for i in points]
    vertical = distance(p2, p6) + distance(p3, p5)
    horizental = distance(p1, p4)
    return vertical / (2 * horizental)
 
camera = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)

if not camera.isOpened():
    print("Can't open camera")
    exit(1)

camera.set(cv.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

face_model = mp.solutions.face_mesh.FaceMesh(
    max_num_faces = 1,
    refine_landmarks = True,
    min_detection_confidence= 0.6,
    min_tracking_confidence=0.6,
)

last_ears = []

while True:
    ok, frame = camera.read()
    if not ok:
        print("Can't read from camera")
        break

    height, width = frame.shape[:2]

    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    result = face_model.process(rgb)

    if result.multi_face_landmarks:
        face = result.multi_face_landmarks[0].landmark

        left_ear = eye_ratio(face, LEFT_EYE)
        right_ear = eye_ratio(face, RIGHT_EYE)
        ear = (left_ear + right_ear) / 2

        last_ears.append(ear)
        if len(last_ears) > 3:
            last_ears.pop(0)
        smooth_ear = sum(last_ears) / len(last_ears)

        for i in LEFT_EYE + RIGHT_EYE:
            x = int(face[i].x * width)
            y = int(face[i].y * height)
            cv.circle(frame, (x, y), 2 , (0, 0, 255), -1)
            
        message, color = "Face found", (0, 255, 0)
        ear_text = f"EAR : {smooth_ear:.2f} (L {left_ear:2f} / R {right_ear:.2f})"
    else:
        last_ears = []
        message, color = "No face", (0, 0, 255)
        ear_text = "EAR: -"

    cv.putText(frame, message, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv.putText(frame, ear_text, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv.imshow(WINDOW_NAME, frame)

    if cv.waitKey(1) & 0xFF == 27:
        break


camera.release()
face_model.close()
cv.destroyAllWindows()