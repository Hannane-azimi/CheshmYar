import cv2 as cv
import mediapipe as mp

CAMERA_INDEX = 0
WINDOW_NAME = "CheshmYar"

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIFGHT_EYE = [33, 160, 158, 133, 153, 144]

camera = cv.VideoCapture(CAMERA_INDEX, cv.CAP_DSHOW)

if not camera.isOpened():
    print("Can't open camera")
    exit(1)

face_model = mp.solutions.face_mesh.FaceMesh(
    max_num_faces = 1,
    refine_landmarks = True,
    min_detection_confidence= 0.6,
    min_tracking_confidence=0.6,
)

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
        for i in LEFT_EYE + RIFGHT_EYE:
            x = int(face[i].x * width)
            y = int(face[i].y * height)
            cv.circle(frame, (x, y), 2 , (0, 0, 255), -1)

        message, color = "No face", (0, 255, 0)
    else:
        message, color = "No face", (0, 0, 255)

        cv.putText(frame, message, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv.imshow(WINDOW_NAME, frame)

        if cv.waitKey(1) & 0xFF == 27:
            break



camera.release()
face_model.close()
cv.destroyAllWindows()