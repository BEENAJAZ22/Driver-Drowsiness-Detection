import cv2
import numpy as np

from tensorflow.keras.models import load_model

# -----------------------------------
# LOAD TRAINED MODELS
# -----------------------------------

eye_model = load_model("models/eye_model.keras")

mouth_model = load_model("models/mouth_model.keras")

# -----------------------------------
# LOAD FACE CASCADE
# -----------------------------------

face_cascade = cv2.CascadeClassifier(

    cv2.data.haarcascades +

    "haarcascade_frontalface_default.xml"
)

# -----------------------------------
# START WEBCAM
# -----------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():

    print("Camera could not be opened")

    exit()

print("Press Q to Quit")

# -----------------------------------
# WEBCAM LOOP
# -----------------------------------

while True:

    ret, frame = cap.read()

    if not ret:

        break

    # -----------------------------------
    # CONVERT TO GRAYSCALE
    # -----------------------------------

    gray = cv2.cvtColor(

        frame,

        cv2.COLOR_BGR2GRAY
    )

    # -----------------------------------
    # DETECT FACE
    # -----------------------------------

    faces = face_cascade.detectMultiScale(

        gray,

        scaleFactor=1.3,

        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Draw rectangle around face

        cv2.rectangle(

            frame,

            (x, y),

            (x+w, y+h),

            (0,255,0),

            2
        )

        # -----------------------------------
        # FACE REGION
        # -----------------------------------

        face = frame[y:y+h, x:x+w]

        # Resize image

        resized = cv2.resize(

            face,

            (224,224)
        )

        # Normalize

        resized = resized / 255.0

        # Expand dimensions

        resized = np.expand_dims(

            resized,

            axis=0
        )

        # -----------------------------------
        # EYE PREDICTION
        # -----------------------------------

        eye_prediction = eye_model.predict(

            resized,

            verbose=0
        )

        # -----------------------------------
        # MOUTH PREDICTION
        # -----------------------------------

        mouth_prediction = mouth_model.predict(

            resized,

            verbose=0
        )

        # -----------------------------------
        # LABELS
        # -----------------------------------

        eye_label = "Closed"

        if eye_prediction[0][0] > 0.5:

            eye_label = "Open"

        mouth_label = "yawn"

        if mouth_prediction[0][0] > 0.5:

            mouth_label = "no_yawn"

        # -----------------------------------
        # FATIGUE LOGIC
        # -----------------------------------

        if eye_label == "Open" and mouth_label == "no_yawn":

            fatigue = "LEVEL 1 : ALERT"

            color = (0,255,0)

        elif eye_label == "Closed" and mouth_label == "no_yawn":

            fatigue = "LEVEL 2 : DROWSY"

            color = (0,255,255)

        elif eye_label == "Closed" and mouth_label == "yawn":

            fatigue = "LEVEL 3 : HIGHLY DROWSY"

            color = (0,0,255)

        else:

            fatigue = "SLIGHTLY TIRED"

            color = (255,0,0)

        # -----------------------------------
        # DISPLAY TEXT
        # -----------------------------------

        cv2.putText(

            frame,

            "Eye : " + eye_label,

            (x, y-40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255,0,0),

            2
        )

        cv2.putText(

            frame,

            "Mouth : " + mouth_label,

            (x, y-10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0,255,255),

            2
        )

        cv2.putText(

            frame,

            fatigue,

            (x, y+h+30),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            color,

            2
        )

    # -----------------------------------
    # SHOW WINDOW
    # -----------------------------------

    cv2.imshow(

        "Driver Drowsiness Detection",

        frame
    )

    # -----------------------------------
    # PRESS Q TO EXIT
    # -----------------------------------

    if cv2.waitKey(1) & 0xFF == ord('q'):

        break

# -----------------------------------
# RELEASE
# -----------------------------------

cap.release()

cv2.destroyAllWindows()