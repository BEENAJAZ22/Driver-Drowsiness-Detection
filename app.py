import streamlit as st
import cv2
import numpy as np

from tensorflow.keras.models import load_model

# -----------------------------------
# PAGE CONFIG
# -----------------------------------

st.set_page_config(

    page_title="Driver Drowsiness Detection",

    layout="centered"
)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("🚗 Driver Drowsiness Detection System")

st.write("Real-Time Fatigue Detection using MobileNetV2")

# -----------------------------------
# LOAD MODELS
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
# START BUTTON
# -----------------------------------

run = st.checkbox("Start Camera")

# -----------------------------------
# CAMERA
# -----------------------------------

camera = cv2.VideoCapture(

    0,

    cv2.CAP_DSHOW
)

# -----------------------------------
# IMAGE PLACEHOLDER
# -----------------------------------

FRAME_WINDOW = st.image([])

# -----------------------------------
# MAIN LOOP
# -----------------------------------

if run:

    while True:

        ret, frame = camera.read()

        if not ret:

            st.error("Camera not working")

            break

        # -----------------------------------
        # FLIP CAMERA
        # -----------------------------------

        frame = cv2.flip(frame, 1)

        # -----------------------------------
        # GRAYSCALE
        # -----------------------------------

        gray = cv2.cvtColor(

            frame,

            cv2.COLOR_BGR2GRAY
        )

        # -----------------------------------
        # FACE DETECTION
        # -----------------------------------

        faces = face_cascade.detectMultiScale(

            gray,

            scaleFactor=1.1,

            minNeighbors=3,

            minSize=(60,60)
        )

        # -----------------------------------
        # NO FACE DETECTED
        # -----------------------------------

        if len(faces) == 0:

            cv2.putText(

                frame,

                "No Face Detected",

                (20,40),

                cv2.FONT_HERSHEY_SIMPLEX,

                1,

                (0,0,255),

                2
            )

        # -----------------------------------
        # PROCESS FACE
        # -----------------------------------

        for (x, y, w, h) in faces:

            # Rectangle

            cv2.rectangle(

                frame,

                (x,y),

                (x+w, y+h),

                (0,255,0),

                2
            )

            # -----------------------------------
            # FACE CROP
            # -----------------------------------

            face = frame[y:y+h, x:x+w]

            # Resize

            resized = cv2.resize(

                face,

                (224,224)
            )

            # Normalize

            resized = resized / 255.0

            # Expand dimension

            resized = np.expand_dims(

                resized,

                axis=0
            )

            # -----------------------------------
            # EYE PREDICTION
            # -----------------------------------

            eye_pred = eye_model.predict(

                resized,

                verbose=0
            )

            # -----------------------------------
            # MOUTH PREDICTION
            # -----------------------------------

            mouth_pred = mouth_model.predict(

                resized,

                verbose=0
            )

            # -----------------------------------
            # LABELS
            # -----------------------------------

            if eye_pred[0][0] > 0.5:

                eye_label = "Open"

            else:

                eye_label = "Closed"

            if mouth_pred[0][0] > 0.5:

                mouth_label = "no_yawn"

            else:

                mouth_label = "yawn"

            # -----------------------------------
            # FATIGUE LOGIC
            # -----------------------------------

            if eye_label == "Open" and mouth_label == "no_yawn":

                fatigue = "ALERT"

                color = (0,255,0)

            elif eye_label == "Closed" and mouth_label == "no_yawn":

                fatigue = "MILD FATIGUE"

                color = (0,255,255)

            elif eye_label == "Closed" and mouth_label == "yawn":

                fatigue = "SEVERE FATIGUE"

                color = (0,0,255)

            else:

                fatigue = "MILD FATIGUE"

                color = (255,0,0)

            # -----------------------------------
            # DISPLAY TEXT
            # -----------------------------------

            cv2.putText(

                frame,

                f"Eye : {eye_label}",

                (x, y-50),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (255,0,0),

                2
            )

            cv2.putText(

                frame,

                f"Mouth : {mouth_label}",

                (x, y-20),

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
        # RGB CONVERSION
        # -----------------------------------

        frame = cv2.cvtColor(

            frame,

            cv2.COLOR_BGR2RGB
        )

        # -----------------------------------
        # DISPLAY FRAME
        # -----------------------------------

        FRAME_WINDOW.image(

            frame
        )

# -----------------------------------
# RELEASE CAMERA
# -----------------------------------

camera.release()