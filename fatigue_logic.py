# -----------------------------------
# DRIVER FATIGUE DETECTION SYSTEM
# -----------------------------------

print("===== DRIVER FATIGUE DETECTION =====")

# -----------------------------------
# TAKE EYE STATE INPUT
# -----------------------------------

eye_state = input(

    "Enter Eye State (Open/Closed): "
)

# -----------------------------------
# TAKE MOUTH STATE INPUT
# -----------------------------------

mouth_state = input(

    "Enter Mouth State (yawn/no_yawn): "
)

# -----------------------------------
# CONVERT INPUTS
# -----------------------------------

eye_state = eye_state.strip()

mouth_state = mouth_state.strip()

# -----------------------------------
# 3 LEVEL FATIGUE CLASSIFICATION
# -----------------------------------

if eye_state == "Open" and mouth_state == "no_yawn":

    print("\nALERT DRIVER")

elif eye_state == "Closed" and mouth_state == "no_yawn":

    print("\nMILD FATIGUE DETECTED")

elif eye_state == "Closed" and mouth_state == "yawn":

    print("\nSEVERE FATIGUE DETECTED")

elif eye_state == "Open" and mouth_state == "yawn":

    print("\nMILD FATIGUE DETECTED")

else:

    print("\nInvalid Input")