import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------
# SIMULATED FRAME PREDICTIONS
# -----------------------------------

# 1 minute = 32 frames
# 10 minutes = 320 frames

total_frames = 320

frames_per_minute = 32

# -----------------------------------
# FATIGUE SCORE MAPPING
# -----------------------------------

# Alert = 0
# Mild Fatigue = 1
# Severe Fatigue = 2

# Simulated sequential predictions

frame_predictions = []

# -----------------------------------
# MINUTE 1-2 -> ALERT
# -----------------------------------

for i in range(64):

    frame_predictions.append(0)

# -----------------------------------
# MINUTE 3-5 -> MILD FATIGUE
# -----------------------------------

for i in range(96):

    frame_predictions.append(1)

# -----------------------------------
# MINUTE 6-10 -> SEVERE FATIGUE
# -----------------------------------

for i in range(160):

    frame_predictions.append(2)

# -----------------------------------
# GROUP INTO 10 MINUTES
# -----------------------------------

fatigue_scores = []

for i in range(0, total_frames, frames_per_minute):

    group = frame_predictions[i:i+frames_per_minute]

    avg_score = np.mean(group)

    fatigue_scores.append(avg_score)

# -----------------------------------
# TIME INTERVALS
# -----------------------------------

minutes = np.arange(1, 11)

# -----------------------------------
# CREATE SMOOTH CURVE
# -----------------------------------

z = np.polyfit(

    minutes,

    fatigue_scores,

    3
)

p = np.poly1d(z)

x_curve = np.linspace(1, 10, 200)

y_curve = p(x_curve)

# -----------------------------------
# PLOT GRAPH
# -----------------------------------

plt.figure(figsize=(10,5))

plt.plot(

    x_curve,

    y_curve,

    linewidth=3
)

# -----------------------------------
# PLOT DATA POINTS
# -----------------------------------

plt.scatter(

    minutes,

    fatigue_scores,

    s=100
)

# -----------------------------------
# GRAPH TITLE
# -----------------------------------

plt.title(

    "Driver Fatigue Progression Curve"
)

# -----------------------------------
# AXIS LABELS
# -----------------------------------

plt.xlabel(

    "Time (Minutes)"
)

plt.ylabel(

    "Fatigue Level"
)

# -----------------------------------
# Y-AXIS LABELS
# -----------------------------------

plt.yticks(

    [0,1,2],

    [

        "Alert",

        "Mild Fatigue",

        "Severe Fatigue"
    ]
)

# -----------------------------------
# GRID
# -----------------------------------

plt.grid(True)

# -----------------------------------
# SAVE GRAPH
# -----------------------------------

plt.savefig(

    "outputs/fatigue_progression_curve.png"
)

# -----------------------------------
# SHOW GRAPH
# -----------------------------------

plt.show()

# -----------------------------------
# TRANSITION ANALYSIS
# -----------------------------------

print("\n===== FATIGUE TRANSITION ANALYSIS =====")

print("Minute 1-2  : ALERT")

print("Minute 3-5  : MILD FATIGUE")

print("Minute 6-10 : SEVERE FATIGUE")