import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications import MobileNetV2

from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout
)

from tensorflow.keras.models import Model

# -----------------------------------
# IMAGE PREPROCESSING
# -----------------------------------

train_datagen = ImageDataGenerator(

    rescale=1./255,

    rotation_range=20,

    zoom_range=0.2,

    horizontal_flip=True
)

test_datagen = ImageDataGenerator(

    rescale=1./255
)

# -----------------------------------
# LOAD TRAIN DATA
# -----------------------------------

train_data = train_datagen.flow_from_directory(

    "dataset/mouth_dataset/train",

    target_size=(224,224),

    batch_size=32,

    class_mode='binary'
)

# -----------------------------------
# LOAD VALIDATION DATA
# -----------------------------------

validation_data = test_datagen.flow_from_directory(

    "dataset/mouth_dataset/validation",

    target_size=(224,224),

    batch_size=32,

    class_mode='binary'
)

# -----------------------------------
# LOAD TEST DATA
# -----------------------------------

test_data = test_datagen.flow_from_directory(

    "dataset/mouth_dataset/test",

    target_size=(224,224),

    batch_size=32,

    class_mode='binary',

    shuffle=False
)

# -----------------------------------
# LOAD PRETRAINED MOBILENETV2
# -----------------------------------

base_model = MobileNetV2(

    weights='imagenet',

    include_top=False,

    input_shape=(224,224,3)
)

# Freeze pretrained layers

base_model.trainable = False

# -----------------------------------
# CUSTOM CLASSIFICATION HEAD
# -----------------------------------

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(

    128,

    activation='relu'
)(x)

x = Dropout(0.5)(x)

output = Dense(

    1,

    activation='sigmoid'
)(x)

# -----------------------------------
# FINAL MODEL
# -----------------------------------

mouth_model = Model(

    inputs=base_model.input,

    outputs=output
)

# -----------------------------------
# COMPILE MODEL
# -----------------------------------

mouth_model.compile(

    optimizer='adam',

    loss='binary_crossentropy',

    metrics=['accuracy']
)

# -----------------------------------
# MODEL SUMMARY
# -----------------------------------

mouth_model.summary()

# -----------------------------------
# TRAIN MODEL
# -----------------------------------

history = mouth_model.fit(

    train_data,

    validation_data=validation_data,

    epochs=10
)

# -----------------------------------
# TEST MODEL
# -----------------------------------

test_loss, test_accuracy = mouth_model.evaluate(test_data)

print("Mouth Model Test Accuracy:", test_accuracy)

# -----------------------------------
# SAVE MODEL
# -----------------------------------

mouth_model.save("models/mouth_model.keras")

print("Mouth model trained successfully!")

# -----------------------------------
# ACCURACY GRAPH
# -----------------------------------

plt.figure(figsize=(8,6))

plt.plot(history.history['accuracy'])

plt.plot(history.history['val_accuracy'])

plt.title('Mouth Model Accuracy')

plt.ylabel('Accuracy')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.savefig("outputs/mouth_accuracy_graph.png")

plt.show()

# -----------------------------------
# LOSS GRAPH
# -----------------------------------

plt.figure(figsize=(8,6))

plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title('Mouth Model Loss')

plt.ylabel('Loss')

plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.savefig("outputs/mouth_loss_graph.png")

plt.show()