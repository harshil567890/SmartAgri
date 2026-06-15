# cnn_model_with_metrics.py

# -------------------------
# Imports
# -------------------------
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import numpy as np

# -------------------------
# 1️⃣ Build CNN
# -------------------------
classifier = Sequential()

# 1st Convolution + Pooling
classifier.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# 2nd Convolution + Pooling
classifier.add(Conv2D(32, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# 3rd Convolution + Pooling
classifier.add(Conv2D(64, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# Flattening
classifier.add(Flatten())

# Fully Connected Layers
classifier.add(Dense(256, activation='relu'))
classifier.add(Dropout(0.5))
classifier.add(Dense(10, activation='softmax'))  # 10 classes

# Compile
classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# -------------------------
# 2️⃣ Data Preparation
# -------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(
    'Data/train', 
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=True
)

test_set = test_datagen.flow_from_directory(
    'Data/test', 
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=False  # important for metrics
)

# -------------------------
# 3️⃣ Fit CNN
# -------------------------
model = classifier.fit(
    training_set,
    steps_per_epoch=len(training_set),
    epochs=100,  # change to higher for full training
    validation_data=test_set,
    validation_steps=len(test_set)
)

# -------------------------
# 4️⃣ Save Model
# -------------------------
classifier.save('Trained_Model.h5')

# -------------------------
# 5️⃣ Plot Accuracy and Loss
# -------------------------
# Accuracy
plt.plot(model.history['accuracy'])
plt.plot(model.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train','validation'], loc='upper left')
plt.show()

# Loss
plt.plot(model.history['loss'])
plt.plot(model.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train','validation'], loc='upper left')
plt.show()

# -------------------------
# 6️⃣ Evaluate Classification Metrics
# -------------------------
# Predict classes
y_pred = classifier.predict(test_set)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_set.classes

# Class names
class_names = list(test_set.class_indices.keys())

# Generate report
report = classification_report(y_true, y_pred_classes, target_names=class_names)
print("Classification Report:\n")
print(report)
