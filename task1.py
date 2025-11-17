import tensorflow as tf
import pathlib

# -----------------------------
# 1. Load or import dataset
# -----------------------------
dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
data_dir = tf.keras.utils.get_file(origin=dataset_url, fname='flower_photos', untar=True)
data_dir = pathlib.Path(data_dir)

batch_size = 32
img_size = (160, 160)

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=img_size,
    batch_size=batch_size)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=img_size,
    batch_size=batch_size)

# Optimizing performance
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# -----------------------------
# 2. Build lightweight CNN model
# -----------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(160,160,3)),
    tf.keras.layers.Conv2D(16, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(train_ds.class_names), activation='softmax'),
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train_ds, validation_data=val_ds, epochs=5)

# -----------------------------
# 3. Evaluate accuracy
# -----------------------------
loss, accuracy = model.evaluate(val_ds)
print("Validation accuracy:", accuracy)

# -----------------------------
# 4. Save model
# -----------------------------
model.save("recycle_classifier.h5")

# -----------------------------
# 5. Convert to TensorFlow Lite
# -----------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # reduce model size
tflite_model = converter.convert()

with open("recycle_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite model saved!")
