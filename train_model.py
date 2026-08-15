import os
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import tensorflowjs as tfjs

# 1. Setup Data Generators
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    'dataset/train',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print(f"Detected classes ({len(class_names)}): {class_names}")

# Save class_names.txt
with open('class_names.txt', 'w') as f:
    for name in class_names:
        f.write(f"{name}\n")

# 2. Build the MobileNetV2 Model
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze base model

x = base_model.output
x = GlobalAveragePooling2D()(x)
predictions = Dense(len(class_names), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='sparse_categorical_crossentropy', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 3. Train the Model
model.fit(train_dataset, epochs=5)

# 4. Save and Convert to TensorFlow.js format
model.save('food_cnn_model.h5')
tfjs.converters.save_keras_model(model, 'tfjs_model')
print("Model saved and converted for Node.js successfully!")