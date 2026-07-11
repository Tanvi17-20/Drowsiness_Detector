import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

DATASET_DIR= r"D:\My project\anti_sleep_alarm\dataset\test"
MODEL_SAVE_PATH= "models/eye_model.h5"
IMG_SIZE= (64, 64)
BATCH_SIZE= 32
EPOCHS= 25

os.makedirs("models",exist_ok=True)

train_datagen=ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.7,1.3],
    validation_split=0.2
)

train_data= train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='binary',
    subset='training',
    shuffle=True
)

val_data= train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='binary',
    subset='validation',
    shuffle=True
)

print("Class Label mapping : ",train_data.class_indices)

model= Sequential([
    # pyrefly: ignore [unexpected-keyword]
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE[0],IMG_SIZE[1],1)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks=[
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True)
]

history= model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,

)

model.save(MODEL_SAVE_PATH)
print(f"\nTraining complate ! Model saved at: {MODEL_SAVE_PATH}")

final_train_acc= history.history["accuracy"][-1]
final_val_acc= history.history["val_accuracy"][-1]
print(f"Final Training Accuracy:{final_train_acc* 100:.2f}%")
print(f"Final Validation Accuracy:{final_val_acc*100:.2f}%")