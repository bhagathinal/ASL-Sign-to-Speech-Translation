import os
import numpy as np
import tensorflow as tf
import cv2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import json

# ============================================================
# CONFIG
# ============================================================
BASE = 'AtoZ_3.1'
SIZE = 128

X = []
y = []
idx2label = {}
label2idx = {}

letters = sorted(os.listdir(BASE))

for i, letter in enumerate(letters):
    idx2label[i] = letter
    label2idx[letter] = i
    folder = os.path.join(BASE, letter)

    for f in tqdm(os.listdir(folder), desc=letter):
        p = os.path.join(folder, f)
        img = cv2.imread(p)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (SIZE, SIZE))
        X.append(img)
        y.append(i)

X = np.array(X, dtype='float32')/255.0
X = np.expand_dims(X, -1)
y = np.array(y)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(X_train.shape, X_val.shape)

# ============================================================
# MODEL
# ============================================================
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Dropout, Flatten, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

num_classes = len(letters)

model = Sequential([
    tf.keras.Input(shape=(SIZE,SIZE,1)),
    Conv2D(32,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPool2D(),
    Conv2D(64,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPool2D(),
    Conv2D(128,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPool2D(),
    Flatten(),
    Dense(256,activation='relu'),
    Dropout(0.4),
    Dense(num_classes,activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# CALLBACKS
# ============================================================
es = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)

# in KERAS 3 you must save as .keras !
mc = ModelCheckpoint(
    filepath='best_model.keras',
    monitor='val_accuracy',
    save_best_only=True
)

# ============================================================
# TRAIN
# ============================================================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=64,
    epochs=50,
    callbacks=[es,mc],
    verbose=1
)

# ============================================================
# SAVE MODELS
# ============================================================
# load best weights
best = tf.keras.models.load_model('best_model.keras')

# export to .h5
best.save('cnn_skeleton_AZ.h5', save_format='h5')

print("SAVED BEST MODEL AS cnn_skeleton_AZ.h5")

# save class names
with open('class_names.json','w') as f:
    json.dump(idx2label,f)

print("DONE ✅")
