
import warnings
warnings.filterwarnings("ignore")

import os
import pickle

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import EarlyStopping


# ==========================================================
# Create Models Folder
# ==========================================================

os.makedirs("../models", exist_ok=True)


# ==========================================================
# Load Dataset
# ==========================================================

print("Loading Dataset...")

df = pd.read_csv("../data/Tweets.csv")

df = df[
    [
        "text",
        "airline_sentiment"
    ]
]

print("Dataset Shape:", df.shape)


# ==========================================================
# Features & Labels
# ==========================================================

X = df["text"].astype(str)

y = df["airline_sentiment"]


# ==========================================================
# Label Encoding
# ==========================================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(y)

with open("../models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("Label Encoder Saved")

print("Classes:", label_encoder.classes_)


# ==========================================================
# Train Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train Size:", len(X_train))
print("Test Size:", len(X_test))


# ==========================================================
# Tokenization
# ==========================================================

MAX_WORDS = 10000
MAX_LEN = 50

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

print("Tokenization Completed")

print("X_train:", X_train_pad.shape)
print("X_test:", X_test_pad.shape)


# ==========================================================
# Save Tokenizer
# ==========================================================

with open("../models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Tokenizer Saved")


# ==========================================================
# Build LSTM Model
# ==========================================================

model = Sequential([

    Embedding(
        input_dim=MAX_WORDS,
        output_dim=64,
        input_length=MAX_LEN
    ),

    LSTM(
        64,
        dropout=0.2,
        recurrent_dropout=0.2
    ),

    Dense(
        32,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        3,
        activation="softmax"
    )

])

model.build(input_shape=(None, MAX_LEN))

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary")
model.summary()


# ==========================================================
# Training
# ==========================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

print("\nTraining Started...\n")

history = model.fit(
    X_train_pad,
    y_train,
    validation_split=0.1,
    epochs=10,
    batch_size=128,
    callbacks=[early_stop]
)


# ==========================================================
# Save Model
# ==========================================================

model.save("../models/lstm_sentiment_model.keras")

print("\nModel Saved")


# ==========================================================
# Save History
# ==========================================================

with open("../models/history.pkl", "wb") as f:
    pickle.dump(history.history, f)

print("History Saved")


# ==========================================================
# Evaluation
# ==========================================================

predictions = model.predict(X_test_pad)

predictions = np.argmax(
    predictions,
    axis=1
)

print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_
    )
)

print("\nTraining Completed Successfully!")

