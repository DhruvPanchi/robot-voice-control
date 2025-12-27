from keras import layers, models

def build_command_model():
    # Command model (5 classes) trained on spectrograms (374,129,1)
    model = models.Sequential([
        layers.Input(shape=(374, 129, 1)),
        layers.Resizing(32, 32),
        layers.Normalization(),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(5, activation="linear"),
    ])
    return model

def build_binary_model():
    # Binary wake model (1 output sigmoid) trained on spectrograms (124,129,1)
    # If yours is (124,129,1) keep it; if your binary model expects (374,129,1),
    # tell me and I’ll swap it.
    model = models.Sequential([
        layers.Input(shape=(124, 129, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model
