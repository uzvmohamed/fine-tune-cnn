import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# ==============================================================================
# CASE STUDY: Flower Species Classification
# Goal: Fine-tune ResNet50 to classify 5 types of flowers (Daisy, Dandelion, etc.)
# ==============================================================================

# 1. Configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 5  # Change this based on your case study
DATASET_PATH = 'path/to/your/dataset'  # Update with your local path

def build_model(num_classes):
    """
    Modifies a pretrained ResNet50 model for custom classification.
    """
    # Load ResNet50 without the top layer
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
    
    # Freeze the base model layers
    # This ensures we only train the new top layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)  # Reduces spatial dimensions
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)  # Regularization to prevent overfitting
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the final model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model, base_model

def main():
    print("--- STARTING TEST RUN WITH SYNTHETIC DATA ---")
    
    # 2. Build the Model
    model, base_model = build_model(NUM_CLASSES)
    
    # 3. Compile (Phase 1: Training only the custom head)
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    print("\n--- Phase 1: Training the custom head (Dummy Data) ---")
    
    # CREATE SYNTHETIC DATA FOR TESTING
    # This creates random noise that "looks" like images to the model
    import numpy as np
    x_train = np.random.random((BATCH_SIZE * 2, *IMG_SIZE, 3)).astype(np.float32)
    y_train = np.random.randint(0, NUM_CLASSES, (BATCH_SIZE * 2,))
    y_train = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
    
    # Train for just 1 epoch to see it work
    model.fit(x_train, y_train, epochs=1, batch_size=BATCH_SIZE)
    
    # 4. Fine-Tuning (Phase 2: Unfreezing top layers of base model)
    print("\n--- Phase 2: Fine-tuning the base model ---")
    
    # Unfreeze the base model
    base_model.trainable = True
    
    # Recompile with a MUCH smaller learning rate
    model.compile(optimizer=Adam(learning_rate=1e-5), 
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Train for 1 more epoch
    print("Training one epoch of fine-tuning...")
    model.fit(x_train, y_train, epochs=1, batch_size=BATCH_SIZE)
    
    print("\nTEST COMPLETE: The model architecture and training loop are working!")

if __name__ == "__main__":
    main()
