#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced Hand Writing Recognition Training Script
Sử dụng EMNIST ByClass dataset để train model nhận diện đầy đủ 62 classes
Bao gồm: 0-9 (số), A-Z (chữ hoa), a-z (chữ thường)
"""

import math
import random
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from keras import models
from keras.models import Sequential, load_model
from keras import layers
from keras.layers import (
    Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D,
    GlobalAveragePooling2D, LeakyReLU, AvgPool2D, BatchNormalization, Reshape
)
from keras.utils import Sequence, to_categorical
from keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard, Callback,
    LearningRateScheduler
)
from keras.optimizers import Adam

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import (
    cohen_kappa_score, accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.utils import class_weight

from tqdm import tqdm

print(f"TensorFlow version: {tf.__version__}")

class AdvancedHandWritingRecognitionTrainer:
    def __init__(self):
        self.W = 28
        self.H = 28
        self.label_dictionary = {}
        self.model = None
        self.number_of_classes = 62  # 0-9 digits + A-Z uppercase + a-z lowercase
        
    def create_label_dictionary(self, mapping_path):
        """Tạo dictionary mapping từ index sang ký tự từ mapping file"""
        print("Creating label dictionary from mapping file...")
        
        # Load mapping file
        mapping_df = pd.read_csv(mapping_path, delimiter=' ', index_col=0, header=None)
        
        # Create dictionary
        for index, label in enumerate(mapping_df[1]):  # Accessing the second column which contains ASCII codes
            self.label_dictionary[index] = chr(label)
        
        print(f"Created label dictionary with {len(self.label_dictionary)} classes")
        print("Classes:", list(self.label_dictionary.values())[:10], "...", list(self.label_dictionary.values())[-10:])
        return self.label_dictionary
    
    def flip_and_rotate(self, image):
        """Xoay và lật ảnh để hiển thị đúng"""
        image = image.reshape(self.W, self.H)
        image = np.fliplr(image)
        image = np.rot90(image)
        return image
    
    def load_and_preprocess_data(self, train_csv_path, test_csv_path=None):
        """Load và preprocess dữ liệu từ CSV files"""
        print("Loading EMNIST ByClass training data...")
        
        # Load training data
        train_df = pd.read_csv(train_csv_path, header=None)
        print(f"Original training data shape: {train_df.shape}")
        
        # Filter chỉ lấy 0-61 (62 classes: 0-9 + A-Z + a-z)
        train_df_new = train_df[train_df[0].isin(np.arange(0, 62))]
        train_df_new.reset_index(inplace=True, drop=True)
        print(f"Filtered training data shape: {train_df_new.shape}")
        
        # Tách features và labels
        x_train = train_df_new.loc[:, 1:].values
        y_train = train_df_new.loc[:, 0].values
        
        print(f"X_train shape: {x_train.shape}, Y_train shape: {y_train.shape}")
        
        # Áp dụng flip_and_rotate cho tất cả ảnh
        print("Processing images (flip and rotate)...")
        x_train = np.apply_along_axis(self.flip_and_rotate, 1, x_train)
        
        # Normalize data
        x_train = x_train.astype('float32') / 255
        
        # One hot encoding
        y_train = to_categorical(y_train, self.number_of_classes)
        
        # Reshape cho CNN (batch_size, width, height, channels)
        x_train = x_train.reshape(-1, self.W, self.H, 1)
        
        # Train validation split
        x_train, x_val, y_train, y_val = train_test_split(
            x_train, y_train, test_size=0.1, random_state=88, stratify=np.argmax(y_train, axis=1)
        )
        
        print(f"Final shapes - X_train: {x_train.shape}, Y_train: {y_train.shape}")
        print(f"Final shapes - X_val: {x_val.shape}, Y_val: {y_val.shape}")
        
        return x_train, x_val, y_train, y_val
    
    def build_advanced_model(self):
        """Xây dựng CNN model nâng cao cho 62 classes"""
        print("Building advanced CNN model for 62 classes...")
        
        model = Sequential()
        
        # Convolutional layers với BatchNormalization
        model.add(layers.Conv2D(filters=32, kernel_size=(5,5), padding='same', 
                               activation='relu', input_shape=(self.W, self.H, 1)))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPool2D(strides=2))
        model.add(layers.Dropout(0.25))
        
        model.add(layers.Conv2D(filters=64, kernel_size=(5,5), padding='valid', 
                               activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPool2D(strides=2))
        model.add(layers.Dropout(0.25))
        
        model.add(layers.Conv2D(filters=128, kernel_size=(3,3), padding='valid', 
                               activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.25))
        
        # Fully connected layers
        model.add(layers.Flatten())
        model.add(layers.Dense(512, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(256, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(self.number_of_classes, activation='softmax'))
        
        # Compile model với Adam optimizer
        model.compile(
            loss='categorical_crossentropy', 
            optimizer=Adam(learning_rate=0.001), 
            metrics=['accuracy']
        )
        
        self.model = model
        print("Advanced model built successfully!")
        return model
    
    def train_model(self, x_train, y_train, x_val, y_val, epochs=50, batch_size=128):
        """Training model với callbacks nâng cao"""
        print(f"Starting advanced training for {epochs} epochs...")
        
        # Callbacks
        class myCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs={}):
                if logs.get('accuracy') is not None and logs.get('accuracy') > 0.995:
                    print("\nReached 99.5% accuracy so cancelling training!")
                    self.model.stop_training = True
        
        # Advanced callbacks
        callbacks = [
            myCallback(),
            EarlyStopping(monitor='val_loss', patience=10, verbose=1, mode='min', restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1, min_lr=1e-7),
            ModelCheckpoint('best_model_advanced.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
        ]
        
        # Data augmentation
        datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=False
        )
        
        # Training
        history = self.model.fit(
            datagen.flow(x_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(x_train) // batch_size,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, x_val, y_val):
        """Đánh giá model với metrics đầy đủ"""
        print("Evaluating model...")
        
        # Basic evaluation
        val_loss, val_acc = self.model.evaluate(x_val, y_val, verbose=0)
        print(f'Validation Loss: {val_loss:.4f}')
        print(f'Validation Accuracy: {val_acc:.4f}')
        
        # Detailed evaluation
        y_pred = self.model.predict(x_val, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true = np.argmax(y_val, axis=1)
        
        # Calculate metrics
        f1 = f1_score(y_true, y_pred_classes, average='weighted')
        precision = precision_score(y_true, y_pred_classes, average='weighted')
        recall = recall_score(y_true, y_pred_classes, average='weighted')
        
        print(f'F1 Score: {f1:.4f}')
        print(f'Precision: {precision:.4f}')
        print(f'Recall: {recall:.4f}')
        
        return val_loss, val_acc, f1, precision, recall
    
    def save_model(self, model_path='writing_recognition_advanced.h5'):
        """Lưu model và metadata"""
        if self.model is not None:
            # Save model
            self.model.save(model_path)
            print(f"Model saved successfully as '{model_path}'")
            
            # Save label dictionary
            import json
            label_map_path = model_path.replace('.h5', '_label_map.json')
            with open(label_map_path, 'w') as f:
                json.dump(self.label_dictionary, f, indent=2)
            print(f"Label map saved as '{label_map_path}'")
            
            # Save model info
            info_path = model_path.replace('.h5', '_info.txt')
            with open(info_path, 'w') as f:
                f.write(f"Advanced Hand Writing Recognition Model\n")
                f.write(f"Number of classes: {self.number_of_classes}\n")
                f.write(f"Classes: 0-9 (digits), A-Z (uppercase), a-z (lowercase)\n")
                f.write(f"Input shape: (28, 28, 1)\n")
                f.write(f"Model architecture: Advanced CNN with BatchNormalization and Dropout\n")
            print(f"Model info saved as '{info_path}'")
        else:
            print("No model to save!")
    
    def plot_training_history(self, history):
        """Vẽ biểu đồ training history"""
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        epochs = range(1, len(acc) + 1)
        
        # Accuracy plot
        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.plot(epochs, acc, 'b', label='Training accuracy')
        plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Loss plot
        plt.subplot(1, 3, 2)
        plt.plot(epochs, loss, 'b', label='Training loss')
        plt.plot(epochs, val_loss, 'r', label='Validation loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Learning rate plot (if available)
        plt.subplot(1, 3, 3)
        if 'lr' in history.history:
            plt.plot(epochs, history.history['lr'], 'g', label='Learning Rate')
            plt.title('Learning Rate')
            plt.xlabel('Epoch')
            plt.ylabel('Learning Rate')
            plt.yscale('log')
            plt.legend()
        else:
            plt.text(0.5, 0.5, 'Learning Rate\nNot Available', ha='center', va='center')
            plt.title('Learning Rate')
        
        plt.tight_layout()
        plt.savefig('training_history_advanced.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Hàm main để chạy advanced training"""
    print("=== Advanced Hand Writing Recognition Training ===")
    print("Using EMNIST ByClass dataset with 62 classes")
    print("Classes: 0-9 (digits), A-Z (uppercase), a-z (lowercase)")
    
    # Khởi tạo trainer
    trainer = AdvancedHandWritingRecognitionTrainer()
    
    # Tạo label dictionary từ mapping file
    mapping_path = 'archive/emnist-byclass-mapping.txt'
    trainer.create_label_dictionary(mapping_path)
    
    # Kiểm tra xem có file CSV không
    train_csv_path = 'archive/emnist-byclass-train.csv'
    test_csv_path = 'archive/emnist-byclass-test.csv'
    
    if not os.path.exists(train_csv_path):
        print(f"Error: File {train_csv_path} not found!")
        print("Please download the EMNIST dataset and place the CSV file in the archive directory.")
        return
    
    try:
        # Load và preprocess data
        x_train, x_val, y_train, y_val = trainer.load_and_preprocess_data(train_csv_path)
        
        # Build model
        model = trainer.build_advanced_model()
        model.summary()
        
        # Train model
        history = trainer.train_model(x_train, y_train, x_val, y_val, epochs=50)
        
        # Evaluate model
        val_loss, val_acc, f1, precision, recall = trainer.evaluate_model(x_val, y_val)
        
        # Plot training history
        trainer.plot_training_history(history)
        
        # Save model
        trainer.save_model()
        
        print("\n" + "="*60)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📊 Final Results:")
        print(f"   🎯 Validation Accuracy: {val_acc:.4f}")
        print(f"   📈 F1 Score: {f1:.4f}")
        print(f"   🎯 Precision: {precision:.4f}")
        print(f"   📈 Recall: {recall:.4f}")
        print(f"   📁 Model saved as: writing_recognition_advanced.h5")
        print(f"   🏷️  Supports 62 classes: 0-9, A-Z, a-z")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
