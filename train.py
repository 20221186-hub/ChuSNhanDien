#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hand Writing Recognition - EMNIST Training Script
Tách từ notebook gốc để training model nhận diện chữ viết tay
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
    cohen_kappa_score, accuracy_score, classification_report, confusion_matrix
)
from sklearn.utils import class_weight

from tqdm import tqdm

print(f"TensorFlow version: {tf.__version__}")

class HandWritingRecognitionTrainer:
    def __init__(self):
        self.W = 28
        self.H = 28
        self.label_dictionary = {}
        self.model = None
        self.number_of_classes = 36  # 0-9 digits + A-Z uppercase letters
        
    def create_label_dictionary(self):
        """Tạo dictionary mapping từ index sang ký tự"""
        # Tạo mapping cho 0-9 (digits) và A-Z (uppercase letters)
        for i in range(10):  # 0-9
            self.label_dictionary[i] = str(i)
        
        for i in range(26):  # A-Z
            self.label_dictionary[i + 10] = chr(ord('A') + i)
            
        print(f"Created label dictionary with {len(self.label_dictionary)} classes")
        return self.label_dictionary
    
    def flip_and_rotate(self, image):
        """Xoay và lật ảnh để hiển thị đúng"""
        image = image.reshape(self.W, self.H)
        image = np.fliplr(image)
        image = np.rot90(image)
        return image
    
    def load_and_preprocess_data(self, train_csv_path, test_csv_path=None):
        """Load và preprocess dữ liệu từ CSV files"""
        print("Loading training data...")
        
        # Load training data
        train_df = pd.read_csv(train_csv_path, header=None)
        print(f"Original training data shape: {train_df.shape}")
        
        # Filter chỉ lấy digits và uppercase letters (0-35)
        train_df_new = train_df[train_df[0].isin(np.arange(0, 36))]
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
            x_train, y_train, test_size=0.1, random_state=88
        )
        
        print(f"Final shapes - X_train: {x_train.shape}, Y_train: {y_train.shape}")
        print(f"Final shapes - X_val: {x_val.shape}, Y_val: {y_val.shape}")
        
        return x_train, x_val, y_train, y_val
    
    def build_model(self):
        """Xây dựng CNN model"""
        print("Building CNN model...")
        
        model = Sequential()
        
        # Convolutional layers
        model.add(layers.Conv2D(filters=32, kernel_size=(5,5), padding='same', 
                               activation='relu', input_shape=(self.W, self.H, 1)))
        model.add(layers.MaxPool2D(strides=2))
        
        model.add(layers.Conv2D(filters=48, kernel_size=(5,5), padding='valid', 
                               activation='relu'))
        model.add(layers.MaxPool2D(strides=2))
        
        # Fully connected layers
        model.add(layers.Flatten())
        model.add(layers.Dense(256, activation='relu'))
        model.add(layers.Dense(84, activation='relu'))
        model.add(layers.Dense(self.number_of_classes, activation='softmax'))
        
        # Compile model
        model.compile(loss='categorical_crossentropy', 
                     optimizer='adam', 
                     metrics=['accuracy'])
        
        self.model = model
        print("Model built successfully!")
        return model
    
    def train_model(self, x_train, y_train, x_val, y_val, epochs=10, batch_size=32):
        """Training model"""
        print(f"Starting training for {epochs} epochs...")
        
        # Callbacks
        class myCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs={}):
                if logs.get('accuracy') is not None and logs.get('accuracy') > 0.995:
                    print("\nReached 99.5% accuracy so cancelling training!")
                    self.model.stop_training = True
        
        callbacks = [
            myCallback(),
            EarlyStopping(monitor='val_loss', patience=5, verbose=1, mode='min')
        ]
        
        # Training
        history = self.model.fit(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, x_val, y_val):
        """Đánh giá model"""
        print("Evaluating model...")
        val_loss, val_acc = self.model.evaluate(x_val, y_val, verbose=0)
        print(f'Validation Loss: {val_loss:.4f}')
        print(f'Validation Accuracy: {val_acc:.4f}')
        return val_loss, val_acc
    
    def save_model(self, model_path='writing_recognition_model.h5'):
        """Lưu model"""
        if self.model is not None:
            self.model.save(model_path)
            print(f"Model saved successfully as '{model_path}'")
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
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, acc, 'b', label='Training accuracy')
        plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Loss plot
        plt.subplot(1, 2, 2)
        plt.plot(epochs, loss, 'b', label='Training loss')
        plt.plot(epochs, val_loss, 'r', label='Validation loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

def main():
    """Hàm main để chạy training"""
    print("=== Hand Writing Recognition Training ===")
    
    # Khởi tạo trainer
    trainer = HandWritingRecognitionTrainer()
    
    # Tạo label dictionary
    trainer.create_label_dictionary()
    
    # Kiểm tra xem có file CSV không
    train_csv_path = 'archive/emnist-balanced-train.csv'
    if not os.path.exists(train_csv_path):
        print(f"Error: File {train_csv_path} not found!")
        print("Please download the EMNIST dataset and place the CSV file in the archive directory.")
        print("You can download from: https://www.kaggle.com/datasets/crawford/emnist")
        return
    
    try:
        # Load và preprocess data
        x_train, x_val, y_train, y_val = trainer.load_and_preprocess_data(train_csv_path)
        
        # Build model
        model = trainer.build_model()
        model.summary()
        
        # Train model
        history = trainer.train_model(x_train, y_train, x_val, y_val, epochs=10)
        
        # Evaluate model
        trainer.evaluate_model(x_val, y_val)
        
        # Plot training history
        trainer.plot_training_history(history)
        
        # Save model
        trainer.save_model()
        
        print("Training completed successfully!")
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
