#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hand Writing Recognition - GUI Application
Giao diện tkinter để test model nhận diện chữ viết tay
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageTk
import os
import time

class HandWritingRecognitionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ thống Nhận diện Chữ viết tay - EMNIST")
        self.root.geometry("1200x700")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.model = None
        self.label_dictionary = {}
        self.current_image = None
        self.drawing = False
        self.last_x = None
        self.last_y = None
        
        # Canvas settings
        self.canvas_width = 400
        self.canvas_height = 400
        self.brush_size = 15
        
        # Tạo label dictionary
        self.create_label_dictionary()
        
        # Load model
        self.load_model()
        
        # Tạo giao diện
        self.create_widgets()
        
    def create_label_dictionary(self):
        """Tạo dictionary mapping từ index sang ký tự"""
        # Thử load label map từ file JSON trước
        label_map_path = 'writing_recognition_advanced_label_map.json'
        if os.path.exists(label_map_path):
            try:
                import json
                with open(label_map_path, 'r', encoding='utf-8') as f:
                    self.label_dictionary = json.load(f)
                # Convert string keys to int
                self.label_dictionary = {int(k): v for k, v in self.label_dictionary.items()}
                print(f"Loaded label dictionary from {label_map_path} with {len(self.label_dictionary)} classes")
                return
            except Exception as e:
                print(f"Error loading label map: {e}")
        
        # Fallback: tạo mapping cho 0-9 (digits), A-Z (uppercase), a-z (lowercase)
        for i in range(10):  # 0-9
            self.label_dictionary[i] = str(i)
        
        for i in range(26):  # A-Z
            self.label_dictionary[i + 10] = chr(ord('A') + i)
            
        for i in range(26):  # a-z
            self.label_dictionary[i + 36] = chr(ord('a') + i)
            
        print(f"Created default label dictionary with {len(self.label_dictionary)} classes")
    
    def load_model(self):
        """Load model đã train"""
        model_path = 'writing_recognition_advanced.h5'
        if os.path.exists(model_path):
            try:
                import tensorflow as tf
                self.model = tf.keras.models.load_model(model_path)
                print("Model loaded successfully!")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể load model: {str(e)}")
                self.model = None
        else:
            messagebox.showwarning("Cảnh báo", 
                                 f"Không tìm thấy file model: {model_path}\n"
                                 "Vui lòng chạy train.py trước để tạo model.")
            self.model = None
    
    def create_widgets(self):
        """Tạo các widget cho giao diện"""
        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="Hệ thống Nhận diện Chữ viết tay", 
                               font=("Arial", 24, "bold"), foreground="#2c3e50")
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 30))
        
        # Left panel - Canvas
        left_panel = ttk.Frame(main_frame)
        left_panel.grid(row=1, column=0, padx=(0, 20), sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Canvas frame
        canvas_frame = ttk.LabelFrame(left_panel, text="Vẽ ký tự", padding="15")
        canvas_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Canvas
        self.canvas = tk.Canvas(canvas_frame, width=self.canvas_width, height=self.canvas_height,
                               bg='black', cursor="cross", relief="raised", bd=2)
        self.canvas.grid(row=0, column=0, columnspan=2, pady=(0, 15))
        
        # Bind mouse events
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)
        
        # Canvas buttons
        clear_btn = ttk.Button(canvas_frame, text="Xóa (Ctrl+R)", command=self.clear_canvas, 
                              style="Accent.TButton")
        clear_btn.grid(row=1, column=0, pady=(0, 0), padx=(0, 10), sticky=(tk.W, tk.E))
        
        save_btn = ttk.Button(canvas_frame, text="Lưu mẫu", command=self.save_sample)
        save_btn.grid(row=1, column=1, pady=(0, 0), sticky=(tk.W, tk.E))
        
        # Right panel - Controls and Results
        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=1, column=1, padx=(20, 0), sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Settings frame
        settings_frame = ttk.LabelFrame(right_panel, text="Cài đặt", padding="15")
        settings_frame.grid(row=0, column=0, pady=(0, 20), sticky=(tk.W, tk.E))
        
        # Brush size
        ttk.Label(settings_frame, text="Nét bút:", font=("Arial", 11, "bold")).grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        self.brush_var = tk.IntVar(value=15)
        brush_combo = ttk.Combobox(settings_frame, textvariable=self.brush_var,
                                  values=[10, 12, 15, 18, 20], state="readonly", width=15)
        brush_combo.grid(row=0, column=1, padx=(10, 0), pady=(0, 5), sticky=(tk.W, tk.E))
        brush_combo.bind("<<ComboboxSelected>>", self.update_brush_size)
        
        # Recognition button
        recognize_btn = ttk.Button(right_panel, text="Nhận diện (Enter)", 
                                 command=self.recognize_handwriting, 
                                 style="Accent.TButton")
        recognize_btn.grid(row=1, column=0, pady=(0, 20), sticky=(tk.W, tk.E))
        
        # Results frame
        results_frame = ttk.LabelFrame(right_panel, text="Kết quả nhận diện", padding="15")
        results_frame.grid(row=2, column=0, sticky=(tk.W, tk.E))
        
        # Top-3 results
        self.result_labels = []
        self.confidence_bars = []
        self.percent_labels = []
        for i in range(3):
            # Result label
            label = ttk.Label(results_frame, text=f"Top {i+1}: -", 
                             font=("Arial", 14, "bold"), foreground="#2c3e50")
            label.grid(row=i, column=0, sticky=tk.W, pady=8)
            self.result_labels.append(label)
            
            # Confidence bar
            bar = ttk.Progressbar(results_frame, length=200, mode='determinate', 
                                style="Accent.Horizontal.TProgressbar")
            bar.grid(row=i, column=1, padx=(15, 0), pady=8, sticky=(tk.W, tk.E))
            self.confidence_bars.append(bar)
            
            # Confidence percentage
            percent_label = ttk.Label(results_frame, text="0%", 
                                    font=("Arial", 10), foreground="#7f8c8d")
            percent_label.grid(row=i, column=2, padx=(10, 0), pady=8, sticky=tk.W)
            self.percent_labels.append(percent_label)
        
        # File input frame
        file_frame = ttk.LabelFrame(right_panel, text="Nhập ảnh từ file", padding="15")
        file_frame.grid(row=3, column=0, pady=(20, 0), sticky=(tk.W, tk.E))
        
        file_btn = ttk.Button(file_frame, text="Chọn ảnh", command=self.load_image)
        file_btn.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Third panel - Character Display and Top Predictions
        third_panel = ttk.Frame(main_frame)
        third_panel.grid(row=1, column=2, padx=(20, 0), sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Character preview frame
        char_frame = ttk.LabelFrame(third_panel, text="Preview ảnh", padding="15")
        char_frame.grid(row=0, column=0, pady=(0, 20), sticky=(tk.W, tk.E))
        
        # Character preview (28x28 scaled up)
        self.char_preview = tk.Canvas(char_frame, width=112, height=112, bg='white', relief="sunken", bd=2)
        self.char_preview.grid(row=0, column=0, pady=(0, 15))
        
        # Character info
        char_info_frame = ttk.Frame(char_frame)
        char_info_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        ttk.Label(char_info_frame, text="Kích thước:", font=("Arial", 10, "bold")).grid(row=0, column=0, sticky=tk.W, pady=2)
        self.char_size_label = ttk.Label(char_info_frame, text="0 x 0", font=("Arial", 10))
        self.char_size_label.grid(row=0, column=1, padx=(10, 0), pady=2, sticky=tk.W)
        
        ttk.Label(char_info_frame, text="Độ sáng:", font=("Arial", 10, "bold")).grid(row=1, column=0, sticky=tk.W, pady=2)
        self.char_brightness_label = ttk.Label(char_info_frame, text="0%", font=("Arial", 10))
        self.char_brightness_label.grid(row=1, column=1, padx=(10, 0), pady=2, sticky=tk.W)
        
        # Top predictions detailed frame
        predictions_frame = ttk.LabelFrame(third_panel, text="Chi tiết dự đoán", padding="15")
        predictions_frame.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        # Top-5 predictions with more details
        self.detailed_labels = []
        self.detailed_bars = []
        self.detailed_percents = []
        
        for i in range(5):
            # Row frame
            row_frame = ttk.Frame(predictions_frame)
            row_frame.grid(row=i, column=0, sticky=(tk.W, tk.E), pady=3)
            
            # Rank label
            rank_label = ttk.Label(row_frame, text=f"{i+1}.", font=("Arial", 12, "bold"), 
                                  foreground="#2c3e50", width=3)
            rank_label.grid(row=0, column=0, sticky=tk.W)
            
            # Character label
            char_label = ttk.Label(row_frame, text="-", font=("Arial", 16, "bold"), 
                                  foreground="#e74c3c", width=3)
            char_label.grid(row=0, column=1, padx=(5, 10), sticky=tk.W)
            self.detailed_labels.append(char_label)
            
            # Confidence bar
            bar = ttk.Progressbar(row_frame, length=150, mode='determinate')
            bar.grid(row=0, column=2, padx=(0, 10), sticky=(tk.W, tk.E))
            self.detailed_bars.append(bar)
            
            # Confidence percentage
            percent_label = ttk.Label(row_frame, text="0%", font=("Arial", 10), 
                                    foreground="#7f8c8d", width=6)
            percent_label.grid(row=0, column=3, sticky=tk.W)
            self.detailed_percents.append(percent_label)
            
            # Configure column weights
            row_frame.columnconfigure(2, weight=1)
        
        # Configure grid weights
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.columnconfigure(2, weight=1)
        left_panel.columnconfigure(0, weight=1)
        right_panel.columnconfigure(0, weight=1)
        third_panel.columnconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.columnconfigure(1, weight=1)
        settings_frame.columnconfigure(1, weight=1)
        results_frame.columnconfigure(1, weight=1)
        file_frame.columnconfigure(0, weight=1)
        char_frame.columnconfigure(0, weight=1)
        predictions_frame.columnconfigure(0, weight=1)
        
        # Bind keyboard shortcuts
        self.root.bind("<Return>", lambda e: self.recognize_handwriting())
        self.root.bind("<Control-r>", lambda e: self.clear_canvas())
        
        # Status bar
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=2, column=0, columnspan=3, pady=(20, 0), sticky=(tk.W, tk.E))
        
        self.status_label = ttk.Label(status_frame, text="Sẵn sàng nhận diện", 
                                     font=("Arial", 10), foreground="#7f8c8d")
        self.status_label.grid(row=0, column=0, sticky=tk.W)
        
        if self.model is None:
            self.status_label.config(text="⚠️ Model chưa được load", foreground="#e74c3c")
        else:
            self.status_label.config(text="✅ Model đã sẵn sàng", foreground="#27ae60")
        
        # Initialize canvas
        self.clear_canvas()
    
    def start_draw(self, event):
        """Start drawing on canvas"""
        self.drawing = True
        self.last_x = event.x
        self.last_y = event.y
    
    def draw(self, event):
        """Draw on canvas"""
        if self.drawing:
            x, y = event.x, event.y
            if self.last_x and self.last_y:
                # Draw line
                self.canvas.create_line(self.last_x, self.last_y, x, y, 
                                      fill='white', width=self.brush_size, 
                                      capstyle=tk.ROUND, smooth=True)
            self.last_x = x
            self.last_y = y
    
    def stop_draw(self, event):
        """Stop drawing on canvas"""
        self.drawing = False
        self.last_x = None
        self.last_y = None
    
    def update_brush_size(self, event=None):
        """Update brush size"""
        self.brush_size = self.brush_var.get()
    
    def clear_canvas(self):
        """Clear the canvas"""
        self.canvas.delete("all")
        self.canvas.configure(bg='black')
        self.current_image = None
        
        # Clear results
        for i, label in enumerate(self.result_labels):
            label.config(text=f"Top {i+1}: -")
        for bar in self.confidence_bars:
            bar['value'] = 0
        for percent_label in self.percent_labels:
            percent_label.config(text="0%")
        
        self.status_label.config(text="Canvas đã được xóa", foreground="#7f8c8d")
        
        # Clear character preview
        self.char_preview.delete("all")
        self.char_preview.configure(bg='white')
        self.char_size_label.config(text="0 x 0")
        self.char_brightness_label.config(text="0%")
        
        # Clear detailed predictions
        for i in range(5):
            self.detailed_labels[i].config(text="-", foreground="#e74c3c")
            self.detailed_bars[i]['value'] = 0
            self.detailed_percents[i].config(text="0%")
    
    def update_character_preview(self, image):
        """Update the character preview canvas with the processed image"""
        try:
            # Clear previous content
            self.char_preview.delete("all")
            
            # Scale up the 28x28 image to 112x112 (4x scale)
            scale_factor = 4
            scaled_width = 28 * scale_factor
            scaled_height = 28 * scale_factor
            
            # Create a PIL image from numpy array
            pil_image = Image.fromarray(image)
            
            # Scale up the image
            scaled_image = pil_image.resize((scaled_width, scaled_height), Image.Resampling.NEAREST)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(scaled_image)
            
            # Display on preview canvas
            self.char_preview.create_image(0, 0, anchor=tk.NW, image=photo)
            self.char_preview.image = photo  # Keep reference
            
            # Update character info
            self.char_size_label.config(text=f"{image.shape[1]} x {image.shape[0]}")
            
            # Calculate brightness (percentage of white pixels)
            total_pixels = image.shape[0] * image.shape[1]
            white_pixels = np.sum(image > 127)
            brightness = (white_pixels / total_pixels) * 100
            self.char_brightness_label.config(text=f"{brightness:.1f}%")
            
        except Exception as e:
            print(f"Error updating character preview: {e}")
    
    def get_canvas_image(self):
        """Get image from canvas using a more reliable method"""
        try:
            # Get all canvas items
            canvas_items = self.canvas.find_all()
            
            if not canvas_items:
                return np.zeros((28, 28), dtype=np.uint8)
            
            # Create a larger image to capture the drawing
            capture_width = self.canvas_width
            capture_height = self.canvas_height
            
            # Create a PIL image with the same size as canvas
            pil_image = Image.new('RGB', (capture_width, capture_height), 'black')
            
            # Get canvas coordinates and create a drawing
            draw = ImageDraw.Draw(pil_image)
            
            # Process each canvas item
            for item_id in canvas_items:
                item_type = self.canvas.type(item_id)
                
                if item_type == "line":
                    # Get line coordinates
                    coords = self.canvas.coords(item_id)
                    if len(coords) >= 4:
                        x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
                        # Get line width
                        width = self.canvas.itemcget(item_id, "width")
                        if not width:
                            width = self.brush_size
                        else:
                            width = int(float(width))
                        
                        # Draw line on PIL image
                        draw.line([(x1, y1), (x2, y2)], fill='white', width=width)
                
                elif item_type == "oval":
                    # Handle circles/ovals if any
                    coords = self.canvas.coords(item_id)
                    if len(coords) >= 4:
                        x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
                        draw.ellipse([x1, y1, x2, y2], fill='white')
            
            # Convert to grayscale
            gray_image = pil_image.convert('L')
            
            # Resize to 28x28
            resized_image = gray_image.resize((28, 28), Image.Resampling.LANCZOS)
            
            # Convert to numpy array
            result_image = np.array(resized_image)
            
            # Update character preview
            self.update_character_preview(result_image)
            
            return result_image
            
        except Exception as e:
            print(f"Error getting canvas image: {e}")
            # Fallback: create a simple 28x28 black image
            return np.zeros((28, 28), dtype=np.uint8)
    
    def save_sample(self):
        """Save current canvas as sample"""
        try:
            # Get canvas image and save
            image = self.get_canvas_image()
            if image is None or np.sum(image) == 0:
                messagebox.showwarning("Cảnh báo", "Vui lòng vẽ một ký tự trước!")
                return
            
            # Create samples directory
            samples_dir = "samples"
            os.makedirs(samples_dir, exist_ok=True)
            
            # Save image
            timestamp = int(time.time())
            filename = f"sample_{timestamp}.png"
            filepath = os.path.join(samples_dir, filename)
            
            # Convert to PIL and save
            pil_image = Image.fromarray(image)
            pil_image.save(filepath)
            
            messagebox.showinfo("Thành công", f"Đã lưu mẫu: {filename}")
            self.status_label.config(text=f"Đã lưu mẫu: {filename}", foreground="#27ae60")
                
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi lưu mẫu: {str(e)}")
            print(f"Save error: {e}")
    
    def load_image(self):
        """Load image from file"""
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.gif")]
        )
        
        if file_path:
            try:
                # Load and preprocess image
                image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    messagebox.showerror("Lỗi", "Không thể đọc file ảnh!")
                    return
                
                # Store original image for recognition
                original_image = image.copy()
                
                # Resize to canvas size for display
                display_image = cv2.resize(image, (self.canvas_width, self.canvas_height))
                
                # Clear canvas and draw image
                self.clear_canvas()
                self.canvas.configure(bg='white')
                
                # Convert to PIL and display
                pil_image = Image.fromarray(display_image)
                photo = ImageTk.PhotoImage(pil_image)
                
                # Display on canvas
                self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                self.canvas.image = photo  # Keep reference
                
                # Store current image
                self.current_image = original_image
                
                # Auto recognize the loaded image
                self.recognize_loaded_image(original_image)
                
                messagebox.showinfo("Thành công", "Đã load ảnh và nhận diện thành công!")
                self.status_label.config(text=f"Đã load ảnh: {os.path.basename(file_path)}", foreground="#27ae60")
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Lỗi khi load ảnh: {str(e)}")
                print(f"Load image error: {e}")
    
    def recognize_loaded_image(self, image):
        """Recognize loaded image without requiring canvas drawing"""
        if self.model is None:
            messagebox.showerror("Lỗi", "Model chưa được load!")
            return
        
        try:
            self.status_label.config(text="Đang xử lý ảnh...", foreground="#f39c12")
            self.root.update()
            
            # Advanced image preprocessing for all types of images
            # Convert to grayscale if needed (handles color images)
            if len(image.shape) == 3:
                gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray_image = image.copy()
            
            # Apply advanced preprocessing
            # 1. Noise reduction
            denoised = cv2.medianBlur(gray_image, 3)
            
            # 2. Adaptive thresholding to handle various lighting conditions
            # This works better than simple threshold for varied backgrounds
            adaptive_thresh = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )
            
            # 3. Morphological operations to clean up the image
            kernel = np.ones((2,2), np.uint8)
            cleaned = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_CLOSE, kernel)
            
            # 4. Resize to 28x28
            resized_image = cv2.resize(cleaned, (28, 28))
            
            # 5. Smart inversion - determine if we need to invert based on text density
            # Count pixels in center region to determine text vs background
            center_region = resized_image[8:20, 8:20]  # Center 12x12 region
            center_mean = np.mean(center_region)
            overall_mean = np.mean(resized_image)
            
            # If center is darker than overall, likely black text on white background
            # If center is lighter than overall, likely white text on black background
            if center_mean < overall_mean - 20:  # Black text on white background
                resized_image = 255 - resized_image
                print(f"Inverted: black text on white background detected")
            elif center_mean > overall_mean + 20:  # White text on black background
                print(f"No inversion needed: white text on black background detected")
            else:
                # Ambiguous case - use overall brightness
                if overall_mean > 127:
                    resized_image = 255 - resized_image
                    print(f"Inverted: ambiguous case, using brightness threshold")
                else:
                    print(f"No inversion: ambiguous case, using brightness threshold")
            
            # Update character preview
            self.update_character_preview(resized_image)
            
            # Preprocess image
            processed_image = self.preprocess_image(resized_image)
            
            # Make prediction
            self.status_label.config(text="Đang nhận diện...", foreground="#f39c12")
            self.root.update()
            
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get top-5 predictions
            top5_indices = np.argsort(predictions[0])[-5:][::-1]
            top5_probs = predictions[0][top5_indices]
            
            # Update top-3 results (right panel)
            for i, (idx, prob) in enumerate(zip(top5_indices[:3], top5_probs[:3])):
                if i < 3:
                    # Handle label mapping
                    predicted_char = self.label_dictionary.get(idx, chr(65 + idx) if idx < 26 else str(idx))
                    confidence = prob * 100
                    
                    self.result_labels[i].config(text=f"Top {i+1}: {predicted_char}")
                    self.confidence_bars[i]['value'] = confidence
                    self.percent_labels[i].config(text=f"{confidence:.1f}%")
            
            # Update detailed top-5 results (third panel)
            for i, (idx, prob) in enumerate(zip(top5_indices, top5_probs)):
                if i < 5:
                    # Handle label mapping
                    predicted_char = self.label_dictionary.get(idx, chr(65 + idx) if idx < 26 else str(idx))
                    confidence = prob * 100
                    
                    self.detailed_labels[i].config(text=predicted_char)
                    self.detailed_bars[i]['value'] = confidence
                    self.detailed_percents[i].config(text=f"{confidence:.1f}%")
                    
                    # Color code based on confidence
                    if confidence > 80:
                        self.detailed_labels[i].config(foreground="#27ae60")  # Green
                    elif confidence > 50:
                        self.detailed_labels[i].config(foreground="#f39c12")  # Orange
                    else:
                        self.detailed_labels[i].config(foreground="#e74c3c")  # Red
            
            # Get top character for status
            top_char = self.detailed_labels[0]['text']
            self.status_label.config(text=f"Đã nhận diện: {top_char}", foreground="#27ae60")
            print(f"Loaded image prediction: {top5_indices}, Probabilities: {top5_probs}")
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi nhận diện ảnh: {str(e)}")
            print(f"Recognition error: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.config(text="Lỗi nhận diện", foreground="#e74c3c")
    
    def preprocess_image(self, image):
        """Preprocess image for model input"""
        try:
            # Default preprocessing
            image = image.astype(np.float32) / 255.0
            image = image.reshape(1, 28, 28, 1)
            return image
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            # Fallback preprocessing
            image = image.astype(np.float32) / 255.0
            image = image.reshape(1, 28, 28, 1)
            return image
    
    def recognize_handwriting(self):
        """Recognize handwritten character"""
        if self.model is None:
            messagebox.showerror("Lỗi", "Model chưa được load!")
            return
        
        # Get image from canvas
        try:
            self.status_label.config(text="Đang xử lý ảnh...", foreground="#f39c12")
            self.root.update()
            
            image = self.get_canvas_image()
            if image is None or np.sum(image) == 0:
                messagebox.showwarning("Cảnh báo", "Vui lòng vẽ một ký tự trước!")
                self.status_label.config(text="Vui lòng vẽ ký tự", foreground="#e74c3c")
                return
            
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            self.status_label.config(text="Đang nhận diện...", foreground="#f39c12")
            self.root.update()
            
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get top-5 predictions
            top5_indices = np.argsort(predictions[0])[-5:][::-1]
            top5_probs = predictions[0][top5_indices]
            
            # Update top-3 results (right panel)
            for i, (idx, prob) in enumerate(zip(top5_indices[:3], top5_probs[:3])):
                if i < 3:
                    # Handle label mapping
                    predicted_char = self.label_dictionary.get(idx, chr(65 + idx) if idx < 26 else str(idx))
                    confidence = prob * 100
                    
                    self.result_labels[i].config(text=f"Top {i+1}: {predicted_char}")
                    self.confidence_bars[i]['value'] = confidence
                    self.percent_labels[i].config(text=f"{confidence:.1f}%")
            
            # Update detailed top-5 results (third panel)
            for i, (idx, prob) in enumerate(zip(top5_indices, top5_probs)):
                if i < 5:
                    # Handle label mapping
                    predicted_char = self.label_dictionary.get(idx, chr(65 + idx) if idx < 26 else str(idx))
                    confidence = prob * 100
                    
                    self.detailed_labels[i].config(text=predicted_char)
                    self.detailed_bars[i]['value'] = confidence
                    self.detailed_percents[i].config(text=f"{confidence:.1f}%")
                    
                    # Color code based on confidence
                    if confidence > 80:
                        self.detailed_labels[i].config(foreground="#27ae60")  # Green
                    elif confidence > 50:
                        self.detailed_labels[i].config(foreground="#f39c12")  # Orange
                    else:
                        self.detailed_labels[i].config(foreground="#e74c3c")  # Red
            
            # Get top character for status
            top_char = self.detailed_labels[0]['text']
            self.status_label.config(text=f"Đã nhận diện: {top_char}", foreground="#27ae60")
            print(f"Prediction: {top5_indices}, Probabilities: {top5_probs}")
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi nhận diện: {str(e)}")
            print(f"Recognition error: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.config(text="Lỗi nhận diện", foreground="#e74c3c")

def main():
    """Main function"""
    root = tk.Tk()
    
    # Set window icon and style
    try:
        root.iconbitmap("icon.ico")
    except:
        pass
    
    # Configure style
    style = ttk.Style()
    style.theme_use('clam')
    
    app = HandWritingRecognitionGUI(root)
    
    # Center window
    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - (root.winfo_width() // 2)
    y = (root.winfo_screenheight() // 2) - (root.winfo_height() // 2)
    root.geometry(f"+{x}+{y}")
    
    # Make window resizable
    root.resizable(True, True)
    
    root.mainloop()

if __name__ == "__main__":
    main()
