# Real-Time Sign Language to Text & Speech Conversion

**Real-time Sign Language Recognition and Translation system** converts **American Sign Language (ASL) gestures into text and speech** using **Deep Learning and Computer Vision**. The project is designed to bridge the communication gap between the deaf community (signers) and the hearing community (non-signers) through an accessible, interactive, and intelligent web-based solution.

---

## 🧩 Problem Statement

Sign language is a complete visual language with its own grammar and syntax, used by millions worldwide. However, real-time interpretation for non-signers remains limited due to:

* Variations in lighting and background
* Differences in hand shape, speed, and signing styles
* Temporal dynamics of gestures
* Lack of accessible, real-time translation tools

FINQL addresses these challenges using **MediaPipe-based hand tracking** and a **CNN-based gesture recognition model**, integrated into a real-time web application.

---

## 🎯 Project Objectives

* Recognize **26 static ASL alphabet gestures (A–Z)** in real time
* Convert gestures into **coherent text output**
* Generate **speech output** from recognized text
* Support **multi-language speech synthesis** (English & Hindi)
* Provide a **web-based interface** accessible through any webcam

---

## 🧠 System Architecture

FINQL consists of three core components:

### 1️⃣ CNN Model (Gesture Recognition Engine)

* Trained on a custom ASL A–Z dataset
* Classifies hand gestures into 26 alphabet classes
* Input: 128×128 grayscale image

### 2️⃣ Backend (Flask Server)

* Handles frame processing and inference
* Integrates CNN model predictions
* Manages text generation, translation, and text-to-speech

### 3️⃣ Frontend (Web Interface)

* Captures live webcam feed
* Displays real-time predictions
* Allows users to play speech output

---

## 🔄 Workflow

1. **Frame Capture** – Capture live video frame from webcam
2. **Hand Detection** – Detect and isolate hand using MediaPipe
3. **Preprocessing** – Crop, resize to 128×128, convert to grayscale
4. **CNN Prediction** – Predict ASL character (A–Z)
5. **Prediction Stabilization** – Buffer-based smoothing
6. **Text → Translation → Speech Output**
   
---

## 👁️ Computer Vision Pipeline

* MediaPipe detects **21 hand landmarks** in real time
* Bounding box is dynamically created around the hand
* Background noise is removed via landmark-based cropping
* Final image is normalized and fed into the CNN

This approach significantly improves accuracy, robustness to lighting, and performance speed.

<img width="861" height="697" alt="image" src="https://github.com/user-attachments/assets/aabf6a6b-992d-474a-8579-7307112f2b7b" />


---

## 🧠 CNN Model Architecture

* **Input:** 128×128 grayscale image
* **Convolutional Layers:**

  * Conv2D (32 filters)
  * Conv2D (64 filters)
  * Conv2D (128 filters)
* Each layer followed by:

  * MaxPooling
  * Batch Normalization
  * Dropout (0.25)
* **Optimizer:** AdamW
* **Learning Rate:** 1e-4
* **Output:** Softmax activation for 26 classes (A–Z)

<img width="861" height="697" alt="image" src="https://github.com/user-attachments/assets/91eb03e5-a012-4cad-b54f-aeac96ad463a" />

---

## 🌐 Web Interface Features

* 📷 Live webcam feed
* 📝 Real-time text display
* 🔊 Text-to-speech output
* 🌍 Multi-language speech (English & Hindi)
* ✋ Gesture-based controls:

  * 👍 Thumbs-up → Insert space
  * ✌️ V-sign → Delete last character

---
### 🔹 ASL Dataset 

<img width="861" height="697" alt="image" src="https://github.com/user-attachments/assets/059fb559-2185-4280-9eb5-234b864b24f1" />

### 🔹 System Architecture

<img width="861" height="696" alt="image" src="https://github.com/user-attachments/assets/e26189d4-37c2-4a0f-a045-aff3d3a04328" />

### 🔹 Computer Vision 

<img width="861" height="697" alt="image" src="https://github.com/user-attachments/assets/884c3df2-2302-4e66-ae9f-d9404c8a290c" />

### 🔹 Real-Time Text Output

<img width="1665" height="843" alt="image" src="https://github.com/user-attachments/assets/ae9c08c2-e1e1-4c85-9fbf-673ded6c2a9a" />

---

## 📊 Dataset & Experimental Setup

* **Dataset:** Custom ASL A–Z dataset
* **Image Size:** 128×128 grayscale
* **Data Augmentation:** Rotation, zoom, brightness variations
* **Train–Validation Split:**

  * 80% Training (~20,800 images)
  * 20% Validation (~5,200 images)

### Hardware

* Intel i5 CPU
* 8GB RAM
* No GPU used

### Software

* Python
* TensorFlow / Keras
* OpenCV
* MediaPipe
* Flask

---

## 📈 Results & Performance

* **Validation Accuracy:** 95.8%
* **Real-Time Performance:** 20–25 FPS
* Smooth and responsive user experience
* Strong generalization across different users and environments

---

## ✅ Advantages of Landmark-Based Approach

* Reduced background complexity
* Robust under varying lighting conditions
* Faster inference due to smaller cropped images
* Improved consistency across different users

---

## 🚀 Future Enhancements

* Support for **numbers (0–9)** and common phrases
* **Word-level recognition** using LSTM or Transformer models
* Mobile-friendly or native application
* Cloud deployment using Docker and AWS/GCP

---

## 🛠️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/your-username/finql.git
cd finql

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
venv\\Scripts\\activate
# Mac/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

---

## ▶️ Usage

1. Open browser and go to `http://127.0.0.1:5000/`
2. Allow webcam access
3. Show ASL gestures in front of the camera
4. View live text predictions
5. Click buttons to hear speech output

---

## 📜 License

This project is developed for academic and research purposes.

---

⭐ If you find this project useful, feel free to **star the repository** and contribute!
