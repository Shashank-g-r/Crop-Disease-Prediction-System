# 🌱 Crop Disease Prediction System

An AI-powered Crop Disease Prediction System built using **TensorFlow, Keras, Flask, and EfficientNetB0**. This web application identifies crop diseases from plant leaf images and provides disease information, confidence scores, treatment suggestions, and preventive measures.

---

## 📌 Features

- 🌿 Detects diseases from crop leaf images
- 🤖 Deep Learning model using EfficientNetB0
- 📷 Single Image Prediction
- 📂 Batch Image Prediction
- 📊 Displays Prediction Confidence
- 💊 Recommends Suitable Pesticides
- 🌦 Weather Condition Simulation
- 📖 Detailed Disease Information
- 🛡 Prevention & Management Tips
- 🌐 User-friendly Flask Web Interface

---

## 🛠 Technologies Used

- Python
- Flask
- TensorFlow
- Keras
- EfficientNetB0
- NumPy
- OpenCV
- Pillow
- HTML
- CSS
- JavaScript
- Bootstrap
- Matplotlib

---

## 📁 Project Structure

```
Crop-Disease-Prediction-System/
│
├── datasets/
├── models/
├── static/
│   ├── css/
│   ├── js/
│   └── uploads/
│
├── templates/
│   └── index.html
│
├── crop_disease.py
├── crop_disease_train.py
├── crop_disease_predict.py
├── clean_dataset.py
├── custom_data_loader.py
├── class_indices.json
├── requirements.txt
├── training_history.png
└── README.md
```

---

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/Shashank-g-r/Crop-Disease-Prediction-System.git
```

Move into the project folder

```bash
cd Crop-Disease-Prediction-System
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
python crop_disease.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 🧠 Model Information

Model Architecture

- EfficientNetB0
- TensorFlow / Keras
- Transfer Learning
- Image Size: 224 × 224
- Multi-Class Classification

---

## 🌾 Supported Crop Diseases

### Pepper

- Bacterial Spot
- Healthy

### Potato

- Early Blight
- Late Blight
- Healthy

### Tomato

- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Healthy

---

## 📈 Training

To train the model

```bash
python crop_disease_train.py
```

Training history graph is saved as

```
training_history.png
```

---

## 📷 Prediction

Run prediction

```bash
python crop_disease_predict.py --image path_to_image.jpg
```

Batch Prediction

```bash
python crop_disease_predict.py --dir images/
```

---

## 💡 Future Improvements

- Real-time camera disease detection
- Mobile Application
- IoT Integration
- Weather API Integration
- Fertilizer Recommendation
- Disease Severity Estimation
- Grad-CAM Heatmap Visualization
- Multi-language Support

---

## 👨‍💻 Author

**Shashank G R**

GitHub

https://github.com/Shashank-g-r

---

## ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.

---

## 📜 License

This project is intended for educational and research purposes.
