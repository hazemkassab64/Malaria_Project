# 🔬 Malaria Blood Cell Classification (Custom CNN vs. MobileNetV2)

An end-to-end Deep Learning project for classifying blood smear cell images into **Parasitized** (infected with malaria) and **Uninfected** (healthy) using TensorFlow/Keras, complete with an interactive **Streamlit** web application for real-time inference and model comparison.

---

## 📊 Dataset Overview

- **Source:** TensorFlow Datasets (`tfds.load('malaria')`)
- **Classes:** `parasitized` (0), `uninfected` (1)
- **Split:**
  - **Training Set:** 22,046 images (80%)
  - **Validation Set:** 2,756 images (10%)
  - **Test Set:** 2,756 images (10%)
- **Preprocessing:** Resized to `128x128` RGB and normalized to `[0, 1]`.

---

## 🧠 Models & Performance Comparison

Two architectures were trained and evaluated on the unseen test set:

| Model Architecture | Test Accuracy | Test Loss | Total Parameters | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Custom CNN** (3 Conv Blocks + Dense) | **95.97%** | **0.1547** | 4,287,809 | Trained from scratch with Dropout (0.5) & EarlyStopping |
| **MobileNetV2** (Transfer Learning) | **93.40%** | **0.1906** | 2,259,265 | ImageNet pre-trained frozen base + GlobalAveragePooling2D |

---

## 📁 Project Structure

```text
Malaria_Project/
├── best_model/
│   └── malaria_cnn_model.keras      # Saved Custom CNN model (95.97% accuracy)
├── bad_model/
│   └── malaria_mobilenetv2.keras    # Saved MobileNetV2 model (93.40% accuracy)
├── notebook/
│   └── Malaria_CNN_Training.ipynb   # Data exploration, preprocessing, training & evaluation
├── sample_images/                   # Sample test images for quick Streamlit testing
├── app.py                           # Interactive Streamlit web application
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
