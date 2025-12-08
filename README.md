# Capstone Project

This project is a multimodal deep learning system that pairs a CNN for chest CT scan classification with a DistilledGPT-2 model for text processing. The goal is to combine image features and generated text embeddings to support diagnostic decision-making. This project was created as my capstone for my B.S. in Data Science.

---

## 📌 Overview
This model brings together computer vision and natural language processing to build a simple diagnostic support pipeline. The system takes chest CT images, processes them through a CNN, and generates text explanations using a pretrained language model.

---

## ▶️ How to Run This Project
Dataset link:
https://drive.google.com/uc?id=1hol42ulZPEgUlUbNoVP6hUlJT8Kpcyvb

### 📥 Download the Dataset
This project uses a dataset hosted on Google Drive.  
To download automatically, the notebook includes a gdowm downloader.

```python
import gdown

url = "https://drive.google.com/uc?id=1hol42ulZPEgUIUbNoVP6hUlJT8Kpcyvb"

print("Downloading dataset...")
gdown.download(url, "data.zip", quiet=False)

print("Extracting dataset...")
!unzip -q data.zip -d data

print("Dataset ready!")
```

### **1. Clone the repository**
```bash
git clone https://github.com/TerenceSmithCarter/Capstone-Project.git
cd Capstone-Project
pip install -r requirements.txt
jupyter notebook Data495Capstone.ipynb
```

## 🚀 Pipeline

### **1. Image Preprocessing & Augmentation**
- Resizing, normalization, and scaling  
- Real-time augmentation to improve model generalization  

### **2. CNN Classification (TensorFlow/Keras)**
- Convolutional base + custom dense layers  
- Softmax output for 4 disease categories  

### **3. Model Evaluation**
- Accuracy  
- Confusion matrix  
- Classification report  
- Loss and accuracy curves  

### **4. Multimodal Explanation Generation**
- Uses a Hugging Face **DistilGPT-2** model  
- Generates text summaries/explanations based on model predictions  

### **5. Visualization**
- Learned CNN filters  
- Activation maps  
- Feature map inspection  

---

## 🩺 Image Classes
The system predicts one of four CT image categories:

- **Adenocarcinoma**  
- **Large Cell Carcinoma**  
- **Normal**  
- **Squamous Cell Carcinoma**

---

