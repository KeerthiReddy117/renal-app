Deep Learning-Based Segmentation and Diagnosis of Renal Calculi
Overview
This web-based application uses Deep Learning (U-Net and YOLOv8) to segment the kidney region and detect renal calculi (kidney stones) from CT scans. It provides real-time diagnostic assistance, including stone measurement and severity classification.

Tech Stack
Python
Deep Learning: PyTorch, U-Net (Segmentation), YOLOv8 (Detection)
Web Framework: Streamlit
Image Processing: OpenCV
Installation
Clone this repository to your local machine:
git clone https://github.com/KeerthiReddy117/renal-app.gitcd renal-app
Install the required dependencies:
bash

pip install -r requirements.txt
Run the application:
bash

streamlit run app.py
Features
Automated Kidney Segmentation: Uses U-Net to isolate the kidney region from surrounding tissues.
Real-time Stone Detection: Utilizes YOLOv8 for fast and accurate stone localization.
Severity Analysis: Calculates stone dimensions (mm) and classifies severity (e.g., Critical, Mild).
Benchmarking: Compares the proposed model against traditional algorithms like SVM and VGG16.
Patient History: Maintains a log of diagnoses and allows CSV export.
