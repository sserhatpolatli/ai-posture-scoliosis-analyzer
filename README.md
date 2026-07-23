# AI Posture & Scoliosis Analyzer

A machine learning and computer vision-based standalone desktop application designed to analyze human body alignment and detect posture defects, including scoliosis risks, in real-time.

## Features

*   **Posture Analysis:** Real-time tracking of neck and back alignment using shoulder, ear, and hip landmarks. Alerts the user when bad posture is sustained.
*   **Scoliosis Risk Detection:** Calculates shoulder and hip slopes to evaluate body asymmetry, distinguishing between healthy and potential scoliosis conditions in both standing and sitting positions.
*   **Custom Dataset Collection:** Built-in scripts to capture, label, and export anatomical angles into CSV format for model training.
*   **Standalone Executable Ready:** Designed to be easily compiled into independent executable (`.exe`) files for local deployment.

## Tech Stack

*   **Python 3.x**
*   **OpenCV:** Real-time camera feed and image processing.
*   **MediaPipe:** Robust pose estimation and landmark extraction.
*   **Scikit-Learn (Random Forest):** Classification models for posture and scoliosis prediction.
*   **Pandas & NumPy:** Data manipulation and vector calculations.
*   **Joblib & Pickle:** Model serialization.

## Repository Structure

### 1. Posture (Duruş) Module
*   `main_collect.py`: Captures video, calculates neck angles, and saves labeled data to `data.csv`.
*   `train_model.py`: Trains a Random Forest model on `data.csv` and outputs `model.pkl`.
*   `detection.py`: Loads `model.pkl` and provides real-time posture feedback on the webcam feed.
*   `main.py`: Base script for testing MediaPipe pose keypoints.

### 2. Scoliosis (Skolyoz) Module
*   `skolioz_data_collect.py`: Extracts shoulder/hip differences and records labeled data to `skolioz_data.csv`.
*   `skolioz_train_model.py`: Trains a classification model for scoliosis risk and outputs `skolioz_model.pkl`.
*   `skolioz_detection.py`: Real-time scoliosis risk inference with visual warning bounding boxes.

## Installation & Usage

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the desired detection script:
   ```bash
   python detection.py
   # or
   python skolioz_detection.py
   ```
