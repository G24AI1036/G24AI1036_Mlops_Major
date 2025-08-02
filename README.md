G24AI1036_Mlops_Major: End-to-End MLOps Pipeline for California Housing

This repository hosts my M.Tech Data Engineering coursework project at IIT Jodhpur. It implements a robust MLOps pipeline for a Linear Regression model trained on the California Housing dataset. The pipeline emphasizes scalability, reproducibility, and automation, covering data preprocessing, model training, quantization, deployment, and CI/CD workflows.
Project Highlights

End-to-End MLOps: Comprehensive pipeline from data preprocessing to model deployment.
California Housing Dataset: Predicts housing prices using scikit-learn’s dataset.
Linear Regression: Simple yet effective model with performance metrics (R², MSE).
Manual Quantization: Custom uint8 quantization for model compression.
Dockerized Deployment: Containerized environment for consistent execution.
CI/CD Automation: GitHub Actions for automated testing, training, and deployment.
Unit Testing: Ensures reliability of core components.

Table of Contents

Project Highlights
Project Structure
Prerequisites
Installation
Usage
Docker Setup
CI/CD Pipeline
Model Performance
Reflection
Maintainer
License

Project Structure
G24AI1036_Mlops_Major/
├── src/                  
│   ├── train.py          # Model training script
│   ├── predict.py        # Inference with trained model
│   ├── quantize.py       # Model quantization and dequantization
│   └── utils.py          # Shared utility functions
├── tests/                
│   └── test_train.py     # Unit tests for training pipeline
├── Dockerfile            # Docker configuration for containerized execution
├── requirements.txt      # Python dependencies
├── .github/workflows/    
│   └── ci.yml            # GitHub Actions CI/CD configuration
└── README.md             # Project documentation

Prerequisites

Python: Version 3.10 or higher
Docker: For containerized execution
Git: For cloning the repository
pip: For installing dependencies
pytest: For running unit tests

Installation

Clone the repository:
git clone https://github.com/G24AI1036/G24AI1036_Mlops_Major.git
cd G24AI1036_Mlops_Major


Set up a virtual environment (recommended):
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate


Install dependencies:
pip install -r requirements.txt



Usage
Run the pipeline components in the following order:

Train the Linear Regression model:
python src/train.py

This trains the model on the California Housing dataset and saves it using joblib.

Quantize the model:
python src/quantize.py

Applies manual uint8 quantization and validates performance post-dequantization.

Generate predictions:
python src/predict.py

Loads the trained model and generates predictions.

Run unit tests:
pytest tests/

Verifies the integrity of the training and quantization pipelines.


Docker Setup
To run the pipeline in a Docker container:

Build the Docker image:
docker build -t housing-mlops .


Run the container:
docker run housing-mlops

The container executes the prediction module and outputs results to the console.


Ensure Docker is installed and running on your system.
CI/CD Pipeline
The repository includes a GitHub Actions workflow (.github/workflows/ci.yml) that automates:

Unit Testing: Runs pytest to validate code integrity.
Model Training: Executes train.py and quantize.py.
Docker Build: Builds and verifies the Docker image.

The pipeline triggers on every push to the main branch, ensuring continuous integration and reproducibility.
Model Performance
The Linear Regression model achieves the following metrics on the California Housing dataset:



Metric
Value



R² Score
~0.575


MSE
~0.555


The quantized model (uint8) maintains performance comparable to the original, demonstrating effective compression.
Reflection
This project provided hands-on experience with MLOps principles, including data preprocessing, model training, quantization, containerization, and CI/CD automation. It highlighted the importance of reproducibility, testing, and pipeline automation in building robust machine learning systems. Working on this assignment deepened my understanding of scalable ML workflows and their real-world applications.



