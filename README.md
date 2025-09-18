Violence Detection Using Deep Learning and CCTV Streams

This project implements a real-time violence detection system using deep learning and computer vision.
It captures video from a webcam or uploaded files, processes the frames, and identifies potential violence events.
When violence is detected, an alert is logged into a MongoDB database and displayed on a Streamlit dashboard for monitoring.

Features

Real-time violence detection from webcam or uploaded video streams

Deep learning model based on R(2+1)D ResNet, pretrained on Kinetics-400

Frame preprocessing with normalization and resizing

Threshold-based detection with temporal smoothing to reduce false alarms

Alerts stored securely in MongoDB

Streamlit dashboard with two main panels:
Detection Panel: Live detection with probability overlay on video feed
Admin Panel: View, filter, and analyze logged alerts from MongoDB

Tech Stack

Programming Language: Python 3.10+

Deep Learning: PyTorch, Torchvision

Video Processing: OpenCV

Dashboard and UI: Streamlit

Database: MongoDB

Data Handling and Visualization: NumPy, Pillow, Matplotlib, Pandas

Installation

Clone this repository:
git clone https://github.com/your-username/violence-detection.git
cd violence-detection

Create and activate a virtual environment:
python -m venv venv
source venv/bin/activate (Linux/Mac)
venv\Scripts\activate (Windows)

Install the dependencies:
pip install -r requirements.txt

Configure MongoDB:

Update the config.py file with your MongoDB connection URI.

Ensure MongoDB is running locally or on your chosen server.

Usage
To launch the Streamlit dashboard and start real-time monitoring:
streamlit run app.py

Upload a video file or use the webcam stream for detection.
Detected events will be logged in MongoDB and displayed on the dashboard.

Future Enhancements

Deploy model as a microservice with REST API support

Add multi-camera monitoring support

Fine-tune model on specialized violence datasets

Integrate role-based access control for the admin panel

