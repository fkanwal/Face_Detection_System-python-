
from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os

# Initialize webcam and face detector
cap = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

# --- Load Labels and Face Data Safely ---
try:
    with open('data/name.pkl', 'rb') as f:
        Labels = pickle.load(f)

    with open('data/face_data.pkl', 'rb') as f:
        Faces = pickle.load(f)
except FileNotFoundError:
    print("Face data or label file not found! Run face capture code first.")
    exit()

# Convert data to correct format
Faces = np.array(Faces)
Labels = np.array([label[0].strip() if isinstance(label, list) else label.strip() for label in Labels])
 # Clean whitespace

# --- Fit the KNN model ---
if len(Faces) == 0 or len(Labels) == 0:
    print("No data found. Exiting.")
    exit()

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(Faces, Labels)

# --- Webcam loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cropImage = frame[y:y+h, x:x+w]
        resized_image = cv2.resize(cropImage, (50, 50)).flatten().reshape(1, -1)

        # Make prediction
        output = knn.predict(resized_image)
        name = str(output[0])

        # Show prediction on frame
        cv2.putText(frame, name, (x, y - 15), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 255), 2)

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
