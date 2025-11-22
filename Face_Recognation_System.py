import cv2
import pickle
import numpy as np 
import os

cap = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier('data/haarcascade_frontalface_default.xml')

faces_Data = []
i = 0
name = input("Enter Your Name: ")

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)  # Allows window resizing

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cropImage = frame[y:y+h, x:x+w]
        resized_image = cv2.resize(cropImage, (50, 50))

        if len(faces_Data) < 100 and i % 10 == 0:
            faces_Data.append(resized_image)
        i += 1

        cv2.putText(frame, str(len(faces_Data)), (50, 50), cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 255), 1)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 50, 255), 1)

    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Convert to NumPy and reshape
faces_Data = np.asarray(faces_Data)
faces_Data = faces_Data.reshape(100, -1)

# --- Save the name ---
if not os.path.exists('data'):
    os.makedirs('data')

if 'name.pkl' not in os.listdir('data'):
    names = [name.strip()] * 100
    with open('data/name.pkl', 'wb') as f:
        pickle.dump(names, f)
else:
    with open('data/name.pkl', 'rb') as f:
        names = pickle.load(f)
    names = names + [name.strip()] * 100
    with open('data/name.pkl', 'wb') as f:
        pickle.dump(names, f)

# --- Save the face data ---
if 'face_data.pkl' not in os.listdir('data'):
    with open('data/face_data.pkl', 'wb') as f:
        pickle.dump(faces_Data, f)
else:
    with open('data/face_data.pkl', 'rb') as f:
        old_faces = pickle.load(f)
    all_faces = np.append(old_faces, faces_Data, axis=0)
    with open('data/face_data.pkl', 'wb') as f:
        pickle.dump(all_faces, f)
