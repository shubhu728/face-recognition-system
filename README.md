# face-recognition-system
1. requarement.txt:-
opencv-python
numpy
pillow

2. capture.py:-
import cv2
import os

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

user_id = input("Enter User ID: ")
path = "dataset"

cam = cv2.VideoCapture(0)
count = 0

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        count += 1
        cv2.imwrite(f"{path}/User.{user_id}.{count}.jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)

    cv2.imshow('Capturing Faces', img)

    if cv2.waitKey(1) == 27 or count >= 30:
        break

cam.release()
cv2.destroyAllWindows()

3. train.py:-
import cv2
import numpy as np
from PIL import Image
import os

path = 'dataset'
recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path,f) for f in os.listdir(path)]
    faceSamples = []
    ids = []

    for imagePath in imagePaths:
        img = Image.open(imagePath).convert('L')
        img_np = np.array(img,'uint8')

        id = int(os.path.split(imagePath)[-1].split(".")[1])
        faces = detector.detectMultiScale(img_np)

        for (x,y,w,h) in faces:
            faceSamples.append(img_np[y:y+h,x:x+w])
            ids.append(id)

    return faceSamples, ids

faces, ids = getImagesAndLabels(path)
recognizer.train(faces, np.array(ids))
recognizer.save('trainer/trainer.yml')

print("✅ Training Complete")

4. recognize.py:-
import cv2

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')

faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

names = ["", "User1", "User2"]  # Customize names

cam = cv2.VideoCapture(0)

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray,1.2,5)

    for(x,y,w,h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h,x:x+w])

        if confidence < 100:
            name = names[id]
        else:
            name = "Unknown"

        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.putText(img, name, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)

    cv2.imshow('Face Recognition', img)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()

5. Haar cascade file:-
haarcascade_frontalface_default.xml

6. README.md:-
# 😎 Face Detection & Recognition System

## 📌 Overview
This project detects and recognizes faces using OpenCV.

## 🧠 Techniques Used
- Haar Cascade (Face Detection)
- LBPH Algorithm (Face Recognition)

## ⚙️ Features
- Capture face dataset
- Train model
- Real-time recognition

## 🚀 Steps
1. Run capture.py → collect images  
2. Run train.py → train model  
3. Run recognize.py → start recognition  

## 📚 Learning
- Computer Vision
- Face Recognition
- OpenCV
