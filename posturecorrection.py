# Source - https://stackoverflow.com/a/59330103
# Posted by Brendan Jowett
# Retrieved 2026-07-13, License - CC BY-SA 4.0

import numpy as np
import cv2
import mediapipe as mp
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    )
)

pose = PoseLandmarker.create_from_options(options)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
nose_cascade = cv2.CascadeClassifier("haarcascade_mcs_nose.xml")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while 1:
    ret, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = pose.detect(mp_image)
    h, w, _ = img.shape

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        nose = landmarks[mp.tasks.vision.PoseLandmark.NOSE]
        mpx = int(nose.x * w)
        mpy = int(nose.y * h)

        left_shoulder = landmarks[mp.tasks.vision.PoseLandmark.LEFT_SHOULDER]

        right_shoulder = landmarks[mp.tasks.vision.PoseLandmark.RIGHT_SHOULDER]
    
    left_x = int(left_shoulder.x * w)
    left_y = int(left_shoulder.y * h)

    right_x = int(right_shoulder.x * w)
    right_y = int(right_shoulder.y * h)

    cv2.rectangle(img, (left_x - 10, left_y - 10), (left_x + 10, left_y + 10), (0, 0, 255), 2)
    cv2.rectangle(img, (right_x - 10, right_y - 10), (right_x + 10, right_y + 10), (0, 0, 255), 2)
    cv2.line(img, (left_x, left_y), (right_x, right_y), (0, 0, 255), 3)

    mid_x = int((left_x + right_x) / 2)
    mid_y = int((left_y + right_y) / 2)

    for (x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]

        noses = nose_cascade.detectMultiScale(roi_gray)
        for (nx,ny,nw,nh) in noses:
            cv2.rectangle(roi_color,(nx,ny),(nx+nw,ny+nh),(0,0,255),2)
            cv2.line(img, (mid_x, mid_y), (mpx, mpy), (0, 0, 255), 3)

    cv2.imshow('img',img)
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break

cap.release()
cv2.destroyAllWindows()
