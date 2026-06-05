import tkinter as tk
from tkinter import *
from tkinter import messagebox
import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime

# ----------------- GLOBALS ----------------- #
dataset_path = "dataset"
trainer_file = "trainer.yml"
attendance_file = "attendance.csv"

os.makedirs(dataset_path, exist_ok=True)

# ----------------- TRAIN MODEL ----------------- #
def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    images = []
    labels = []

    # Sort to ensure consistent ID mapping across training and inference
    class_folders = sorted(os.listdir(dataset_path))
    
    if len(class_folders) == 0:
        messagebox.showerror("Error", "No training data found in dataset folder!")
        return

    current_id = 0

    for folder in class_folders:
        folder_path = os.path.join(dataset_path, folder)

        if not os.path.isdir(folder_path):
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)

            img = cv2.imread(img_path, 0)
            if img is None:
                continue

            images.append(img)
            labels.append(current_id)

        current_id += 1

    if len(images) == 0:
        messagebox.showerror("Error", "No valid images found for training!")
        return

    recognizer.train(images, np.array(labels))
    recognizer.save(trainer_file)

    messagebox.showinfo("Success", "Training Completed Successfully!")


# ----------------- CAPTURE IMAGES ----------------- #
def capture_images(roll_no, name):
    # Combine Roll Number and Name to make a unique folder identity
    folder_identity = f"{roll_no}_{name}"
    path = os.path.join(dataset_path, folder_identity)
    os.makedirs(path, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            cv2.imwrite(f"{path}/{count}.jpg", face)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Capturing Faces (Press Q to Stop)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or count >= 100:
            break

    cap.release()
    cv2.destroyAllWindows()

    messagebox.showinfo("Done", f"Successfully collected 100 images for {name} (Roll: {roll_no})")


# ----------------- ATTENDANCE LOGIC ----------------- #
marked = set()

def mark_attendance(roll_no, name):
    # Unique set identifier for the day so a student isn't spammed multiple times in one runtime session
    identifier = f"{roll_no}_{datetime.now().strftime('%Y-%m-%d')}"
    if identifier in marked:
        return

    # Extract clean Day, Date, and Time metrics
    now = datetime.now()
    current_day = now.strftime("%A")        # e.g., Monday
    current_date = now.strftime("%Y-%m-%d")  # e.g., 2026-06-05
    current_time = now.strftime("%H:%M:%S")  # e.g., 14:30:22

    file_exists = os.path.isfile(attendance_file)

    # Creating the log layout
    df = pd.DataFrame([[roll_no, name, current_day, current_date, current_time]], 
                      columns=["Roll No", "Name", "Day", "Date", "Time"])

    if file_exists:
        df.to_csv(attendance_file, mode='a', header=False, index=False)
    else:
        df.to_csv(attendance_file, index=False)

    marked.add(identifier)


# ----------------- TAKE ATTENDANCE ----------------- #
def take_attendance():
    if not os.path.exists(trainer_file):
        messagebox.showerror("Error", "Train model first!")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(trainer_file)

    # Use the identical sorted breakdown mapping as the train function
    class_folders = sorted(os.listdir(dataset_path))

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)

            # Confidence lower values mean a cleaner match (0 is perfect match)
            if confidence < 60 and label < len(class_folders):
                folder_name = class_folders[label]
                
                # Split 'RollNo_Name' format smoothly
                if "_" in folder_name:
                    roll_no, name = folder_name.split("_", 1)
                else:
                    roll_no, name = "Unknown", folder_name
                
                mark_attendance(roll_no, name)
                display_text = f"{roll_no}: {name}"
            else:
                display_text = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, display_text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Attendance System (Press Q to Exit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------- GUI SETUP ----------------- #
root = tk.Tk()
root.title("Face Recognition Attendance System")
root.geometry("1000x600")

title = Label(root, text="Face Recognition Attendance System",
              font=("Arial", 20, "bold"), bg="black", fg="white")
title.pack(fill=X)

left = Frame(root, bg="lightblue")
left.place(x=0, y=60, width=500, height=540)

right = Frame(root, bg="skyblue")
right.place(x=500, y=60, width=500, height=540)

# LEFT SIDE (Management Actions)
Label(left, text="Operations Panel",
      font=("Arial", 16, "bold"), bg="lightblue").pack(pady=20)

Button(left, text="Take Attendance",
       font=("Arial", 14), bg="yellow",
       command=take_attendance).pack(pady=15)

Button(left, text="Train System Model",
       font=("Arial", 14), bg="orange",
       command=train_model).pack(pady=10)

# RIGHT SIDE (Registrations Input)
Label(right, text="New Student Registration",
      font=("Arial", 16, "bold"), bg="skyblue").pack(pady=20)

Label(right, text="Enter Roll Number:", font=("Arial", 11), bg="skyblue").pack(pady=2)
roll_entry = Entry(right, font=("Arial", 14))
roll_entry.pack(pady=5)

Label(right, text="Enter Full Name:", font=("Arial", 11), bg="skyblue").pack(pady=2)
name_entry = Entry(right, font=("Arial", 14))
name_entry.pack(pady=5)

def register():
    roll = roll_entry.get().strip()
    name = name_entry.get().strip()

    if roll == "" or name == "":
        messagebox.showerror("Error", "Both Roll Number and Name fields are required!")
        return
    
    # Sanitize inputs to prevent folder creation bugs from special characters
    if "_" in roll or "_" in name:
        messagebox.showerror("Error", "Character '_' is reserved. Please avoid using it.")
        return

    capture_images(roll, name)

Button(right, text="Capture Dataset Images",
       font=("Arial", 14), bg="blue", fg="white",
       command=register).pack(pady=20)

Button(right, text="Force Train After Registration",
       font=("Arial", 14), bg="green", fg="white",
       command=train_model).pack(pady=10)

root.mainloop()