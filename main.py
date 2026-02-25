from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# Allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model = YOLO("best.pt")

@app.get("/")
def read_root():
    return {"message": "AI Nutrition Detection API Running"}

@app.post("/detect")
async def detect_food(file: UploadFile = File(...)):
    
    file_location = "temp.jpg"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model(file_location)

    detections = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls)
            class_name = model.names[class_id]
            confidence = float(box.conf)
            
            detections.append({
                "class": class_name,
                "confidence": round(confidence, 2)
            })

    os.remove(file_location)

    return {"detections": detections}