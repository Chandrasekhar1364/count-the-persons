from ultralytics import YOLO
import os
# model called yolov8 extra large for accurate detection
model = YOLO("yolov8x.pt") 
# images folder
folder_path = "ccamera"
# predict the images in the folder
results = model.predict(folder_path, conf=0.25)
# images results
for i, result in enumerate(results):
    print(f"\nImage {i+1} results:")
    # stores in it
    people_boxes = []
#    detect people from corners 
    for box, cls in zip(result.boxes.xyxy, result.boxes.cls):
        # 0 index is for images
        if int(cls) == 0: 
            # into nrml list
            people_boxes.append(box.tolist())
            # length of the people
    print(f"Detected {len(people_boxes)} people")