from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

video_path = "C:\\Users\\chaud\\Downloads\\Problem Statement Scenario1.mp4"
cap = cv2.VideoCapture(video_path)

unique_ids = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, conf=0.3)

    annotated_frame = results[0].plot()

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        for i in ids:
            unique_ids.add(i)

    cv2.putText(annotated_frame, f"Count: {len(unique_ids)}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2)

    cv2.imshow("Bug Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Final Unique Bug Count:", len(unique_ids))