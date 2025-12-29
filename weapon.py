import torch
import cv2
import numpy as np
import time

model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

WEAPON_CLASSES = {
    24: 'rifle', 25: 'shotgun', 26: 'knife', 27: 'sword',
    39: 'handgun', 40: 'pistol', 41: 'revolver', 42: 'machinegun',
    43: 'assault_rifle', 44: 'submachine_gun', 45: 'grenade',
    46: 'bat', 47: 'club', 48: 'mace', 49: 'axe', 50: 'hammer',
    51: 'chainsaw', 52: 'bow', 53: 'crossbow', 54: 'spear'
}

CONF_THRES = 0.4
IMG_SIZE = 640

def draw_detections(frame, results):
    detections = results.xyxy[0].cpu().numpy()
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        if conf > CONF_THRES and int(cls_id) in WEAPON_CLASSES:
            label = f"{WEAPON_CLASSES[int(cls_id)]}: {conf:.2f}"
            color = (0, 0, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (int(x1), int(y1) - label_size[1] - 10),
                         (int(x1) + label_size[0], int(y1)), color, -1)
            cv2.putText(frame, label, (int(x1), int(y1) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    fps_counter = 0
    fps_start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        results = model(frame)
        annotated_frame = draw_detections(frame, results)
        
        fps_counter += 1
        if fps_counter % 30 == 0:
            fps = 30 / (time.time() - fps_start_time)
            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            fps_start_time = time.time()
        
        cv2.imshow('YOLOv5 Weapon Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
