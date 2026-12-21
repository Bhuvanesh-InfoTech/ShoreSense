from ultralytics import YOLO

def load_detector(path='models/best.pt'):
    return YOLO(path)

def detect_species(image, model, conf=0.25):
    """image: PIL image or path. Returns the best detection, or None if no animal is found."""
    r = model.predict(image, conf=conf, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    b = r.boxes[int(r.boxes.conf.argmax())]
    return {'species': r.names[int(b.cls)], 'confidence': float(b.conf),
            'box': [round(v) for v in b.xyxy[0].tolist()],
            'plot': r.plot()[:, :, ::-1]}   # RGB image with boxes
