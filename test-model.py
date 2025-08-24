from ultralytics import YOLO

# 检测模型前向传播是否可行  查看模型亦可    yolov8-ghost-p2++  yolov8-ghost-1-p2++
CFG = 'D:/profiles/ultralytics-8.1.0/ultralytics/cfg/models/myself/yolov8-VoVGSCSP-4-p2-p5++GSConv+1.yaml'     #myTT100K/   myVisDrone/   myself/
# SOURCE = ASSETS / 'bus.jpg'
# TMP = (ROOT / '../tests/tmp').resolve()  # temp directory for test files



"""Test the forward pass of the YOLO model."""
model = YOLO(CFG)
# model(source=None, imgsz=640, augment=True)  # also test no source and augment



