from ultralytics import YOLO

# Load a model
# myVisDrone/    mytt100K/    myself/
model = YOLO("D:/profiles/ultralytics-8.1.0/ultralytics/cfg/models/mytt100K/yolov8-C3Ghost-3-p2-p5++GSConv+3.yaml")  # build a new model from scratch
# yolov8-ghost-p2++   yolov8-ghost-1-p2++
model.load("D:/profiles/ultralytics-8.1.0/ultralytics/yolov8s.pt")  # load a pretrained model (recommended for training)

# Use the model
model.train(data="D:/profiles/ultralytics-8.1.0/ultralytics/cfg/mydatasets/my_tt100k_2021x.yaml", epochs=160, batch=8, imgsz=640, device=0, workers=0)  # train the model
# myVisDrone.yaml     myCCTSDB_2021.yaml    my_tt100k_2021x.yaml epochs=160
# metrics = model.val()  # evaluate model performance on the validation set
# results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
# path = model.export(format="onnx")  # export the model to ONNX format



