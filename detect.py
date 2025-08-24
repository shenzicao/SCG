from ultralytics import YOLO


if __name__ == '__main__':
    # 直接使用预训练模型创建模型.
    # model = YOLO('yolov8n.pt')
    # model.train(**{'cfg': 'ultralytics/cfg/exp1.yaml', 'data': 'dataset/data.yaml'})

    # 使用yaml配置文件来创建模型,并导入预训练权重.
    # model = YOLO('D:/profiles/ultralytics-8.1.0/ultralytics/cfg/models/myDisDrone/yolov8-ghost-p2++.yaml')
    # model.load('D:/profiles/ultralytics-8.1.0/ultralytics/yolov8s.pt')
    # model.train(**{'cfg': 'D:/profiles/ultralytics-8.1.0/ultralytics/cfg/default.yaml',
    #                'data': 'D:/profiles/ultralytics-8.1.0/ultralytics/cfg/mydatasets/VisDrone.yaml'})
                   # 'epochs': '100', 'batch': '8', 'imgsz': '640', 'device': '0', 'workers': '0'})
    # yolov8-ghost-p2++
    # 模型验证   myDisDrone        myself            mytt100k
    model = YOLO('D:/desktop/train/1/myDisDrone/yolov8/weights/best.pt')    # train/weights/
    model.val(**{'data': 'D:/profiles/ultralytics-8.1.0/ultralytics/cfg/mydatasets/myVisDrone.yaml'})
    # myself_traffic_sign.yaml       my_tt100k_2021x.yaml      myVisDrone.yaml


    # 模型推理
    # model = YOLO('D:/profiles/ultralytics-8.1.0/runs/detect/yolov8-768-C3ghost-2-p2++/weights/best.pt')
    # model.predict(source='D:/profiles/ultralytics-8.1.0/datasets/detect/self_traffic-sign/', **{'save': True})