from ultralytics import YOLO, RTDETR
## CUDA_VISIBLE_DEVICES=0,1,2
if __name__ == "__main__":
    # ================== 通用训练配置 ==================
    data_path = "VOC.yaml"                # 数据集配置文件
    epochs = 300
    img_size = 640
    pretrained = False                    # 如果要加载预训练权重，可改为 True
    project_name = "evidential_deep_learning/EDL-EDR-opt"

    # ================== 模型配置列表 ==================
    model_configs = {
        # "YOLOv5nu": "ultralytics/cfg/models/v5/yolov5nu.yaml",
        # "YOLOv8n": "ultralytics/cfg/models/v8/yolov8n.yaml",
        "YOLOv10n": "ultralytics/cfg/models/v10/yolov10n.yaml",
        # "YOLOv11n": "ultralytics/cfg/models/11/yolo11n.yaml",
        # "YOLOv11n": "ssl_train/yolo11n.pt"
    }
    ##### 检查是否自动匹配
    # ================== 循环训练 ==================
    for model_name, model_cfg in model_configs.items():
        print(f"\n🚀 开始训练 {model_name} ...")

        # 加载模型
        model = YOLO(model_cfg)

        # 训练
        results = model.train(
            data=data_path,
            epochs=epochs,
            imgsz=img_size,
            pretrained=pretrained,
            project=project_name,
            name=model_name,
            device=[0],
            box=7.5,
            cls=0.5,
            edr=0.5,
            resume=False,
            # edl=1.5,
            # lamda1=0.1,
            # batch=24, workers=12  # 根据硬件可调
        )

        print(f"✅ {model_name} 训练完成！")

