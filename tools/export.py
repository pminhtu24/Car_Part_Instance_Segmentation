from ultralytics import YOLO

model_path = "/ultralytics/Trainning_car_part_exp/train4/weights/best.pt"

model = YOLO(model_path)
model.export(format="onnx", simplify=True, data="/home/tupham/Data/Car_Part_instance_segmentation/car_part2_ylv12/data.yaml")

print("Model exported successfully to ONNX format.")