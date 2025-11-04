from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "C:/Users/shard/OneDrive/Desktop/ERICR Robotics/runs/detect/train4/weights/best.onnx",
    "C:/Users/shard/OneDrive/Desktop/ERICR Robotics/runs/detect/train4/weights/best_int8.onnx",
    weight_type=QuantType.QInt8
)
