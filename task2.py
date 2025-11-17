import tensorflow as tf
import numpy as np

# Load TFLite model
MODEL_PATH = "simple_pretrained_model.tflite"

try:
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    print(f"Model '{MODEL_PATH}' loaded successfully!")
except Exception as e:
    print("Error loading the TFLite model:", e)
    exit()

# Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("\nInput Details:", input_details)
print("\nOutput Details:", output_details)

# Create dummy input based on model’s expected input shape
input_shape = input_details[0]['shape']
dummy_input = np.zeros(input_shape, dtype=np.float32)

# Run inference
interpreter.set_tensor(input_details[0]['index'], dummy_input)
interpreter.invoke()

# Get output
output_data = interpreter.get_tensor(output_details[0]['index'])

print("\nModel output:")
print(output_data)
