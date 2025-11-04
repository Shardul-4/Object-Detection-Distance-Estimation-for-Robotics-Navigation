import cv2
import json

def compute_focal_length(pixel_height, real_height_m, distance_m):
    return (pixel_height * distance_m) / real_height_m

# Example usage:
# Take a calibration image with the object at a known distance D_calib (say 2.0 m).
# Measure the bbox height in pixels (h_px_calib) using a quick GUI or print from the detector.

if __name__ == "__main__":
    # Suppose measured pixel height is 300 px, object real height 0.7m at 2.0 m distance:
    h_px_calib = 300
    H = 0.7
    D = 2.0
    f = compute_focal_length(h_px_calib, H, D)
    print("f (pixels):", f)
    # Save to JSON for inference
    with open("camera_params.json", "w") as fjson:
        json.dump({"f": f}, fjson)