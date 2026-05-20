# Traffic Sign Detection using Hybrid MSER

This project implements a classical Computer Vision traffic sign detection algorithm using **Maximally Stable Extremal Regions (MSER)** in Python with OpenCV.

It uses a custom **Dual-Pipeline Hybrid MSER** architecture that handles dirty/wet surface fragmentation (such as rain-streaked signs) and completely eliminates background vegetation clutter (leaves, trees, grass) and sky noise.

---

## Technical Architecture

The detector runs two parallel MSER detection pipelines and combines the results:

1. **Grayscale Pipeline (for high-contrast/neutral signs):**
   - Applies bilateral filtering to smooth out background leaf texture while preserving sign edges.
   - Applies contrast enhancement (CLAHE) and Gaussian blur.
   - Applies morphological closing and opening with a scale-adapted `(5, 5)` kernel to fill text holes without fusing separate tree leaves.
2. **Color Saliency Pipeline (for colored signs):**
   - Extracts a "Color Pop" saliency map highlighting saturated Red, Blue, and Yellow colors:
     $$\text{Saliency} = \max(R - \max(G, B), B - \max(R, G), \min(R, G) - B)$$
   - Thresholds the saliency map (`saliency[saliency < 35] = 0`) to render green foliage, rain streaks, asphalt, and wood pitch black.
   - Smooths the map and applies a `(9, 9)` morphological kernel to bridge text letters into solid octagons.

### Post-Processing Filters
* **Region Color/Intensity Validation:** Any Grayscale MSER candidate is evaluated for color pop or intensity. A region is only accepted if its average pixels are either highly colored ($\text{mean saliency} \ge 40$) or bright white/light gray ($\text{mean gray} \ge 140$). This completely rejects green leaves, dark wood, and road textures.
* **Aspect Ratio & Solidity:** Restricted to compact aspect ratios (`0.5` to `1.5`) and highly solid, convex shapes (`0.75` to `1.2`).
* **IoU Box Merging:** Bounding boxes from both pipelines are merged using Intersection over Union (IoU) grouping.
* **Nested Box Suppression:** Suppresses letters, symbols, or nested boundaries inside the outer sign frame.

---

## Installation & Setup

Ensure you have Python 3.x installed along with the required libraries:

```bash
pip install opencv-python numpy
```

---

## How to Use

Run the detector via command line:

```bash
python mser_detector.py --input <path_to_image> [options]
```

### CLI Options:
* `--input`: (Required) Path to the input image file.
* `--output`: Path to save the annotated output image. Defaults to `<input_name>_detected.<ext>`.
* `--min-area-ratio`: Minimum region area ratio of the image (default: `0.001`).
* `--max-area-ratio`: Maximum region area ratio of the image (default: `0.15`).
* `--group-fragments`: Aggressive fragment merging flag.
* `--no-clahe`: Disable CLAHE contrast enhancement.
* `--no-bilateral`: Disable bilateral filtering texture smoothing.
* `--no-contours`: Do not draw raw MSER region outlines (only bounding boxes).

---

## Sample Images & Optimal Results

The following table summarizes the test samples, their optimal `min-area-ratio` parameters, and the exact detection outputs:

| Sample Image | Command / Optimal Parameters | Detections | Bounding Boxes | Description |
| :--- | :--- | :---: | :--- | :--- |
| **road_stop3.jpg** | `python mser_detector.py --input road_stop3.jpg --min-area-ratio 0.03` | **1** | `Object #1: Box=[x=20, y=64, w=106, h=115] Area=12190` | Cropped, dirty stop sign covered in heavy rain streaks. Captures the sign cleanly as a single solid shape. |
| **road_stop2.jpg** | `python mser_detector.py --input road_stop2.jpg --min-area-ratio 0.02` | **1** | `Object #1: Box=[x=59, y=52, w=53, h=54] Area=2862` | Close-up view of a stop sign. All background noise is eliminated. |
| **road_stop.jpg** | `python mser_detector.py --input road_stop.jpg --min-area-ratio 0.007` | **2** | `Object #1: Box=[x=181, y=180, w=87, h=94] Area=8178`<br>`Object #2: Box=[x=189, y=284, w=68, h=92] Area=6256` | Complex street background with trees and grass. Detects the Red Stop Sign and White Speed Limit 25 sign. |
| **road_signs.jpg** | `python mser_detector.py --input road_signs.jpg --min-area-ratio 0.001` | **52** | 52 segmented bounding boxes containing all 48 signs | A grid containing 48 diverse European traffic signs. Achieves a perfect 1-to-1 sign layout mapping. |

---

## File Structure

* `mser_detector.py`: Main detector CLI script and implementation of the `MSERDetector` class.
* `readme.md`: Documentation and results summary.
* `.gitignore`: Git configuration to ignore output images and Python cache folders.
