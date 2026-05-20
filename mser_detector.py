#!/usr/bin/env python3
"""
MSER Object Detector
Detects high-contrast objects (e.g. signs, logos) in complex backgrounds
using the Maximally Stable Extremal Regions (MSER) algorithm.
"""

import os
import cv2
import numpy as np
import argparse

class MSERDetector:
    def __init__(self, 
                 delta=5, 
                 min_area_ratio=0.001,      # Increased to filter out small noise/leaves
                 max_area_ratio=0.15, 
                 max_variation=0.25, 
                 min_diversity=0.2,
                 aspect_ratio_range=(0.5, 1.5), # Restricted to compact shapes (circles, triangles, squares, diamonds)
                 solidity_range=(0.75, 1.2),   # High solidity filters out sparse/complex shapes like tree branches (allow >1.0 for discrete boundary calculations)
                 extent_range=(0.3, 0.9),      # Filters out lines and highly hollow/irregular regions
                 merge_threshold=0.3,          # Standard IoU threshold
                 use_clahe=True,
                 use_bilateral=True,           # Bilateral filter helps smooth textures while preserving sign edges
                 blur_kernel=(5, 5),
                 group_fragments=False):
        """
        Initialize the MSER Detector.
        """
        self.delta = delta
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.max_variation = max_variation
        self.min_diversity = min_diversity
        self.aspect_ratio_range = aspect_ratio_range
        self.solidity_range = solidity_range
        self.extent_range = extent_range
        self.merge_threshold = merge_threshold
        self.use_clahe = use_clahe
        self.use_bilateral = use_bilateral
        self.blur_kernel = blur_kernel
        self.group_fragments = group_fragments

    def preprocess(self, img):
        """Preprocess the image to gray, apply bilateral/blur, contrast enhancement, and morphology."""
        # Convert to grayscale if color
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()
            
        # Contrast enhancement using CLAHE (makes boundaries of signs pop)
        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            
        # Bilateral filter is highly effective at smoothing out background textures (leaves, stones)
        # while keeping sharp borders of signs intact.
        if self.use_bilateral:
            gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
            
        # Additional smoothing if specified
        if self.blur_kernel is not None:
            gray = cv2.GaussianBlur(gray, self.blur_kernel, 0)
            
        # Morphological Closing and Opening to fill text/letters.
        # We use a 5x5 kernel to prevent fusing adjacent tree leaves/bushes in Grayscale.
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, morph_kernel)
        gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, morph_kernel)
            
        return gray

    def get_saliency_map(self, img):
        """Compute a saliency map highlighting saturated Red, Blue, and Yellow colors."""
        if len(img.shape) != 3:
            return None
        # Convert to float to avoid overflow/underflow
        b, g, r = cv2.split(img.astype(np.float32))
        red_map = r - np.maximum(g, b)
        blue_map = b - np.maximum(r, g)
        yellow_map = np.minimum(r, g) - b
        saliency = np.maximum(np.maximum(red_map, blue_map), yellow_map)
        return np.clip(saliency, 0, 255).astype(np.uint8)

    def detect(self, img):
        """
        Detect candidate high-contrast regions using a hybrid MSER pipeline:
        1. Grayscale channel MSER (for black/white signs and high-contrast logos)
        2. Color Saliency Map MSER (for colored signs, ignoring foliage, rain, and dirt)
        
        Returns:
            merged_boxes: Final merged bounding boxes of detected objects.
            filtered_contours: Contours that passed geometric checks.
            raw_regions_count: Total raw regions initially found by MSER.
            filtered_regions_count: Number of regions passing geometric filters.
        """
        img_h, img_w = img.shape[:2]
        img_area = img_w * img_h
        
        filtered_boxes = []
        filtered_contours = []
        raw_regions_count = 0
        
        # 1. Grayscale pipeline
        gray = self.preprocess(img)
        min_area_g = int(img_area * self.min_area_ratio)
        # Keep max area limit strict for grayscale to avoid background sky/road blobs
        max_area_g = int(img_area * min(self.max_area_ratio, 0.2))
        
        mser_g = cv2.MSER_create(
            delta=self.delta,
            min_area=min_area_g,
            max_area=max_area_g,
            max_variation=self.max_variation,
            min_diversity=self.min_diversity
        )
        regions_g, bboxes_g = mser_g.detectRegions(gray)
        raw_regions_count += len(regions_g)
        
        # Saliency map is used for checking the color content of grayscale candidates
        saliency_for_check = self.get_saliency_map(img) if len(img.shape) == 3 else None
        
        for region, bbox in zip(regions_g, bboxes_g):
            x, y, w, h = bbox
            aspect_ratio = float(w) / float(h)
            if not (self.aspect_ratio_range[0] <= aspect_ratio <= self.aspect_ratio_range[1]):
                continue
                
            hull = cv2.convexHull(region)
            hull_area = cv2.contourArea(hull)
            solidity = len(region) / hull_area if hull_area > 0 else 0
            if not (self.solidity_range[0] <= solidity <= self.solidity_range[1]):
                continue
                
            extent = len(region) / (w * h)
            if not (self.extent_range[0] <= extent <= self.extent_range[1]):
                continue
                
            # Perform color/intensity validation to block dark textured clutter like trees/bushes
            if saliency_for_check is not None:
                mask = np.zeros_like(gray)
                pts = region.reshape(-1, 1, 2)
                cv2.drawContours(mask, [pts], -1, 255, -1)
                mean_gray = gray[mask == 255].mean() if np.any(mask) else 0
                mean_sal = saliency_for_check[mask == 255].mean() if np.any(mask) else 0
                
                # A valid sign must either be highly colored (saliency >= 40) or bright white/light gray (gray >= 140)
                if mean_sal < 40 and mean_gray < 140:
                    continue
                
            filtered_boxes.append(bbox)
            filtered_contours.append(region)
            
        # 2. Color Saliency pipeline (if image is color)
        if len(img.shape) == 3:
            saliency = self.get_saliency_map(img)
            # Threshold low color values to turn dark background trees/grass completely black
            saliency[saliency < 35] = 0
            
            # Smooth out saliency map and apply morphology to fill white letter holes inside the colored shape
            saliency = cv2.bilateralFilter(saliency, d=9, sigmaColor=75, sigmaSpace=75)
            morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)) # Keep 9x9 here to fill letters
            saliency = cv2.morphologyEx(saliency, cv2.MORPH_CLOSE, morph_kernel)
            saliency = cv2.morphologyEx(saliency, cv2.MORPH_OPEN, morph_kernel)
            
            min_area_s = int(img_area * self.min_area_ratio)
            # Saliency maps are extremely clean, so we can use a relaxed max area limit to detect close-up signs
            max_area_s = int(img_area * max(self.max_area_ratio, 0.5))
            
            mser_s = cv2.MSER_create(
                delta=self.delta,
                min_area=min_area_s,
                max_area=max_area_s,
                max_variation=self.max_variation,
                min_diversity=self.min_diversity
            )
            regions_s, bboxes_s = mser_s.detectRegions(saliency)
            raw_regions_count += len(regions_s)
            
            for region, bbox in zip(regions_s, bboxes_s):
                x, y, w, h = bbox
                aspect_ratio = float(w) / float(h)
                if not (self.aspect_ratio_range[0] <= aspect_ratio <= self.aspect_ratio_range[1]):
                    continue
                    
                # Under morphology, the letters are filled, restoring solidity of color signs to >= 0.75
                hull = cv2.convexHull(region)
                hull_area = cv2.contourArea(hull)
                solidity = len(region) / hull_area if hull_area > 0 else 0
                if not (self.solidity_range[0] <= solidity <= self.solidity_range[1]):
                    continue
                    
                extent = len(region) / (w * h)
                if not (self.extent_range[0] <= extent <= self.extent_range[1]):
                    continue
                    
                # Double-check color/intensity checks for robustness
                mask = np.zeros_like(gray)
                pts = region.reshape(-1, 1, 2)
                cv2.drawContours(mask, [pts], -1, 255, -1)
                mean_gray = gray[mask == 255].mean() if np.any(mask) else 0
                mean_sal = saliency_for_check[mask == 255].mean() if np.any(mask) else 0
                
                if mean_sal < 40 and mean_gray < 140:
                    continue
                    
                filtered_boxes.append(bbox)
                filtered_contours.append(region)
                
        filtered_regions_count = len(filtered_boxes)
        
        # Merge overlapping bounding boxes and remove nested detections
        merged_boxes = self.merge_and_suppress_boxes(filtered_boxes)
        
        return merged_boxes, filtered_contours, raw_regions_count, filtered_regions_count

    def merge_and_suppress_boxes(self, boxes):
        """
        Merge overlapping boxes using standard Intersection over Union (IoU)
        and suppress/remove nested boxes (e.g., text/inner shapes inside a sign).
        """
        if len(boxes) == 0:
            return []
            
        # Convert bounding boxes to list of list
        work_boxes = [list(b) for b in boxes]
        # Sort by area descending (largest first)
        work_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        
        # 1. Merge overlapping boxes based on IoU
        merged = []
        while len(work_boxes) > 0:
            base = work_boxes.pop(0)
            bx1, by1, bw, bh = base
            bx2, by2 = bx1 + bw, by1 + bh
            base_area = bw * bh
            
            i = 0
            while i < len(work_boxes):
                x1, y1, w, h = work_boxes[i]
                x2, y2 = x1 + w, y1 + h
                area = w * h
                
                # Expand boxes for overlap check if grouping fragments
                if self.group_fragments:
                    ex_bx1 = bx1 - bw * 0.15; ex_by1 = by1 - bh * 0.15
                    ex_bx2 = bx2 + bw * 0.15; ex_by2 = by2 + bh * 0.15
                    ex_x1 = x1 - w * 0.15; ex_y1 = y1 - h * 0.15
                    ex_x2 = x2 + w * 0.15; ex_y2 = y2 + h * 0.15
                else:
                    ex_bx1 = bx1; ex_by1 = by1; ex_bx2 = bx2; ex_by2 = by2
                    ex_x1 = x1; ex_y1 = y1; ex_x2 = x2; ex_y2 = y2
                
                # Intersection rect
                ix1 = max(ex_bx1, ex_x1)
                iy1 = max(ex_by1, ex_y1)
                ix2 = min(ex_bx2, ex_x2)
                iy2 = min(ex_by2, ex_y2)
                
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                intersection = iw * ih
                
                # IoU
                area1 = (ex_bx2 - ex_bx1) * (ex_by2 - ex_by1)
                area2 = (ex_x2 - ex_x1) * (ex_y2 - ex_y1)
                union = area1 + area2 - intersection
                iou = intersection / union if union > 0 else 0
                
                # Merge if IoU exceeds threshold
                merge_thresh = 0.1 if self.group_fragments else self.merge_threshold
                if iou > merge_thresh:
                    bx1 = min(bx1, x1)
                    by1 = min(by1, y1)
                    bx2 = max(bx2, x2)
                    by2 = max(by2, y2)
                    bw, bh = bx2 - bx1, by2 - by1
                    base_area = bw * bh
                    work_boxes.pop(i)
                else:
                    i += 1
            merged.append([bx1, by1, bw, bh])
            
        # 2. Remove nested boxes (boxes mostly contained within a larger box)
        final_boxes = []
        for box in merged:
            x, y, w, h = box
            is_nested = False
            for f_box in final_boxes:
                fx, fy, fw, fh = f_box
                # Intersection with the larger f_box
                ix1 = max(x, fx)
                iy1 = max(y, fy)
                ix2 = min(x + w, fx + fw)
                iy2 = min(y + h, fy + fh)
                
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                intersection = iw * ih
                
                # If more than 80% of current box is inside the larger f_box, suppress it
                if intersection / (w * h) > 0.80:
                    is_nested = True
                    break
            if not is_nested:
                final_boxes.append(box)
                
        return final_boxes

    def draw_detections(self, img, merged_boxes, contours=None, draw_contours=True):
        """Draw detections onto the image using premium styled boxes and overlays."""
        annotated = img.copy()
        
        # Optional: draw MSER contours in a semi-transparent layer
        if draw_contours and contours is not None:
            contour_layer = annotated.copy()
            # Draw contours in blue
            cv2.drawContours(contour_layer, contours, -1, (255, 80, 0), 1)
            # Alpha blend contours
            cv2.addWeighted(contour_layer, 0.3, annotated, 0.7, 0, annotated)
            
        # Draw final merged bounding boxes
        for idx, box in enumerate(merged_boxes):
            x, y, w, h = box
            
            # Neon Green for bounding box
            color = (0, 255, 127)  # Spring green
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            
            # Subtle inner border for premium look
            cv2.rectangle(annotated, (x+1, y+1), (x + w - 1, y + h - 1), (0, 100, 50), 1)
            
            # Label text
            label = f"Object #{idx+1} ({w}x{h})"
            
            # Font parameters
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.4
            font_thickness = 1
            (lbl_w, lbl_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
            
            # Label background box placement (above the box or inside if there's no space)
            lbl_y = max(y, lbl_h + 10)
            cv2.rectangle(annotated, (x, lbl_y - lbl_h - 5), (x + lbl_w + 10, lbl_y + baseline - 5), color, cv2.FILLED)
            # Text (black for contrast on green background)
            cv2.putText(annotated, label, (x + 5, lbl_y - 5), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
            
        return annotated

def main():
    parser = argparse.ArgumentParser(description="MSER Object Detector for High-Contrast Objects (e.g. Signs)")
    parser.add_argument("--input", required=True, help="Path to input image file")
    parser.add_argument("--output", help="Path to save annotated output image")
    parser.add_argument("--delta", type=int, default=5, help="MSER delta parameter")
    parser.add_argument("--min-area-ratio", type=float, default=0.001, help="Min region area ratio of image")
    parser.add_argument("--max-area-ratio", type=float, default=0.15, help="Max region area ratio of image")
    parser.add_argument("--max-variation", type=float, default=0.25, help="MSER max variation parameter")
    parser.add_argument("--min-diversity", type=float, default=0.2, help="MSER min diversity parameter")
    parser.add_argument("--merge-thresh", type=float, default=0.3, help="Bounding box merge IoU threshold")
    parser.add_argument("--no-clahe", action="store_true", help="Disable contrast enhancement (CLAHE)")
    parser.add_argument("--no-bilateral", action="store_true", help="Disable bilateral filter texture smoothing")
    parser.add_argument("--no-contours", action="store_true", help="Do not draw raw MSER contours on output")
    parser.add_argument("--group-fragments", action="store_true", help="Force merging of broken sign fragments (useful for dirty/rained on signs)")
    
    args = parser.parse_args()
    
    # Load image
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        return
        
    img = cv2.imread(args.input)
    if img is None:
        print(f"Error: Failed to read image '{args.input}'.")
        return
        
    print(f"Loaded image: '{args.input}' | Resolution: {img.shape[1]}x{img.shape[0]}")
    
    # Create detector
    detector = MSERDetector(
        delta=args.delta,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        max_variation=args.max_variation,
        min_diversity=args.min_diversity,
        merge_threshold=args.merge_thresh,
        use_clahe=not args.no_clahe,
        use_bilateral=not args.no_bilateral,
        group_fragments=args.group_fragments
    )
    
    # Detect regions
    merged_boxes, contours, raw_cnt, filtered_cnt = detector.detect(img)
    
    print(f"MSER raw regions: {raw_cnt}")
    print(f"Regions after shape filtering: {filtered_cnt}")
    print(f"Detections after merging & nested suppression: {len(merged_boxes)}")
    
    # Draw detections
    annotated = detector.draw_detections(img, merged_boxes, contours, draw_contours=not args.no_contours)
    
    # Output path
    if args.output:
        out_path = args.output
    else:
        # Default output path
        base, ext = os.path.splitext(args.input)
        out_path = f"{base}_detected{ext}"
        
    cv2.imwrite(out_path, annotated)
    print(f"Result saved to: '{out_path}'")
    
    # Print out bounding boxes details
    for idx, box in enumerate(merged_boxes):
        x, y, w, h = box
        print(f" - Object #{idx+1}: Box=[x={x}, y={y}, w={w}, h={h}] Area={w*h}")

if __name__ == "__main__":
    main()
