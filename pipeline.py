import gradio as gr
import torch
import torchvision
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import os
from ultralytics import YOLO
import torchvision.transforms as T
from torchvision.models.detection import maskrcnn_resnet50_fpn
import warnings
from datetime import datetime
import tempfile

warnings.filterwarnings('ignore')

YOLO_MODEL_PATH = "models/yolo_model.pt" 
MASKRCNN_MODEL_PATH = "models/mrcnn_model.pth"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

print("Loading models...")
yolo_model = YOLO(YOLO_MODEL_PATH)
yolo_model.to(device)

maskrcnn_model = maskrcnn_resnet50_fpn(pretrained=False, num_classes=2)
maskrcnn_model.load_state_dict(torch.load(MASKRCNN_MODEL_PATH, map_location=device))
maskrcnn_model.to(device)
maskrcnn_model.eval()
print("Models loaded successfully!")

TARGET_SIZE = 1024

def resize_and_pad(image, target_size=1024, is_mask=False):
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    border_value = 0 if is_mask else (0, 0, 0)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=border_value)
    return padded

def letterbox_image(image, target_size=640):
    h, w = image.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    letterboxed = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    letterboxed[top:top+new_h, left:left+new_w] = resized
    
    return letterboxed, scale, (left, top)

def map_maskrcnn_to_original(masks, boxes, crop_box, original_shape):
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box
    crop_w = crop_x2 - crop_x1
    crop_h = crop_y2 - crop_y1
    
    scale = TARGET_SIZE / max(crop_h, crop_w)
    new_w, new_h = int(crop_w * scale), int(crop_h * scale)
    pad_w = TARGET_SIZE - new_w
    pad_h = TARGET_SIZE - new_h
    left_pad = pad_w // 2
    top_pad = pad_h // 2
    
    mapped_masks = []
    mapped_boxes = []
    
    for mask, box in zip(masks, boxes):
        x1, y1, x2, y2 = box
        
        x1_crop = (x1 - left_pad) / scale
        y1_crop = (y1 - top_pad) / scale
        x2_crop = (x2 - left_pad) / scale
        y2_crop = (y2 - top_pad) / scale
        
        x1_orig = crop_x1 + x1_crop
        y1_orig = crop_y1 + y1_crop
        x2_orig = crop_x1 + x2_crop
        y2_orig = crop_y1 + y2_crop
        
        orig_h, orig_w = original_shape[:2]
        x1_orig = max(0, min(orig_w, x1_orig))
        y1_orig = max(0, min(orig_h, y1_orig))
        x2_orig = max(0, min(orig_w, x2_orig))
        y2_orig = max(0, min(orig_h, y2_orig))
        
        mapped_boxes.append([int(x1_orig), int(y1_orig), int(x2_orig), int(y2_orig)])
        
        if mask is not None:
            mask_cropped = mask[top_pad:top_pad+new_h, left_pad:left_pad+new_w]
            
            if mask_cropped.size > 0:
                mask_resized = cv2.resize(mask_cropped.astype(np.float32), (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
                mask_resized = (mask_resized > 0.5).astype(np.uint8)
            else:
                mask_resized = np.zeros((crop_h, crop_w), dtype=np.uint8)
            
            full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            
            start_y = max(0, crop_y1)
            start_x = max(0, crop_x1)
            end_y = min(orig_h, crop_y2)
            end_x = min(orig_w, crop_x2)
            
            mask_start_y = start_y - crop_y1
            mask_start_x = start_x - crop_x1
            mask_end_y = mask_start_y + (end_y - start_y)
            mask_end_x = mask_start_x + (end_x - start_x)
            
            if (mask_start_y >= 0 and mask_start_x >= 0 and 
                mask_end_y <= mask_resized.shape[0] and mask_end_x <= mask_resized.shape[1]):
                full_mask[start_y:end_y, start_x:end_x] = mask_resized[mask_start_y:mask_end_y, mask_start_x:mask_end_x]
            
            mapped_masks.append(full_mask)
        else:
            mapped_masks.append(None)
    
    return mapped_masks, mapped_boxes

def get_mask_centroid(mask):
    if mask is None or mask.sum() == 0:
        return None
    
    y_coords, x_coords = np.where(mask > 0)
    centroid_x = np.mean(x_coords)
    centroid_y = np.mean(y_coords)
    return (int(centroid_x), int(centroid_y))

def is_point_in_box(point, box):
    if point is None:
        return False
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2

def infer_impacted_tooth_number(box, all_detections, image_shape):
    """
    Infer the correct tooth number for impacted teeth based on position
    Note: In dental X-rays, the image is viewed as if looking at the patient from the front,
    so left side of image = patient's right side, and vice versa
    """
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    
    img_height, img_width = image_shape[:2]
    
    # Determine quadrant based on position
    is_upper = center_y < img_height / 2
    is_right = center_x > img_width / 2  # Right side of image
    
    # Find other impacted teeth in the same jaw (upper/lower)
    same_jaw_impacted = []
    for det in all_detections:
        det_box, _, det_cls = det
        if 'impacted' in det_cls:
            det_center_y = (det_box[1] + det_box[3]) / 2
            det_is_upper = det_center_y < img_height / 2
            if det_is_upper == is_upper and det_box != box:
                same_jaw_impacted.append((det_box, det_cls))
    
    # Determine the correct tooth number based on position
    # Remember: image right = patient's left, image left = patient's right
    if is_upper:
        if is_right:
            base_num = '28'  # Upper left (patient's left)
        else:
            base_num = '18'  # Upper right (patient's right)
    else:
        if is_right:
            base_num = '38'  # Lower left (patient's left)
        else:
            base_num = '48'  # Lower right (patient's right)
    
    # If there's another impacted tooth in the same jaw, check relative positions
    if same_jaw_impacted:
        other_box, _ = same_jaw_impacted[0]
        other_center_x = (other_box[0] + other_box[2]) / 2
        
        if is_upper:
            # In upper jaw: 18 is on image LEFT (patient's right), 28 is on image RIGHT (patient's left)
            if center_x < other_center_x:
                return '18'  # More to the left in image = patient's right
            else:
                return '28'  # More to the right in image = patient's left
        else:
            # In lower jaw: 48 is on image LEFT (patient's right), 38 is on image RIGHT (patient's left)
            if center_x < other_center_x:
                return '48'  # More to the left in image = patient's right
            else:
                return '38'  # More to the right in image = patient's left
    
    return base_num

def draw_annotations(image, yolo_detections, caries_masks, caries_boxes, show_anomalies_only=False):
    annotated = image.copy().astype(np.uint8)
    
    if annotated.max() <= 1.0:
        annotated = (annotated * 255).astype(np.uint8)
    
    fdi_teeth = [f'{i}{j}' for i in [1,2,3,4] for j in range(1,9)]
    impacted_classes = ['impacted_18', 'impacted_28', 'impacted_38', 'impacted_48']
    
    # Correct impacted tooth numbers based on position
    corrected_detections = []
    for detection in yolo_detections:
        box, conf, cls_name = detection
        if cls_name in impacted_classes:
            correct_num = infer_impacted_tooth_number(box, yolo_detections, image.shape)
            corrected_cls = f'impacted_{correct_num}'
            corrected_detections.append((box, conf, corrected_cls))
        else:
            corrected_detections.append(detection)
    
    yolo_detections = corrected_detections
    
    caries_centroids = []
    for i, mask in enumerate(caries_masks):
        centroid = get_mask_centroid(mask)
        if centroid is not None:
            caries_centroids.append((centroid, i))
        else:
            caries_centroids.append((None, i))
    
    caries_to_tooth = {}
    
    for centroid_info in caries_centroids:
        centroid, mask_idx = centroid_info
        if centroid is not None and mask_idx < len(caries_masks):
            mask = caries_masks[mask_idx]
            if mask is not None:
                best_tooth = None
                best_overlap_ratio = 0
                best_overlap_pixels = 0
                
                for detection in yolo_detections:
                    box, conf, cls_name = detection
                    
                    if cls_name not in fdi_teeth and cls_name not in impacted_classes:
                        continue
                        
                    tooth_num = cls_name.split('_')[1] if cls_name in impacted_classes else cls_name
                    
                    x1, y1, x2, y2 = box
                    
                    if is_point_in_box(centroid, box):
                        mask_in_box = mask[y1:y2, x1:x2]
                        overlap_pixels = np.sum(mask_in_box > 0)
                        total_mask_pixels = np.sum(mask > 0)
                        overlap_ratio = overlap_pixels / max(total_mask_pixels, 1)
                        
                        if overlap_pixels > 50 or overlap_ratio > 0.1:
                            if overlap_ratio > best_overlap_ratio:
                                best_overlap_ratio = overlap_ratio
                                best_overlap_pixels = overlap_pixels
                                best_tooth = tooth_num
                
                if best_tooth:
                    caries_to_tooth[mask_idx] = best_tooth
    
    tooth_detections = {}
    
    for detection in yolo_detections:
        box, conf, cls_name = detection
        
        if cls_name == 'teeth':
            continue
        
        if cls_name in fdi_teeth:
            tooth_num = cls_name
            is_impacted = False
        elif cls_name in impacted_classes:
            tooth_num = cls_name.split('_')[1]
            is_impacted = True
        else:
            continue
        
        if tooth_num not in tooth_detections:
            tooth_detections[tooth_num] = []
        tooth_detections[tooth_num].append((box, conf, is_impacted, cls_name))
    
    def calculate_iou(box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    # Create a set of all teeth that have caries BEFORE filtering
    teeth_with_caries_set = set(caries_to_tooth.values())
    
    final_tooth_info = {}
    
    for tooth_num, detections in tooth_detections.items():
        # Check if this tooth has caries
        has_caries = tooth_num in teeth_with_caries_set
        
        if any(det[2] for det in detections):
            # If there's an impacted detection, prefer it
            impacted_detections = [det for det in detections if det[2]]
            filtered_detections = [max(impacted_detections, key=lambda x: x[1])]
        else:
            # For non-impacted teeth, use higher IoU threshold
            detections_sorted = sorted(detections, key=lambda x: x[1], reverse=True)
            
            filtered_detections = []
            for detection in detections_sorted:
                box, conf, is_impacted, cls_name = detection
                
                is_duplicate = False
                for existing_detection in filtered_detections:
                    existing_box = existing_detection[0]
                    iou = calculate_iou(box, existing_box)
                    if iou > 0.5:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    filtered_detections.append(detection)
        
        is_impacted = any(det[2] for det in filtered_detections)
        
        # Select the best detection
        if is_impacted:
            best_detection = max([det for det in filtered_detections if det[2]], key=lambda x: x[1])
        else:
            best_detection = max(filtered_detections, key=lambda x: x[1])
        
        final_tooth_info[tooth_num] = {
            'box': best_detection[0],
            'conf': best_detection[1],
            'is_impacted': is_impacted,
            'has_caries': has_caries,  
            'original_class': best_detection[3],
            'num_detections': len(detections),
            'num_filtered': len(filtered_detections)
        }
    
    # More careful duplicate removal with higher threshold
    teeth_to_remove = set()
    
    tooth_list = list(final_tooth_info.items())
    for i, (tooth_num1, info1) in enumerate(tooth_list):
        for j, (tooth_num2, info2) in enumerate(tooth_list[i+1:], i+1):
            box1 = info1['box']
            box2 = info2['box']
            
            iou = calculate_iou(box1, box2)
            if iou > 0.8:  # Only remove if very high overlap
                # Special handling for adjacent teeth
                adjacent_pairs = [
                    ('17', '18'), ('27', '28'), ('37', '38'), ('47', '48'),
                    ('16', '17'), ('26', '27'), ('36', '37'), ('46', '47')
                ]
                
                is_adjacent = (tooth_num1, tooth_num2) in adjacent_pairs or (tooth_num2, tooth_num1) in adjacent_pairs
                
                if is_adjacent and iou < 0.9:  # Be more lenient with adjacent teeth
                    continue
                
                # Remove the one with lower confidence
                if info1['conf'] > info2['conf']:
                    teeth_to_remove.add(tooth_num2)
                else:
                    teeth_to_remove.add(tooth_num1)
    
    for tooth_num in teeth_to_remove:
        del final_tooth_info[tooth_num]
    
    # Update teeth_with_caries based on final_tooth_info
    teeth_with_caries = {tooth_num for tooth_num, info in final_tooth_info.items() if info['has_caries']}
    
    for tooth_num, info in final_tooth_info.items():
        box = info['box']
        x1, y1, x2, y2 = box
        
        # Determine if this tooth should be shown based on mode
        is_anomaly = info['has_caries'] or info['is_impacted']
        
        if show_anomalies_only and not is_anomaly:
            continue
        
        if info['has_caries'] and info['is_impacted']:
            color = (255, 0, 0)  
            label = f"{tooth_num} (impacted+caries)"
        elif info['has_caries']:
            color = (255, 165, 0)  
            label = f"{tooth_num} (caries)"
        elif info['is_impacted']:
            color = (255, 255, 0)  
            label = f"{tooth_num} (impacted)"
        else:
            color = (0, 255, 0)  
            label = tooth_num
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(annotated, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        cv2.putText(annotated, tooth_num, (center_x-20, center_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    
    # Draw caries masks
    for mask in caries_masks:
        if mask is not None:
            colored_mask = np.zeros_like(annotated)
            colored_mask[mask > 0] = [255, 0, 255]
            
            alpha = 0.4
            mask_area = mask > 0
            annotated[mask_area] = cv2.addWeighted(
                annotated[mask_area], 1-alpha, 
                colored_mask[mask_area], alpha, 0
            )
    
    return annotated, teeth_with_caries, final_tooth_info

def summarize_results(final_tooth_info, teeth_with_caries):
    total_teeth = len(final_tooth_info)
    impacted_teeth = [tooth_num for tooth_num, info in final_tooth_info.items() if info['is_impacted']]
    
    # Find teeth that are both impacted and have caries
    impacted_with_caries = [tooth_num for tooth_num, info in final_tooth_info.items() 
                           if info['is_impacted'] and info['has_caries']]
    
    summary = {
        'total_teeth': total_teeth,
        'impacted_teeth': impacted_teeth,
        'impacted_count': len(impacted_teeth),
        'carious_teeth': list(teeth_with_caries),
        'carious_count': len(teeth_with_caries),
        'impacted_with_caries': impacted_with_caries,
        'impacted_with_caries_count': len(impacted_with_caries)
    }
    
    return summary

def process_dental_xray(image):
    """
    Main function that processes the dental X-ray and returns results for Gradio
    """
    if image is None:
        return None, None, "Please upload an image"
    try:
        # Convert from PIL/Gradio format to OpenCV format
        if hasattr(image, 'convert'):
            image = np.array(image.convert('RGB'))

        original_image = image.copy()
        
        results = run_pipeline_from_array(image)
        
        summary = results['summary']
        summary_text = f"""
### Analysis Summary
**Total Teeth Detected:** {summary['total_teeth']}

**Impacted Teeth ({summary['impacted_count']}):** {', '.join(summary['impacted_teeth']) if summary['impacted_teeth'] else 'None'}

**Teeth with Caries ({summary['carious_count']}):** {', '.join(summary['carious_teeth']) if summary['carious_teeth'] else 'None'}

**Impacted Teeth with Caries ({summary['impacted_with_caries_count']}):** {', '.join(summary['impacted_with_caries']) if summary['impacted_with_caries'] else 'None'}

**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        full_diagnosis = results['annotated_image']
        
        anomaly_diagnosis, _, _ = draw_annotations(
            original_image, 
            results['yolo_detections'], 
            results['caries_masks'], 
            results['caries_boxes'],
            show_anomalies_only=True
        )
        
        return full_diagnosis, anomaly_diagnosis, summary_text
        
    except Exception as e:
        error_msg = f"Error processing image: {str(e)}"
        return None, None, error_msg

def run_pipeline_from_array(image_array):
    """
    Modified version of your run_pipeline function that accepts numpy array instead of file path
    """
    original_image = image_array
    
    # YOLO Detection with lower confidence threshold
    letterboxed, scale, offset = letterbox_image(original_image, 640)
    
    with torch.no_grad():
        # Use lower confidence threshold to catch more detections
        yolo_results = yolo_model(letterboxed, device=device, verbose=False, conf=0.25)
    
    yolo_detections = []
    teeth_roi_box = None

    for result in yolo_results:
        if result.boxes is not None:
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
            class_names = [result.names[int(cls_id)] for cls_id in class_ids]
            
            for box_xyxy, conf, cls_name in zip(boxes_xyxy, confidences, class_names):
                x1, y1, x2, y2 = box_xyxy
                
                x1 = (x1 - offset[0]) / scale
                y1 = (y1 - offset[1]) / scale
                x2 = (x2 - offset[0]) / scale
                y2 = (y2 - offset[1]) / scale
                
                orig_h, orig_w = original_image.shape[:2]
                x1 = max(0, min(orig_w, x1))
                y1 = max(0, min(orig_h, y1))
                x2 = max(0, min(orig_w, x2))
                y2 = max(0, min(orig_h, y2))
                
                mapped_box = [int(x1), int(y1), int(x2), int(y2)]
                yolo_detections.append((mapped_box, conf, cls_name))
                
                if cls_name == 'teeth':
                    teeth_roi_box = mapped_box
    
    if teeth_roi_box is None:
        raise RuntimeError("No teeth region detected in the X-ray")
    
    # Mask R-CNN Detection
    x1, y1, x2, y2 = teeth_roi_box
    roi_crop = original_image[y1:y2, x1:x2]
    processed_crop = resize_and_pad(roi_crop, TARGET_SIZE)
    
    transform = T.Compose([T.ToTensor()])
    crop_tensor = transform(processed_crop).unsqueeze(0).to(device)
    
    with torch.no_grad():
        maskrcnn_outputs = maskrcnn_model(crop_tensor)
    
    caries_masks = []
    caries_boxes = []
    
    if len(maskrcnn_outputs) > 0:
        output = maskrcnn_outputs[0]
        
        if 'masks' in output and len(output['masks']) > 0:
            masks = output['masks'].cpu().numpy()
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            
            threshold = 0.81
            valid_indices = scores > threshold
            
            if np.any(valid_indices):
                valid_masks = masks[valid_indices]
                valid_boxes = boxes[valid_indices]
                
                for mask, box in zip(valid_masks, valid_boxes):
                    binary_mask = (mask[0] > 0.5).astype(np.uint8)
                    caries_masks.append(binary_mask)
                    caries_boxes.append(box.astype(int))

    if caries_masks:
        mapped_masks, mapped_boxes = map_maskrcnn_to_original(
            caries_masks, caries_boxes, teeth_roi_box, original_image.shape
        )
    else:
        mapped_masks, mapped_boxes = [], []
    
    annotated_image, teeth_with_caries, final_tooth_info = draw_annotations(
        original_image, yolo_detections, mapped_masks, mapped_boxes, show_anomalies_only=False
    )
    
    summary = summarize_results(final_tooth_info, teeth_with_caries)
    
    return {
        'annotated_image': annotated_image,
        'yolo_detections': yolo_detections,
        'caries_masks': mapped_masks,
        'caries_boxes': mapped_boxes,
        'summary': summary
    }

def create_gradio_interface():
    """
    Creates the Gradio web interface
    """
    with gr.Blocks(title="DentAI Vision") as demo:
        gr.Markdown("""
        # 🦷 DentAI Vision
        
        Upload a dental X-ray image to detect teeth, identify impacted teeth, and locate dental caries.
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                input_image = gr.Image(
                    label="Upload Dental X-Ray",
                    type="numpy",
                    height=400,
                    sources=["upload"]
                )
                
                process_btn = gr.Button("Analyze X-Ray", variant="primary", size="lg")
                
            with gr.Column(scale=1):
                with gr.Tab("Full Diagnosis"):
                    full_diagnosis_output = gr.Image(
                        label="Complete Analysis",
                        height=400
                    )
                
                with gr.Tab("Anomaly Diagnosis"):
                    anomaly_diagnosis_output = gr.Image(
                        label="Anomalies Only",
                        height=400
                    )
                
                summary_output = gr.Markdown(
                    label="Analysis Summary",
                    value="Upload an image and click 'Analyze X-Ray' to see results"
                )

        process_btn.click(
            fn=process_dental_xray,
            inputs=[input_image],
            outputs=[full_diagnosis_output, anomaly_diagnosis_output, summary_output]
        )

        gr.Markdown("""
        ---
        ### Legend:
        - 🟢 **Green**: Healthy teeth (shown in Full Diagnosis only)
        - 🟡 **Yellow**: Impacted teeth
        - 🟠 **Orange**: Teeth with caries
        - 🔴 **Red**: Impacted teeth with caries
        - 🟣 **Purple**: Caries regions (segmentation masks)
        
        **Full Diagnosis**: Shows all detected teeth including healthy ones
        **Anomaly Diagnosis**: Shows only teeth with problems (impacted/caries)
        
        *Note: This is a prototype system for demonstration purposes.*
        """)
    
    return demo

if __name__ == "__main__":
    demo = create_gradio_interface()
    
    demo.launch(share=False, server_port=None)