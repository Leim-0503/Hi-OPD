# Copyright (c) Tencent Inc. All rights reserved.
import os
import numpy as np
import torch
import cv2
from PIL import Image, ImageDraw, ImageFont
import datetime
import json
def visualize_batch(batch_inputs, batch_data_samples, output_dir="debug_vis"):
    """Render training images with bounding boxes and labels."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_dir = os.path.join(output_dir, f"batch_{timestamp}")
    os.makedirs(batch_dir, exist_ok=True)
    
    
    # mean = np.array([0.485, 0.456, 0.406])
    # std = np.array([0.229, 0.224, 0.225])

    
    # mean=[0.48145466, 0.4578275, 0.40821073]
    # std=[0.26862954, 0.26130258, 0.27577711]

    
    mean = np.array([0, 0, 0])
    std = np.array([1, 1, 1])
    
    
    chinese_font = None
    try:
        font_path = "DejaVuSans.ttf"
        chinese_font = ImageFont.truetype(font_path, 14)
    except OSError:
        chinese_font = ImageFont.load_default()
    
    
    images = batch_inputs.detach().cpu().numpy()
    images = images.transpose(0, 2, 3, 1)  # (B, H, W, C)
    images = images * std + mean  
    images = np.clip(images * 255, 0, 255).astype(np.uint8)
    
    
    bboxes_labels = batch_data_samples["bboxes_labels"].cpu().numpy()
    texts_list = batch_data_samples["texts"]

    # print('batch_data_samples', batch_data_samples)
    
    
    for img_idx in range(len(images)):
        
        img = images[img_idx].copy()
        img_pil = Image.fromarray(img)
        draw = ImageDraw.Draw(img_pil)
        
        
        img_bboxes = bboxes_labels[bboxes_labels[:, 0] == img_idx]
        
        
        for bbox in img_bboxes:
            
            class_idx = int(bbox[1])
            # x1, y1, w,h = map(int, bbox[2:6])
            # x2,y2=x1+w,y1+h
            x1, y1, x2,y2 = map(int, bbox[2:6])
            
            
            if class_idx < len(texts_list[img_idx]):
                label = texts_list[img_idx][class_idx].strip()
                if len(label) > 15:  
                    label = label[:12] + "..."
            else:
                label = f"Class {class_idx}"
            
            
            if not label:
                label = f"Class {class_idx}"
            
            
            draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
            
            
            text_width = len(label) * 10
            draw.rectangle([x1, y1, x1+text_width, y1+20], fill="red")
            
            
            if chinese_font:
                draw.text((x1+2, y1+2), label, font=chinese_font, fill="white")
                # draw.text((x1+2, y1+2), label + str(class_idx), font=chinese_font, fill="white")
            else:
                draw.text((x1+2, y1+2), label, fill="white")
        
        
        img_path = os.path.join(batch_dir, f"image_{img_idx}.png")
        img_pil.save(img_path)
        txt_path=os.path.join(batch_dir, f"image_{img_idx}.json")
        with open(txt_path,'w') as f:
            json.dump(texts_list[img_idx],f,indent=2,ensure_ascii=False)
        print(f"Visualization saved to: {img_path}")
    
    return batch_dir