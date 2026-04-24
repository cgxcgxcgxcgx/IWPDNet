import numpy as np
import os
from PIL import Image
import glob
from config import INPUT_SHAPE, GRID_SIZE, THETA_UNIT

def load_image(img_path, img_size=INPUT_SHAPE[0]):
    img = Image.open(img_path).convert('L')
    img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    img = np.array(img, dtype=np.float32) / 255.0
    return img[..., np.newaxis]

def parse_label(label_path, img_size=INPUT_SHAPE[0], grid_size=GRID_SIZE, theta_unit=THETA_UNIT):
    det_label = np.zeros((grid_size, grid_size, 5), dtype=np.float32)
    angle_label = np.zeros((grid_size, grid_size, 2), dtype=np.float32)
    
    if not os.path.exists(label_path):
        return det_label, angle_label
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        
        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])
        theta = float(parts[5])
        
        if theta_unit == 'degree':
            theta = np.deg2rad(theta)
        theta = theta % np.pi
        
        grid_x = int(x_center * grid_size)
        grid_y = int(y_center * grid_size)
        grid_x = np.clip(grid_x, 0, grid_size - 1)
        grid_y = np.clip(grid_y, 0, grid_size - 1)
        
        det_label[grid_y, grid_x, 0] = x_center
        det_label[grid_y, grid_x, 1] = y_center
        det_label[grid_y, grid_x, 2] = width
        det_label[grid_y, grid_x, 3] = height
        det_label[grid_y, grid_x, 4] = 1.0
        
        sin2theta = np.sin(2 * theta)
        cos2theta = np.cos(2 * theta)
        angle_label[grid_y, grid_x, 0] = sin2theta
        angle_label[grid_y, grid_x, 1] = cos2theta
    
    return det_label, angle_label

def load_custom_dataset(img_dir, label_dir, img_size=INPUT_SHAPE[0], grid_size=GRID_SIZE, theta_unit=THETA_UNIT):
    images = []
    det_labels = []
    angle_labels = []
    
    img_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    img_paths = []
    for ext in img_extensions:
        img_paths.extend(glob.glob(os.path.join(img_dir, ext)))
    
    print(f"Found {len(img_paths)} images in {img_dir}")
    
    for img_path in img_paths:
        img = load_image(img_path, img_size)
        images.append(img)
        
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(label_dir, img_name + '.txt')
        
        det_label, angle_label = parse_label(label_path, img_size, grid_size, theta_unit)
        det_labels.append(det_label)
        angle_labels.append(angle_label)
    
    return (np.array(images, dtype=np.float32), 
            np.array(det_labels, dtype=np.float32), 
            np.array(angle_labels, dtype=np.float32))