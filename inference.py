import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from model import IWPDNet
from data_loader import load_image
from config import (
    IMG_DIR, LABEL_DIR, INPUT_SHAPE, 
    WEIGHTS_PATH, THETA_UNIT
)

def load_trained_model():
    model = IWPDNet(input_shape=INPUT_SHAPE)
    
    if os.path.exists(WEIGHTS_PATH):
        # 先通过一次前向传播构建模型
        dummy_input = tf.random.normal((1, *INPUT_SHAPE))
        _ = model(dummy_input)
        
        # 加载权重
        model.load_weights(WEIGHTS_PATH)
        print(f"Successfully loaded weights from: {WEIGHTS_PATH}")
        return model
    else:
        raise FileNotFoundError(f"Weights file not found: {WEIGHTS_PATH}")

def visualize_custom_results(model, img_dir=IMG_DIR, label_dir=LABEL_DIR, num_samples=3, theta_unit=THETA_UNIT):
    img_paths = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        img_paths.extend(glob.glob(os.path.join(img_dir, ext)))
    
    if len(img_paths) == 0:
        print("No images found for visualization!")
        return
    
    selected_indices = np.random.choice(len(img_paths), min(num_samples, len(img_paths)), replace=False)
    selected_img_paths = [img_paths[i] for i in selected_indices]
    
    plt.figure(figsize=(18, 6 * len(selected_img_paths)))
    
    for i, img_path in enumerate(selected_img_paths):
        img = load_image(img_path, img_size=INPUT_SHAPE[0])
        img_tensor = tf.convert_to_tensor(img[np.newaxis, ...], dtype=tf.float32)
        
        det_pred, angle_pred, (Nt1, Nt2, Nt3) = model(img_tensor, training=False, return_Ntheta=True)
        
        conf_map = det_pred[0, ..., 4].numpy()
        max_idx = np.unravel_index(np.argmax(conf_map), conf_map.shape)
        pred_sin2 = angle_pred[0, max_idx[0], max_idx[1], 0].numpy()
        pred_cos2 = angle_pred[0, max_idx[0], max_idx[1], 1].numpy()
        pred_theta = 0.5 * np.arctan2(pred_sin2, pred_cos2)
        if pred_theta < 0:
            pred_theta += np.pi
        
        true_theta = None
        if label_dir is not None:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(label_dir, img_name + '.txt')
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        true_theta = float(parts[5])
                        if theta_unit == 'degree':
                            true_theta = np.deg2rad(true_theta)
                        true_theta = true_theta % np.pi
                        break
        
        plt.subplot(len(selected_img_paths), 4, i*4 + 1)
        plt.imshow(img[..., 0], cmap='gray')
        title = f"Image: {os.path.basename(img_path)}"
        if true_theta is not None:
            title += f"\nTrue Theta: {np.degrees(true_theta):.1f}°"
        plt.title(title)
        plt.axis('off')
        
        plt.subplot(len(selected_img_paths), 4, i*4 + 2)
        plt.imshow(conf_map, cmap='hot')
        plt.title("Detection Confidence")
        plt.axis('off')
        
        plt.subplot(len(selected_img_paths), 4, i*4 + 3)
        theta_values = [np.degrees(pred_theta)]
        theta_labels = ['Pred']
        theta_colors = ['orange']
        if true_theta is not None:
            theta_values.insert(0, np.degrees(true_theta))
            theta_labels.insert(0, 'True')
            theta_colors.insert(0, 'blue')
        plt.bar(theta_labels, theta_values, color=theta_colors)
        plt.ylabel("Angle (degrees)")
        plt.title(f"Pred Theta: {np.degrees(pred_theta):.1f}°")
        
        plt.subplot(len(selected_img_paths), 4, i*4 + 4)
        plt.bar(['F1', 'F2', 'F3'], [Nt1.numpy(), Nt2.numpy(), Nt3.numpy()], 
                color=['green', 'purple', 'red'])
        plt.ylabel("Adaptive N_theta")
        plt.title(f"Direction Counts (N_min=4, N_max=20)")
        plt.ylim(0, 22)
    
    plt.tight_layout()
    plt.show()