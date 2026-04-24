import tensorflow as tf
from tensorflow.keras import optimizers
import matplotlib.pyplot as plt
import os
from model import IWPDNet
from losses import iwpdnet_loss
from data_loader import load_custom_dataset
from config import (
    IMG_DIR, LABEL_DIR, INPUT_SHAPE, BATCH_SIZE, 
    EPOCHS, LEARNING_RATE, WEIGHTS_PATH
)

def train_step(model, optimizer, images, det_true, angle_true):
    with tf.GradientTape() as tape:
        det_pred, angle_pred = model(images, training=True)
        total_loss, det_loss, angle_loss, physics_loss = iwpdnet_loss(
            det_true, det_pred, angle_true, angle_pred
        )
    
    gradients = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return total_loss, det_loss, angle_loss, physics_loss

def train_model():
    print("Loading custom dataset...")
    images, det_labels, angle_labels = load_custom_dataset(
        img_dir=IMG_DIR,
        label_dir=LABEL_DIR
    )
    
    if len(images) == 0:
        raise ValueError("No images found! Please check your dataset path.")
    
    print(f"Dataset loaded: {len(images)} samples")
    
    dataset = tf.data.Dataset.from_tensor_slices((images, det_labels, angle_labels))
    dataset = dataset.shuffle(len(images)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    
    model = IWPDNet(input_shape=INPUT_SHAPE)
    optimizer = optimizers.Adam(learning_rate=LEARNING_RATE)
    
    print("Starting training...")
    loss_history = []
    
    for epoch in range(EPOCHS):
        epoch_total_loss = 0.0
        num_batches = 0
        
        for batch_images, batch_det, batch_angle in dataset:
            total_loss, det_loss, angle_loss, physics_loss = train_step(
                model, optimizer, batch_images, batch_det, batch_angle
            )
            epoch_total_loss += total_loss.numpy()
            num_batches += 1
        
        avg_loss = epoch_total_loss / num_batches if num_batches > 0 else 0.0
        loss_history.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS}, Total Loss: {avg_loss:.4f}")
    
    # 保存权重
    model.save_weights(WEIGHTS_PATH)
    print(f"\nTraining complete! Weights saved to: {WEIGHTS_PATH}")
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 4))
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Total Loss")
    plt.show()
    
    return model