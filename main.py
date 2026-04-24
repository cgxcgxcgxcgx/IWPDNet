import os
from config import TRAIN_NEW_MODEL, IMG_DIR, LABEL_DIR

def main():
    if TRAIN_NEW_MODEL:
        # 训练模式
        from train import train_model
        try:
            trained_model = train_model()
            
            # 训练完后可视化
            from inference import visualize_custom_results
            print("\nVisualizing results...")
            visualize_custom_results(trained_model)
        
        except Exception as e:
            print(f"Training error: {e}")
            print("\nPlease check your dataset path and format.")
    else:
        # 推理模式
        from inference import load_trained_model, visualize_custom_results
        try:
            model = load_trained_model()
            print("\nVisualizing results...")
            visualize_custom_results(model)
        
        except Exception as e:
            print(f"Inference error: {e}")

if __name__ == "__main__":
    main()