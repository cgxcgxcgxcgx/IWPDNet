import os

# 数据路径
IMG_DIR = "dataset/images"
LABEL_DIR = "dataset/labels"

# 模型参数
INPUT_SHAPE = (256, 256, 1)
GRID_SIZE = INPUT_SHAPE[0] // 4  # 64
THETA_UNIT = "radian"  

# 训练参数
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHTS_PATH = "iwpdnet_weights.h5"
TRAIN_NEW_MODEL = True  

# 方向卷积参数
N_MIN = 4
N_MAX = 24