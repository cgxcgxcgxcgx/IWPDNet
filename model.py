import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
import numpy as np
from config import INPUT_SHAPE, N_MIN, N_MAX

def build_resnet_backbone(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
    
    resnet = ResNet50(include_top=False, weights=None, input_tensor=x)
    f1 = resnet.get_layer('conv2_block3_out').output
    f2 = resnet.get_layer('conv3_block4_out').output
    f3 = resnet.get_layer('conv4_block6_out').output
    return Model(inputs, [f1, f2, f3])

class AdaptiveDirectionalConvBlock(layers.Layer):
    def __init__(self, N_min=N_MIN, N_max=N_MAX, kernel_size=3):
        super().__init__()
        self.N_min = N_min
        self.N_max = N_max
        self.kernel_size = kernel_size
        
    def build(self, input_shape):
        self.in_channels = input_shape[-1]
        self.conv1x1 = layers.Conv2D(self.in_channels, 1, padding='same')
        
    def _generate_gabor_kernel(self, theta, in_channels):
        f, sigma = 0.1, 1.0
        size = self.kernel_size // 2
        x, y = tf.meshgrid(tf.range(-size, size+1), tf.range(-size, size+1))
        x = tf.cast(x, tf.float32)
        y = tf.cast(y, tf.float32)
        
        x_prime = x * tf.cos(theta) + y * tf.sin(theta)
        y_prime = -x * tf.sin(theta) + y * tf.cos(theta)
        
        gaussian = tf.exp(-0.5 * (x_prime**2 + y_prime**2) / sigma**2)
        real = gaussian * tf.cos(2 * np.pi * f * x_prime)
        imag = gaussian * tf.sin(2 * np.pi * f * x_prime)
        
        real = tf.tile(real[:, :, tf.newaxis, tf.newaxis], [1, 1, in_channels, 1])
        imag = tf.tile(imag[:, :, tf.newaxis, tf.newaxis], [1, 1, in_channels, 1])
        return real, imag
    
    def _compute_single_energy(self, inputs, theta):
        real_k, imag_k = self._generate_gabor_kernel(theta, self.in_channels)
        real_conv = tf.nn.conv2d(inputs, real_k, strides=1, padding='SAME')
        imag_conv = tf.nn.conv2d(inputs, imag_k, strides=1, padding='SAME')
        return tf.reduce_mean(tf.square(real_conv) + tf.square(imag_conv))
    
    def call(self, inputs):
        thetas_max = tf.linspace(0.0, np.pi, self.N_max, endpoint=False)
        E_list = [self._compute_single_energy(inputs, theta) for theta in thetas_max]
        E = tf.stack(E_list)
        
        sum_E = tf.reduce_sum(E)
        E_hat = E / (sum_E + 1e-8)
        H = -tf.reduce_sum(E_hat * tf.math.log(E_hat + 1e-8))
        
        log_Nmax = tf.math.log(tf.cast(self.N_max, tf.float32))
        N_theta_float = self.N_min + (self.N_max - self.N_min) * (H / log_Nmax)
        N_theta = tf.clip_by_value(tf.cast(tf.round(N_theta_float), tf.int32), self.N_min, self.N_max)
        
        thetas_adaptive = tf.linspace(0.0, np.pi, N_theta, endpoint=False)
        dir_responses = []
        for theta in thetas_adaptive:
            real_k, imag_k = self._generate_gabor_kernel(theta, self.in_channels)
            real_conv = tf.nn.conv2d(inputs, real_k, strides=1, padding='SAME')
            imag_conv = tf.nn.conv2d(inputs, imag_k, strides=1, padding='SAME')
            dir_responses.append(tf.square(real_conv) + tf.square(imag_conv))
        
        return self.conv1x1(tf.concat(dir_responses, axis=-1)), N_theta

class CBAM(layers.Layer):
    def __init__(self, reduction=16):
        super().__init__()
        self.reduction = reduction
        
    def build(self, input_shape):
        self.channel = input_shape[-1]
        self.shared_mlp = tf.keras.Sequential([
            layers.Dense(self.channel // self.reduction, activation='relu'),
            layers.Dense(self.channel)
        ])
        self.spatial_conv = layers.Conv2D(1, 7, padding='same', activation='sigmoid')
        
    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        channel_scale = tf.sigmoid(self.shared_mlp(avg_pool) + self.shared_mlp(max_pool))
        x = inputs * channel_scale
        
        avg_spatial = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_spatial = tf.reduce_max(x, axis=-1, keepdims=True)
        spatial_scale = self.spatial_conv(tf.concat([avg_spatial, max_spatial], axis=-1))
        return x * spatial_scale

class MultiScaleFusion(layers.Layer):
    def __init__(self, target_channels=256):
        super().__init__()
        self.target_channels = target_channels
        
    def build(self, input_shapes):
        self.conv1x1_list = [layers.Conv2D(self.target_channels, 1, padding='same') for _ in range(3)]
        self.upsample_list = [
            layers.UpSampling2D(size=(1, 1)),
            layers.UpSampling2D(size=(2, 2)),
            layers.UpSampling2D(size=(4, 4))
        ]
        
    def call(self, inputs):
        f1, f2, f3 = inputs
        return sum([
            self.upsample_list[i](self.conv1x1_list[i](f)) 
            for i, f in enumerate([f1, f2, f3])
        ])

class DetectionAngleHead(layers.Layer):
    def __init__(self):
        super().__init__()
        
    def build(self, input_shape):
        self.det_conv = layers.Conv2D(5, 1, padding='same')
        self.angle_conv = layers.Conv2D(2, 1, padding='same')
        
    def call(self, inputs):
        return self.det_conv(inputs), self.angle_conv(inputs)

class IWPDNet(Model):
    def __init__(self, input_shape=INPUT_SHAPE):
        super().__init__()
        self.backbone = build_resnet_backbone(input_shape)
        self.dir_conv_blocks = [AdaptiveDirectionalConvBlock() for _ in range(3)]
        self.cbam_blocks = [CBAM() for _ in range(3)]
        self.fusion = MultiScaleFusion()
        self.head = DetectionAngleHead()
        
    def call(self, inputs, return_Ntheta=False):
        f1, f2, f3 = self.backbone(inputs)
        
        f1_enh, Nt1 = self.dir_conv_blocks[0](f1)
        f1_enh = self.cbam_blocks[0](f1_enh)
        
        f2_enh, Nt2 = self.dir_conv_blocks[1](f2)
        f2_enh = self.cbam_blocks[1](f2_enh)
        
        f3_enh, Nt3 = self.dir_conv_blocks[2](f3)
        f3_enh = self.cbam_blocks[2](f3_enh)
        
        fused = self.fusion([f1_enh, f2_enh, f3_enh])
        det_out, angle_out = self.head(fused)
        
        return (det_out, angle_out, (Nt1, Nt2, Nt3)) if return_Ntheta else (det_out, angle_out)