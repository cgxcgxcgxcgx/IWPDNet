import tensorflow as tf

def iwpdnet_loss(det_true, det_pred, angle_true, angle_pred, physics_weight=0.1):
    # 检测损失
    obj_mask = det_true[..., 4:5]
    coord_loss = tf.reduce_sum(obj_mask * tf.square(det_true[..., :4] - det_pred[..., :4]))
    conf_loss = tf.reduce_sum(obj_mask * tf.square(det_true[..., 4:] - det_pred[..., 4:]))
    det_loss = coord_loss + conf_loss
    
    # 角度损失
    angle_loss = tf.reduce_mean(obj_mask * tf.square(angle_true - angle_pred))
    
    # 物理平滑约束
    sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
    sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
    sobel_x, sobel_y = sobel_x[:, :, tf.newaxis, tf.newaxis], sobel_y[:, :, tf.newaxis, tf.newaxis]
    
    sin_pred, cos_pred = angle_pred[..., 0:1], angle_pred[..., 1:2]
    sin_grad_x = tf.nn.conv2d(sin_pred, sobel_x, strides=1, padding='SAME')
    sin_grad_y = tf.nn.conv2d(sin_pred, sobel_y, strides=1, padding='SAME')
    cos_grad_x = tf.nn.conv2d(cos_pred, sobel_x, strides=1, padding='SAME')
    cos_grad_y = tf.nn.conv2d(cos_pred, sobel_y, strides=1, padding='SAME')
    
    physics_loss = tf.reduce_mean(tf.square(sin_grad_x) + tf.square(sin_grad_y) +
                                   tf.square(cos_grad_x) + tf.square(cos_grad_y))
    
    total_loss = det_loss + angle_loss + physics_weight * physics_loss
    return total_loss, det_loss, angle_loss, physics_loss