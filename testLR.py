import tensorflow as tf
import numpy


class CyclicalLearningRate(tf.keras.callbacks.Callback):
    def __init__(self, base_lr, max_lr, step_size, mode='triangular'):
        super(CyclicalLearningRate, self).__init__()
        self.base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.mode = mode
        self.lr = self.base_lr

    def on_epoch_begin(self, epoch, logs=None):
        # Tính toán chu kỳ
        cycle = tf.floor(1 + epoch / (2 * self.step_size))
        x = tf.abs(epoch / self.step_size - 2 * cycle + 1)

        # Tính toán LR theo mode
        if self.mode == 'triangular':
            lr = self.base_lr + (self.max_lr - self.base_lr) * tf.maximum(0., 1 - x)
        elif self.mode == 'triangular2':
            lr = self.base_lr + (self.max_lr - self.base_lr) * tf.maximum(0., 1 - x) / (2**(cycle - 1))
        elif self.mode == 'exp_range':
            lr = self.base_lr + (self.max_lr - self.base_lr) * tf.maximum(0., 1 - x) * tf.exp(-epoch / self.step_size)
        else:
            raise ValueError("Chỉ hỗ trợ các mode: 'triangular', 'triangular2', 'exp_range'")

        # Cập nhật LR vào optimizer nếu model có optimizer
        '''if self.model and self.model.optimizer:
            tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        else:
            print("Model hoặc optimizer không tồn tại, không thể cập nhật learning rate.")
        '''
        # Lưu LR vào thuộc tính và in ra giá trị
        self.lr = lr
        return lr.numpy()
        print(f"\nEpoch {epoch + 1}: setting learning rate to {lr.numpy():.6f}")

    def get_lr(self):
        # Trả về giá trị LR hiện tại
        return self.lr.numpy()

    