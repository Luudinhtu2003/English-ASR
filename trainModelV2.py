import tensorflow as tf
import tensorflow.keras.backend as K
import numpy as np
from tqdm import tqdm
import pandas as pd
import librosa
import time 
import difflib
import matplotlib.pyplot as plt

import os
from configs import device_name, NUM_UNQ_CHARS, MODEL_NAME, INPUT_DIM, NUM_UNQ_CHARS, SR, UNQ_CHARS
from indexToText import convert_indices_to_text, index_to_char
from utils import batchify
from evaluation import wer
from extracting_MFCC_copy import train_wavs, test_wavs, train_texts, test_texts, dev_wavs, dev_texts, common_words
from model import get_model
from testLR import CyclicalLearningRate
from plot import plot_and_save_metrics, plot_and_save_metrics1

save_path = "training_pro11.png"
save_path1 = "training_pro11_wer.png"
def train_model(model, optimizer, train_wavs, train_texts, test_wavs, test_texts, dev_wavs, dev_texts, epochs=100, batch_size=64, mode = 'exp_range'):
    if model is None or optimizer is None:
        print("1Model or optimizer is None, cannot update learning rate.")
        return
    
    no_improvement_epochs = 0
    best_loss = float('inf')
    
    train_losses = []
    test_losses = []

    
    base_lr = 0.00003
    max_lr = 0.0001       #checkpoint 5 batch size 64
    step_size = 20  # Điều chỉnh step_size theo nhu cầu
    clr_callback = CyclicalLearningRate(base_lr, max_lr, step_size, mode=mode)
    with tf.device(device_name):
        epoch_range = []
        test_wers = []
        test_wers_dev = []
        for e in range(start_epoch, epochs):
            start_time = time.time()

            len_train = len(train_wavs)
            len_test = len(test_wavs)
            len_test_dev = len(dev_wavs)
            train_loss = 0
            test_loss = 0
            train_batch_count = 0
            test_batch_count = 0
            test_batch_count_dev = 0
            wer_results = []
            wer_results_dev = []

            current_lr = optimizer.lr.numpy()
            print("Learning Rate at Epoch {}: {:.6f}".format(e + 1, current_lr))
            
            print("Training epoch: {}".format(e+1))
            for start in tqdm(range(0, len_train, batch_size), dynamic_ncols=True):
                
                end = None
                if start + batch_size < len_train:
                    end = start + batch_size
                else:
                    end = len_train
                x, target, target_lengths, output_lengths = batchify(
                    train_wavs[start:end], train_texts[start:end], UNQ_CHARS)
            
                with tf.GradientTape() as tape:
                    output = model(x, training=True)
                    if np.any(target >= NUM_UNQ_CHARS):
                        print(f"Warning: Found label(s) >= num_classes in batch starting at index {i}: {target}")
                        continue  # Bỏ qua batch này

                    loss = K.ctc_batch_cost(
                           target, output, output_lengths, target_lengths)
                    
                grads = tape.gradient(loss, model.trainable_weights)
                optimizer.apply_gradients(zip(grads, model.trainable_weights))

                train_loss += np.average(loss.numpy())
                train_batch_count += 1
                
            print("Testing epoch: {}".format(e+1))
            for start in tqdm(range(0, len_test, batch_size), dynamic_ncols=True):
                test_WER = 0
                end = None
                if start + batch_size < len_test:
                    end = start + batch_size
                else:
                    end = len_test
                x, target, target_lengths, output_lengths = batchify(
                    test_wavs[start:end], test_texts[start:end], UNQ_CHARS)
                
                output = model(x, training=False)
                
                # Calculate CTC Loss
                loss = K.ctc_batch_cost(
                    target, output, output_lengths, target_lengths)

                test_loss += np.average(loss.numpy())
                test_batch_count += 1
                """
                The line of codes below is for computing evaluation metric (WER) on internal validation data.
                """
                
                input_len = np.ones(output.shape[0]) * output.shape[1]
                #The result of decoding.
                decoded_indices = K.ctc_decode(output, input_length=input_len, 
                                        greedy=False, beam_width=100)[0][0]

                target_indices = [sent[sent != 0].tolist() for sent in target]

                # Remove the padding, unknown token, and blank token from predicted texts
                predicted_indices = [sent[sent > 1].numpy().tolist() for sent in decoded_indices]
                
                len_batch = end - start
                for i in range(len_batch):
                    #pred = predicted_indices[i]
                    pred = predicted_indices[i]
                    truth = target_indices[i]
                    # Chuyển đổi pred và truth
                    pred_text = convert_indices_to_text(pred, index_to_char)
                    pred_text = " ".join([word if word in common_words else "unknown" for word in pred_text.split()])
                    truth_text = convert_indices_to_text(truth, index_to_char)
                    truth_text = " ".join([word if word in common_words else "unknown" for word in truth_text.split()])

                    test_WER += wer(pred_text, truth_text, ignore_case=True, delimiter=' ')
                    
                    # Tính giá trị trung bình của WER
                if len_batch > 0:
                    test_WER /= len_batch
                else:
                    test_WER = 0  # Đảm bảo không chia cho 0
                wer_results.append(test_WER)
            for start in tqdm(range(0, len_test_dev, batch_size), dynamic_ncols=True):
                test_WER_dev = 0
                end = None
                if start + batch_size < len_test_dev:
                    end = start + batch_size
                else:
                    end = len_test_dev
                x, target, target_lengths, output_lengths = batchify(
                    dev_wavs[start:end], dev_texts[start:end], UNQ_CHARS)
                
                output = model(x, training=False)

                test_batch_count_dev += 1
                """
                The line of codes below is for computing evaluation metric (WER) on internal validation data.
                """
                input_len = np.ones(output.shape[0]) * output.shape[1]
                #The result of decoding.
                decoded_indices = K.ctc_decode(output, input_length=input_len, 
                                        greedy=False, beam_width=100)[0][0]

                #Remove the padding token from batchified target texts.
                target_indices = [sent[sent != 0].tolist() for sent in target]

                # Remove the padding, unknown token, and blank token from predicted texts
                predicted_indices = [sent[sent > 1].numpy().tolist() for sent in decoded_indices]
                
                len_batch = end - start
                for i in range(len_batch):
                    #pred = predicted_indices[i]
                    pred = predicted_indices[i]
                    truth = target_indices[i]
                    # Chuyển đổi pred và truth
                    pred_text = convert_indices_to_text(pred, index_to_char)
                    truth_text = convert_indices_to_text(truth, index_to_char)

                    test_WER_dev += wer(pred_text, truth_text, ignore_case=True, delimiter=' ')
                    
                    # Tính giá trị trung bình của WER
                if len_batch > 0:
                    test_WER_dev /= len_batch
                else:
                    test_WER_dev = 0  # Đảm bảo không chia cho 0
                wer_results_dev.append(test_WER_dev)
                
            train_loss /= train_batch_count
            test_loss /= test_batch_count
            test_WER = sum(wer_results) / len(wer_results) * 100
            test_WER_dev = sum(wer_results_dev) / len(wer_results_dev) * 100
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            test_wers.append(test_WER)
            test_wers_dev.append(test_WER_dev)


            rec = "Epoch: {}, Train Loss: {:.2f}, VAL Loss {:.2f}, WER TRAIN {:.2f}, WER VAL {:.2f} % in {:.2f} secs.\n".format(e+1, train_loss, test_loss, test_WER_dev, test_WER, time.time() - start_time)
            if e % 5 == 0 or e == epochs - 1:
                plot_and_save_metrics(range(len(train_losses)), train_losses, test_losses, test_wers, save_path)
                plot_and_save_metrics1(range(len(train_losses)), train_losses, test_wers , test_wers_dev, save_path1)
            # Đường dẫn lưu checkpoint
            # Giả sử bạn có mô hình và optimizer
            # Lấy đường dẫn thư mục của file hiện tại
            current_dir = os.path.dirname(__file__)

            # Đặt checkpoint_dir cùng thư mục với file hiện tại
            checkpoint_dir = os.path.join(current_dir, 'checkpoint_new18')
            checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")
            
            # Tạo checkpoint với model, optimizer và thêm số epoch
            checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model, epoch=tf.Variable(e))
            
            # Lưu checkpoint (mỗi 5 epoch chẳng hạn)
            checkpoint.save(file_prefix=checkpoint_prefix)

            print(rec)
            # Kiểm tra nếu kết quả không cải thiện
            if test_loss < best_loss:
                #best_loss = test_WER
                best_loss = test_loss
                no_improvement_epochs = 0
                #new_lr = current_lr * 1.02
                new_lr = current_lr
                current_lr = new_lr
                optimizer.lr.assign(new_lr)
                print(f"Learning rate increased to {new_lr}")
            else:
                no_improvement_epochs += 1
            print(best_loss)

            # Tăng tốc độ học nếu không cải thiện sau 5 epoch
            if no_improvement_epochs >= 5:
                new_lr = current_lr / 1.5
                if new_lr < 1e-5: 
                    new_lr = 1e-5
                current_lr = new_lr
                optimizer.lr.assign(new_lr)
                print(f"Learning rate decreased to {new_lr}")
                no_improvement_epochs = 0
        
        #plt.ioff()  # Tắt chế độ tương tác sau khi train xong
        plt.show()     
    
if __name__ == "__main__":
    # Định nghĩa mô hình
    model = get_model(INPUT_DIM, NUM_UNQ_CHARS, num_res_blocks=5, num_cnn_layers=2,
                      cnn_filters=50, cnn_kernel_size=15, rnn_dim=170, rnn_dropout=0.15, num_rnn_layers=2,
                      num_dense_layers=1, dense_dim=340, model_name=MODEL_NAME, rnn_type="lstm",
                      use_birnn=True)
    model.summary()
    
    #print("Model defined \u2705 \u2705 \u2705 \u2705\n")
    # Lấy đường dẫn thư mục của file hiện tại
    current_dir = os.path.dirname(__file__)

    # Đặt checkpoint_dir cùng thư mục với file hiện tại
    checkpoint_dir = os.path.join(current_dir, 'checkpoint_new18')
    # Định nghĩa optimizer, da sua
    optimizer = tf.keras.optimizers.Adam(learning_rate=2.5e-3) #4e-3

    # Tạo đối tượng checkpoint để khôi phục
    checkpoint = tf.train.Checkpoint(optimizer=optimizer, model=model, epoch=tf.Variable(1))

    # Tìm và khôi phục checkpoint mới nhất
    latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)
    if latest_checkpoint:
        checkpoint.restore(latest_checkpoint)
        print(f"Checkpoint restored from {latest_checkpoint}")
        
        # Khôi phục số epoch đã lưu và tiếp tục từ đó
        start_epoch = checkpoint.epoch.numpy()
        print(f"Resuming training from epoch {start_epoch}")
    else:
        start_epoch = 0
    print("No checkpoint found, starting from scratch.")
    # Load dữ liệu từ nhiều thư mục
    print("Loading data.....")
    
    train_model(model, optimizer, train_wavs, train_texts, test_wavs, test_texts, dev_wavs, dev_texts, epochs=300, batch_size=32)