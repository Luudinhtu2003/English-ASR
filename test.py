import tensorflow as tf
import librosa
import time
from jiwer import wer  # Thư viện tính WER
import os
from model import get_model
from configs import INPUT_DIM, NUM_UNQ_CHARS, MODEL_NAME
from load_data import load_data_from_multiple_folders1
from evaluation import wer
from utils import batchify
from configs import UNQ_CHARS, device_name
from extracting_MFCC_copy import gen_mfcc, clean_single_wav, unique_words_list
import tensorflow.keras.backend as K
import numpy as np
from indexToText import convert_indices_to_text
from indexToText import index_to_char
import re
from unidecode import unidecode

# Định nghĩa lại mô hình 
model = get_model(INPUT_DIM, NUM_UNQ_CHARS, num_res_blocks=5, num_cnn_layers=2,
                  cnn_filters=50, cnn_kernel_size=15, rnn_dim=170, rnn_dropout=0.15, 
                  num_rnn_layers=2, num_dense_layers=1, dense_dim=340, model_name=MODEL_NAME, 
                  rnn_type="lstm", use_birnn=True)

# Khôi phục checkpoint
checkpoint_dir = os.path.join(os.getcwd(), 'checkpoint_new18')   #4,9 là 80
latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)

if latest_checkpoint:
    checkpoint = tf.train.Checkpoint(model=model)
    checkpoint.restore(latest_checkpoint).expect_partial()
    print(f"Đã khôi phục checkpoint từ {latest_checkpoint}")
    
#test  = "F:/Luu_Dinh_Tu/TIMIT/TEST"  # Thay đổi đường dẫn đến thư mục cha
test  = "F:/Luu_Dinh_Tu/TIMIT/TEST"
print("hi \u2705 \u2705 \u2705 \u2705\n")
test_WAV, test_TEXT = load_data_from_multiple_folders1(test)
test_TEXT = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in test_TEXT]


test_TEXT = [text.lower() for text in test_TEXT]
times = []
wer_results = []

batch_size = 32
test_WAV = [clean_single_wav(wav) for wav in test_WAV]
print(len(test_WAV))
print(len(test_TEXT))
print("Audio files cleaned \u2705 \u2705 \u2705 \u2705\n")

# Generate mfcc features for the audio files
print("Generating mfcc features.....")
test_WAV = [gen_mfcc(wav) for wav in test_WAV]
# Dự đoán và đánh giá trên tập TEST
with tf.device(device_name):
    len_test = len(test_WAV)
    #test_WER = 0
    test_batch_count = 0
    
    for start in range(0, len_test, batch_size):
        test_WER = 0
        end = None
        if start + batch_size < len_test:
            end = start + batch_size
        else:
            end = len_test

        x, target, target_lengths, output_lengths = batchify(
            test_WAV[start:end], test_TEXT[start:end], UNQ_CHARS)

        # Đo thời gian dự đoán
        start_time = time.time()

        # Dự đoán với mô hình (giả sử mô hình cần đầu vào là mảng 2D: [batch_size, time_steps])
        # Cần chuẩn hóa và chuyển đổi dữ liệu trước khi đưa vào mô hình nếu cần
        output = model(x, training=False)  # Đảm bảo đầu vào là batch
    
        test_batch_count += 1
        input_len = np.ones(output.shape[0]) * output.shape[1]
        #The result of decoding.
        decoded_indices = K.ctc_decode(output, input_length=input_len, 
                                greedy=False, beam_width=100)[0][0]
        
        #print(decoded_indices)
        #Remove the padding token from batchified target texts.
        target_indices = [sent[sent != 0].tolist() for sent in target]

        # Remove the padding, unknown token, and blank token from predicted texts
        predicted_indices = [sent[sent > 1].numpy().tolist() for sent in decoded_indices]
        end_time = time.time()
        # Tính thời gian cho file này
        duration = end_time - start_time

        len_batch = end - start
        for i in range(len_batch):
            #pred = predicted_indices[i]
            pred = predicted_indices[i]
            truth = target_indices[i]
            
            # Chuyển đổi pred và truth
            pred_text = convert_indices_to_text(pred, index_to_char)
            #pred_text = " ".join([word if word in unique_words_list else "unknown" for word in pred_text.split()])
            truth_text = convert_indices_to_text(truth, index_to_char)
            #truth_text = " ".join([word if word in unique_words_list else "unknown" for word in truth_text.split()])
            print(pred_text)
            print(truth_text)
            test_WER += wer(pred_text, truth_text, ignore_case=True, delimiter=' ')
        # Tính WER
        if len_batch > 0:
            test_WER /= len_batch
            time_per_file = duration / len_batch
        else:
            test_WER = 0  # Đảm bảo không chia cho 0
        times.append(time_per_file)
        print(test_batch_count)
        wer_results.append(test_WER)
        
    #wer_results.append(test_WER)
    
    # Tính WER trung bình và thời gian trung bình
    print(len(wer_results))
    print(len(times))
    test_WER = sum(wer_results) / len(wer_results)
    avg_time = sum(times) / test_batch_count
    

print(f"WER trung bình 1 file: {test_WER:.4f}")
print(f"Thời gian trung bình 1 file: {avg_time:.4f}")
#print(f"WER trung bình: {avg_wer:.4f}")
#print(f"Thời gian trung bình cho mỗi file: {avg_time:.4f} giây")