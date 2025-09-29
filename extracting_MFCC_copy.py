from load_data import load_data_from_multiple_folders_train, load_data_from_multiple_folders1, load_data_from_limited_folders
import re
from unidecode import unidecode
from utils import clean_single_wav, gen_mfcc, check_unique_words_covered
import random
from configs import UNQ_CHARS
from collections import Counter

'''
Load all data in folder TRAIN of TIMIT dataset for training.
'''
train_data = "F:/20241/Luu_Dinh_Tu/TIMIT1/TRAIN"
train_wavs, train_texts = load_data_from_multiple_folders1(train_data)

# Mix training data.
combined = list(zip(train_wavs, train_texts))  # Kết hợp thành danh sách tuple (wav, text)
random.shuffle(combined)  # Trộn dữ liệu
train_wavs, train_texts = zip(*combined)  # Tách lại thành hai danh sách riêng

'''
Load data that was trained to check WER.
Only take some folder from each DRX. (each folder correspond with each person.)
MAX_FOLDER = 10. 
'''
dr1_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR1"
dr2_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR2"
dr3_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR3"
dr4_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR4"
dr5_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR5"
dr6_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR6"
dr7_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR7"
dr8_data_dev = "F:/20241/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN/DR8"

dr1_dev_wavs, dr1_dev_texts = load_data_from_limited_folders(dr1_data_dev, 10)
dr2_dev_wavs, dr2_dev_texts = load_data_from_limited_folders(dr2_data_dev, 10)
dr3_dev_wavs, dr3_dev_texts = load_data_from_limited_folders(dr3_data_dev, 10)
dr4_dev_wavs, dr4_dev_texts = load_data_from_limited_folders(dr4_data_dev, 10)
dr5_dev_wavs, dr5_dev_texts = load_data_from_limited_folders(dr5_data_dev, 10)
dr6_dev_wavs, dr6_dev_texts = load_data_from_limited_folders(dr6_data_dev, 10)
dr7_dev_wavs, dr7_dev_texts = load_data_from_limited_folders(dr7_data_dev, 10)
dr8_dev_wavs, dr8_dev_texts = load_data_from_limited_folders(dr8_data_dev, 10)

dev_wavs = dr1_dev_wavs + dr2_dev_wavs + dr3_dev_wavs + dr4_dev_wavs + dr5_dev_wavs + dr6_dev_wavs + dr7_dev_wavs + dr8_dev_wavs
dev_texts = dr1_dev_texts + dr2_dev_texts + dr3_dev_texts + dr4_dev_texts + dr5_dev_texts + dr6_dev_texts + dr7_dev_texts + dr8_dev_texts

'''
Load test data, keep folder in each DRX, not mixing like as training data.
'''
dr1_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR1"
dr2_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR2"
dr3_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR3"
dr4_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR4"
dr5_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR5"
dr6_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR6"
dr7_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR7"
dr8_data_test = "F:/20241/Luu_Dinh_Tu/TIMIT1/TEST/DR8"

'''dr1_test_wavs, dr1_test_texts = load_data_from_limited_folders(dr1_data_test, 5)
dr2_test_wavs, dr2_test_texts = load_data_from_limited_folders(dr2_data_test, 5)
dr3_test_wavs, dr3_test_texts = load_data_from_limited_folders(dr3_data_test, 5)
dr4_test_wavs, dr4_test_texts = load_data_from_limited_folders(dr4_data_test, 5)
dr5_test_wavs, dr5_test_texts = load_data_from_limited_folders(dr5_data_test, 5)
dr6_test_wavs, dr6_test_texts = load_data_from_limited_folders(dr6_data_test, 5)
dr7_test_wavs, dr7_test_texts = load_data_from_limited_folders(dr7_data_test, 5)
dr8_test_wavs, dr8_test_texts = load_data_from_limited_folders(dr8_data_test, 5)'''

dr1_test_wavs, dr1_test_texts = load_data_from_multiple_folders1(dr1_data_test)
dr2_test_wavs, dr2_test_texts = load_data_from_multiple_folders1(dr2_data_test)
dr3_test_wavs, dr3_test_texts = load_data_from_multiple_folders1(dr3_data_test)
dr4_test_wavs, dr4_test_texts = load_data_from_multiple_folders1(dr4_data_test)
dr5_test_wavs, dr5_test_texts = load_data_from_multiple_folders1(dr5_data_test)
dr6_test_wavs, dr6_test_texts = load_data_from_multiple_folders1(dr6_data_test)
dr7_test_wavs, dr7_test_texts = load_data_from_multiple_folders1(dr7_data_test)
dr8_test_wavs, dr8_test_texts = load_data_from_multiple_folders1(dr8_data_test)

test_wavs = dr1_test_wavs + dr2_test_wavs + dr3_test_wavs + dr4_test_wavs + dr5_test_wavs + dr6_test_wavs + dr7_test_wavs + dr8_test_wavs
test_texts = dr1_test_texts + dr2_test_texts + dr3_test_texts + dr4_test_texts + dr5_test_texts + dr6_test_texts + dr7_test_texts + dr8_test_texts

#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# Loại bỏ các ký tự đặc biệt, chỉ giữ lại chữ cái và khoảng trắng
test_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in test_texts]
train_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in train_texts]
dev_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in dev_texts]

test_texts = [text.lower() for text in test_texts]
train_texts = [text.lower() for text in train_texts]
dev_texts = [text.lower() for text in dev_texts]

# Tách các từ và lưu vào một set để loại bỏ từ trùng lặp
unique_words = set()
for sentence in train_texts:
    words = sentence.split()  # Tách câu thành các từ
    unique_words.update(words)  # Thêm các từ vào set

# Chuyển set thành danh sách để sắp xếp và in ra
unique_words_list = sorted(unique_words)  # Sắp xếp theo thứ tự chữ cái

# In các từ khác nhau
print("Các từ khác nhau trong danh sách TRAIN:")
print(len(unique_words_list))

# Kiểm tra các từ khác nhau trong danh sách test
unique_words1 = set()
for sentence in test_texts:
    words = sentence.split()  # Tách câu thành các từ
    unique_words1.update(words)  # Thêm các từ vào set

# Chuyển set thành danh sách để sắp xếp và in ra
unique_words_list1 = sorted(unique_words1)  # Sắp xếp theo thứ tự chữ cái

# In các từ khác nhau
print("Các từ khác nhau trong danh sách TEST:")
print(len(unique_words_list1))

# Tìm giao (từ chung)
common_words = unique_words & unique_words1  

# In số từ chung và danh sách từ chung
print(f"Số từ chung TRAIN và TEST: {len(common_words)}")
#print(f"Các từ chung: {common_words}")
#================================================================================

# Kiểm tra cả hai set
missing_from_unique_words = check_unique_words_covered(unique_words, UNQ_CHARS)
missing_from_unique_words1 = check_unique_words_covered(unique_words1, UNQ_CHARS)

# Kết quả
if not missing_from_unique_words and not missing_from_unique_words1:
    print("Bảng chữ cái UNQ_CHARS đã bao quát tất cả các từ trong unique_words và unique_words1.")
else:
    print("Có các ký tự bị thiếu trong bảng chữ cái UNQ_CHARS:")
    print("Từ unique_words:", missing_from_unique_words)
    print("Từ unique_words1:", missing_from_unique_words1)
print("Data loaded \u2705 \u2705 \u2705 \u2705\n")



# Clean the audio files
print("Cleaning the audio files.....")

train_wavs = [clean_single_wav(wav) for wav in train_wavs]
test_wavs = [clean_single_wav(wav) for wav in test_wavs]
dev_wavs = [clean_single_wav(wav) for wav in dev_wavs]

print("Audio files cleaned \u2705 \u2705 \u2705 \u2705\n")

# Generate mfcc features for the audio files
print("Generating mfcc features.....")
train_wavs = [gen_mfcc(wav) for wav in train_wavs]
test_wavs = [gen_mfcc(wav) for wav in test_wavs]
dev_wavs = [gen_mfcc(wav) for wav in dev_wavs]

print("MFCC features generated \u2705 \u2705 \u2705 \u2705\n")


# Chuyển đổi từ tuple sang list (nếu cần list thay vì tuple)
train_wavs = list(train_wavs)
train_texts = list(train_texts)


# Kiểm tra số lượng đã tải
print("Loaded WAV files for TRAINING:", len(train_wavs))
print("Loaded Texts for TRAINING:", len(train_texts))
print("Loaded WAV files for VAL:", len(test_wavs))
print("Loaded Texts for VAL:", len(test_texts))
print("Loaded WAV files for DEV:", len(dev_wavs))
print("Loaded Texts for DEV:", len(dev_texts))




