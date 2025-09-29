from load_data import load_data_from_multiple_folders, load_data_from_multiple_folders_train, load_data_from_multiple_folders1
import re
from unidecode import unidecode
from utils import clean_single_wav, gen_mfcc

train_data = "F:/Luu_Dinh_Tu/TIMIT/TRAIN/TRAIN"  # Thay đổi đường dẫn đến thư mục cha
test_data = "F:/Luu_Dinh_Tu/TIMIT/TRAIN/TEST"  # Thay đổi đường dẫn đến thư mục cha
test_data_dev = "F:/Luu_Dinh_Tu/TIMIT/TRAIN/DEV"

train_wavs, train_texts = load_data_from_multiple_folders(train_data)
test_wavs, test_texts = load_data_from_multiple_folders1(test_data)
dev_wavs, dev_texts = load_data_from_multiple_folders1(test_data_dev)

# Loại bỏ các ký tự đặc biệt, chỉ giữ lại chữ cái và khoảng trắng
test_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in test_texts]
train_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in train_texts]
dev_texts = [re.sub(r'[^A-Za-z\s]', '', unidecode(text)) for text in dev_texts]

test_texts = [text.lower() for text in test_texts]
train_texts = [text.lower() for text in train_texts]
dev_texts = [text.lower() for text in dev_texts]

print("Data loaded \u2705 \u2705 \u2705 \u2705\n")

# Kiểm tra số lượng đã tải
print("Loaded WAV files for TRAINING:", len(train_wavs))
print("Loaded Texts for TRAINING:", len(train_texts))
print("Loaded WAV files for VAL:", len(test_wavs))
print("Loaded Texts for VAL:", len(test_texts))
print("Loaded WAV files for DEV:", len(dev_wavs))
print("Loaded Texts for DEV:", len(dev_texts))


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


