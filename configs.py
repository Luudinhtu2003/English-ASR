import tensorflow as tf


# Necessary global configs
LOAD_MFCC_FILES = True

FRAME_SIZE = 160
SR = 16000
FRAME_RATE = int( SR / FRAME_SIZE )
N_MFCC = 13
HOP_LENGTH = 40

#assert FRAME_SIZE % HOP_LENGTH == 0

#INPUT_DIM = int(N_MFCC * (FRAME_SIZE / HOP_LENGTH))
INPUT_DIM = 78
#INPUT_DIM = 13

UNQ_CHARS = [" ", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z"]
#UNQ_CHARS = ['0' + "<sil>"] + sorted(UNQ_CHARS) + ["-"]
UNQ_CHARS = ['0', "<UNK>"] + sorted(UNQ_CHARS) + ["-"]
#['0', "<UNK>"] + 
# "0" -> padding char, "<UNK>" -> unknown chars, "-" -> blank char

NUM_UNQ_CHARS = len(UNQ_CHARS)
print(NUM_UNQ_CHARS)
print(UNQ_CHARS)

MODEL_NAME = "ASR_model"

# Checks for the availability of the GPU
device_name = tf.test.gpu_device_name()

if device_name != '/device:GPU:0':
    device_name = '/device:CPU:0'
    
print(device_name)