import os
import librosa
from configs import SR
import random

def load_data_from_multiple_folders1(base_dir):
    train_wavs = []
    train_texts = []

    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)

        # Kiểm tra xem có phải là thư mục không
        if os.path.isdir(folder_path):
            wav_count = 0
            text_count = 0

            for file in os.listdir(folder_path):
                # Kiểm tra và tải tệp WAV
                if file.endswith('.WAV'):
                    wav_path = os.path.join(folder_path, file)
                    #wav, _ = librosa.load(wav_path, sr=None)
                    wav, _ = librosa.load(wav_path, sr=SR)
                    train_wavs.append(wav)
                    wav_count += 1

                    # Tạo tên tệp text tương ứng
                    text_file = file.replace('.WAV', '.TXT')
                    text_path = os.path.join(folder_path, text_file)

                    # Kiểm tra xem tệp text có tồn tại không
                    if os.path.exists(text_path):
                        try:
                            with open(text_path, 'r', encoding='utf-8') as f:
                                lines = f.readlines()  # Đọc tất cả các dòng trong tệp
                                for line in lines:
                                    parts = line.split(' ', 2)  # Tách chuỗi tại dấu cách, chỉ lấy 3 phần
                                    if len(parts) >= 3:
                                        text = parts[2].strip()  # Lấy phần văn bản (phần thứ 3) và loại bỏ khoảng trắng
                                        train_texts.append(text)
                                        text_count += 1
                        except UnicodeDecodeError:
                            # Nếu gặp lỗi, thử với mã hóa khác
                            with open(text_path, 'r', encoding='ISO-8859-1') as f:
                                lines = f.readlines()
                                for line in lines:
                                    parts = line.split(' ', 2)
                                    if len(parts) >= 3:
                                        text = parts[2].strip()
                                        train_texts.append(text)
                                        text_count += 1

                    else:
                        print(f"Tệp văn bản không tìm thấy cho {file} trong {folder_path}")

                # Bỏ qua file .phn và .wrd
                elif file.endswith('.PHN') or file.endswith('.WRD'):
                    continue
    # In ra số lượng tệp WAV và tệp văn bản đã được thêm vào danh sách cuối cùng
    #print(f"Tổng số tệp WAV đã tải: {len(train_wavs)}")
    #print(f"Tổng số tệp văn bản đã tải: {len(train_texts)}")
    return train_wavs, train_texts
import os
import librosa

def load_data_from_limited_folders(base_dir, max_folders, sr=16000):
    train_wavs = []
    train_texts = []

    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    folders = folders[:max_folders]  # Lấy số lượng folder giới hạn

    for folder in folders:
        folder_path = os.path.join(base_dir, folder)

        wav_count = 0
        text_count = 0

        for file in os.listdir(folder_path):
            # Kiểm tra và tải tệp WAV
            if file.endswith('.WAV'):
                wav_path = os.path.join(folder_path, file)
                wav, _ = librosa.load(wav_path, sr=sr)
                train_wavs.append(wav)
                wav_count += 1

                # Tạo tên tệp text tương ứng
                text_file = file.replace('.WAV', '.TXT')
                text_path = os.path.join(folder_path, text_file)

                # Kiểm tra xem tệp text có tồn tại không
                if os.path.exists(text_path):
                    try:
                        with open(text_path, 'r', encoding='utf-8') as f:
                            lines = f.readlines()  # Đọc tất cả các dòng trong tệp
                            for line in lines:
                                parts = line.split(' ', 2)  # Tách chuỗi tại dấu cách, chỉ lấy 3 phần
                                if len(parts) >= 3:
                                    text = parts[2].strip()  # Lấy phần văn bản (phần thứ 3) và loại bỏ khoảng trắng
                                    train_texts.append(text)
                                    text_count += 1
                    except UnicodeDecodeError:
                        # Nếu gặp lỗi, thử với mã hóa khác
                        with open(text_path, 'r', encoding='ISO-8859-1') as f:
                            lines = f.readlines()
                            for line in lines:
                                parts = line.split(' ', 2)
                                if len(parts) >= 3:
                                    text = parts[2].strip()
                                    train_texts.append(text)
                                    text_count += 1
                else:
                    print(f"Tệp văn bản không tìm thấy cho {file} trong {folder_path}")

            # Bỏ qua file .phn và .wrd
            elif file.endswith('.PHN') or file.endswith('.WRD'):
                continue

        #print(f"Folder {folder}: Tải {wav_count} tệp WAV và {text_count} tệp văn bản.")

    return train_wavs, train_texts

def load_data_from_multiple_folders_train(base_dir, num_sa1_to_skip, num_sa2_to_skip):
    train_wavs = []
    train_texts = []
    sa1_count = 0
    sa2_count = 0
    #300 đạt kq tốt nhất 75 %
    # 100 thì train không đủ để học, 
    # 200 thì cũng được 75 % TEST
    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)

        # Kiểm tra xem có phải là thư mục không
        if os.path.isdir(folder_path):
            wav_count = 0
            text_count = 0

            for file in os.listdir(folder_path):
                
                # Kiểm tra và tải tệp WAV
                if file.endswith('.WAV'):
                    if file == "SA1.WAV":
                        if sa1_count <= num_sa1_to_skip:
                            wav_path = os.path.join(folder_path, file)
                            #wav, _ = librosa.load(wav_path, sr=None)
                            wav, _ = librosa.load(wav_path, sr=SR)
                            train_wavs.append(wav)
                            wav_count += 1

                            # Tạo tên tệp text tương ứng
                            text_file = file.replace('.WAV', '.TXT')
                            text_path = os.path.join(folder_path, text_file)

                            # Kiểm tra xem tệp text có tồn tại không
                            if os.path.exists(text_path):
                                try:
                                    with open(text_path, 'r', encoding='utf-8') as f:
                                        lines = f.readlines()  # Đọc tất cả các dòng trong tệp
                                        for line in lines:
                                            parts = line.split(' ', 2)  # Tách chuỗi tại dấu cách, chỉ lấy 3 phần
                                            if len(parts) >= 3:
                                                text = parts[2].strip()  # Lấy phần văn bản (phần thứ 3) và loại bỏ khoảng trắng
                                                train_texts.append(text)
                                                text_count += 1
                                except UnicodeDecodeError:
                                    # Nếu gặp lỗi, thử với mã hóa khác
                                    with open(text_path, 'r', encoding='ISO-8859-1') as f:
                                        lines = f.readlines()
                                        for line in lines:
                                            parts = line.split(' ', 2)
                                            if len(parts) >= 3:
                                                text = parts[2].strip()
                                                train_texts.append(text)
                                                text_count += 1

                            else:
                                print(f"Tệp văn bản không tìm thấy cho {file} trong {folder_path}")
                            sa1_count += 1
                            continue
                        
                    if file != "SA1.WAV" and file != "SA2.WAV":     
                        wav_path = os.path.join(folder_path, file)
                        #wav, _ = librosa.load(wav_path, sr=None)
                        wav, _ = librosa.load(wav_path, sr=SR)
                        train_wavs.append(wav)
                        wav_count += 1

                        # Tạo tên tệp text tương ứng
                        text_file = file.replace('.WAV', '.TXT')
                        text_path = os.path.join(folder_path, text_file)

                        # Kiểm tra xem tệp text có tồn tại không
                        if os.path.exists(text_path):
                            try:
                                with open(text_path, 'r', encoding='utf-8') as f:
                                    lines = f.readlines()  # Đọc tất cả các dòng trong tệp
                                    for line in lines:
                                        parts = line.split(' ', 2)  # Tách chuỗi tại dấu cách, chỉ lấy 3 phần
                                        if len(parts) >= 3:
                                            text = parts[2].strip()  # Lấy phần văn bản (phần thứ 3) và loại bỏ khoảng trắng
                                            train_texts.append(text)
                                            text_count += 1
                            except UnicodeDecodeError:
                                # Nếu gặp lỗi, thử với mã hóa khác
                                with open(text_path, 'r', encoding='ISO-8859-1') as f:
                                    lines = f.readlines()
                                    for line in lines:
                                        parts = line.split(' ', 2)
                                        if len(parts) >= 3:
                                            text = parts[2].strip()
                                            train_texts.append(text)
                                            text_count += 1

                        else:
                            print(f"Tệp văn bản không tìm thấy cho {file} trong {folder_path}")   
                    if file == "SA2.WAV":
                        if sa2_count <= num_sa2_to_skip:
                            wav_path = os.path.join(folder_path, file)
                            #wav, _ = librosa.load(wav_path, sr=None)
                            wav, _ = librosa.load(wav_path, sr=SR)
                            train_wavs.append(wav)
                            wav_count += 1

                            # Tạo tên tệp text tương ứng
                            text_file = file.replace('.WAV', '.TXT')
                            text_path = os.path.join(folder_path, text_file)

                            # Kiểm tra xem tệp text có tồn tại không
                            if os.path.exists(text_path):
                                try:
                                    with open(text_path, 'r', encoding='utf-8') as f:
                                        lines = f.readlines()  # Đọc tất cả các dòng trong tệp
                                        for line in lines:
                                            parts = line.split(' ', 2)  # Tách chuỗi tại dấu cách, chỉ lấy 3 phần
                                            if len(parts) >= 3:
                                                text = parts[2].strip()  # Lấy phần văn bản (phần thứ 3) và loại bỏ khoảng trắng
                                                train_texts.append(text)
                                                text_count += 1
                                except UnicodeDecodeError:
                                    # Nếu gặp lỗi, thử với mã hóa khác
                                    with open(text_path, 'r', encoding='ISO-8859-1') as f:
                                        lines = f.readlines()
                                        for line in lines:
                                            parts = line.split(' ', 2)
                                            if len(parts) >= 3:
                                                text = parts[2].strip()
                                                train_texts.append(text)
                                                text_count += 1

                            else:
                                print(f"Tệp văn bản không tìm thấy cho {file} trong {folder_path}")
                            sa2_count += 1
                            continue

                # Bỏ qua file .phn và .wrd
                elif file.endswith('.PHN') or file.endswith('.WRD'):
                    continue
    # In ra số lượng tệp WAV và tệp văn bản đã được thêm vào danh sách cuối cùng
    print(f"Tổng số tệp WAV đã tải: {len(train_wavs)}")
    print(f"Tổng số tệp văn bản đã tải: {len(train_texts)}")
    return train_wavs, train_texts