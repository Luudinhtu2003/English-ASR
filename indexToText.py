index_to_char = {
    0: '0',        # Padding token
    1: '<UNK>',    # Unknown token
    2: ' ',        # Ký tự khoảng trắng
    3: 'a', 
    4: 'b',
    5: 'c',
    6: 'd',
    7: 'e',
    8: 'f',
    9: 'g',
    10: 'h',
    11: 'i',
    12: 'j',
    13: 'k',
    14: 'l',
    15: 'm',
    16: 'n',
    17: 'o',
    18: 'p',
    19: 'q',
    20: 'r',
    21: 's',
    22: 't',
    23: 'u',
    24: 'v',
    25: 'w',
    26: 'x',
    27: 'y',
    28: 'z',
    29: '-',      # Ký tự '-'
}

def convert_indices_to_text(indices, index_to_char):
    """Chuyển đổi danh sách chỉ số thành văn bản."""
    return ''.join(index_to_char[i] for i in indices if i not in {0, 1})  # Bỏ qua padding và unknown token