import matplotlib.pyplot as plt

from IPython.display import Image, display, clear_output
import time

def plot_and_save_metrics(epoch_range, train_losses, test_losses, test_wers, save_path):
    plt.clf()
    plt.figure(figsize=(24, 24))
    plt.plot(epoch_range, train_losses, label="Train Loss", marker='o', color='blue')
    plt.plot(epoch_range, test_losses, label="VAL Loss", marker='o', color='orange')
    plt.plot(epoch_range, test_wers, label="WER VAL", marker='o', color='green')

    plt.xlabel("Epoch")
    plt.ylabel("Metrics")
    plt.title("Training Progress")
    plt.legend()
    plt.grid()

    plt.savefig(save_path)  # Lưu hình ảnh
    plt.close()

    # Hiển thị lại hình ảnh trong Jupyter Notebook
    clear_output(wait=True)
    display(Image(filename=save_path))
    
def plot_and_save_metrics1(epoch_range, train_losses, test_losses, test_wers, save_path):
    plt.clf()
    plt.figure(figsize=(24, 24))
    plt.plot(epoch_range, train_losses, label="Train Loss", marker='o', color='blue')
    plt.plot(epoch_range, test_losses, label="WER VAL", marker='o', color='orange')
    plt.plot(epoch_range, test_wers, label="WER TRAIN", marker='o', color='green')

    plt.xlabel("Epoch")
    plt.ylabel("Metrics")
    plt.title("Training Progress")
    plt.legend()
    plt.grid()

    plt.savefig(save_path)  # Lưu hình ảnh
    plt.close()

    # Hiển thị lại hình ảnh trong Jupyter Notebook
    clear_output(wait=True)
    display(Image(filename=save_path))



