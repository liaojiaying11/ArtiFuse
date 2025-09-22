from Data import create_dataloader
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score
from tqdm import tqdm
from Options import TrainOpt
from utils import set_random_seed
import importlib

# 训练函数
def train(model, dataloader):
    model.train()
    total_loss = 0.0
    for *data, label in tqdm(dataloader):
        model.set_input(*data, label)
        model.optimize_parameters()
        total_loss += model.loss.item()
    return total_loss / len(dataloader)

# 验证函数（修改为计算 acc, ap 等指标）
def validate(model, dataloader, device):
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for *data, label in dataloader:
            model.set_input(*data, label)
            model.forward()
            outputs = model.output



            y_true.extend(label.cpu().numpy().flatten().tolist())
            y_pred.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().numpy().flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # 计算整体准确率
    acc = accuracy_score(y_true, y_pred)
    # 计算真实样本的准确率
    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0])
    # 计算虚假样本的准确率
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1])
    # 计算平均精度（AP）
    ap = average_precision_score(y_true, y_pred)



    print('Validation - AP: {:2.2f}, Acc: {:2.2f}, Acc (real): {:2.2f}, Acc (fake): {:2.2f}'.format(
         ap * 100., acc * 100., r_acc * 100., f_acc * 100.))

    return acc  # 返回准确率和平均损失作为早停机制的指标

# 主函数
def main(opt):
    set_random_seed(seed=2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 动态加载模型
    model_module = importlib.import_module('Models')
    model_class = getattr(model_module, opt.model_class)

    # 训练模式
    train_dataloader = create_dataloader(opt.train_index_file,
                                         num_workers=opt.num_workers,
                                         batch_size=opt.batch_size,
                                         is_augument=True,
                                         directory_structure='nested',
                                         shuffle=True)
    val_dataloader = create_dataloader(opt.val_index_file,
                                       num_workers=opt.num_workers,
                                       batch_size=opt.batch_size,
                                       directory_structure='nested',
                                       shuffle=False)

    # 初始化模型
    model = model_class(opt)
    # 加载预训练模型权重（如果有）
    if opt.model_path is not None:
        model.load_networks(opt.model_path)
    else:
        model.init_model()



    print("Training started...")
    for epoch in range(opt.num_epochs):
        train_loss = train(model, train_dataloader)
        model.save_networks(epoch)
        val_acc = validate(model, val_dataloader, device)  # 验证函数返回准确率
        print(f'Epoch [{epoch + 1}/{opt.num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_acc:.4f}')

if __name__ == "__main__":
    options = TrainOpt()
    opt = options.parse()
    main(opt)