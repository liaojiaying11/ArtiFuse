import logging
from Data import create_dataloader
import torch
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score
import importlib


# 配置日志
def setup_logging(log_file):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler()
                        ])

# 推理函数
def test(model, dataloader, device):
    model.eval()
    y_true, y_pred ,y_scores= [], [],[]

    with torch.no_grad():
        for *data,label in dataloader:
            model.set_input(*data,label)
            model.forward()
            outputs = model.output
            y_true.extend(label.cpu().numpy().flatten().tolist())
            y_pred.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().numpy().flatten().tolist())
            y_scores.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy().flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    y_scores = np.array(y_scores)
    # 计算整体准确率
    acc = accuracy_score(y_true, y_pred)
    # 计算真实样本的准确率
    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0])
    # 计算虚假样本的准确率
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1])
    # 计算平均精度（AP）
    ap = average_precision_score(y_true, y_scores)

    logging.info('Test - AP: {:2.2f}, Acc: {:2.2f}, Acc (real): {:2.2f}, Acc (fake): {:2.2f}'.format(
        ap * 100., acc * 100., r_acc * 100., f_acc * 100.))

    return acc, ap, r_acc, f_acc

# 主函数
def main(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # 定义测试集配置
    test_datasets = {
        'progan':{'type': 'nested'},
        'biggan': {'type': 'simple'},
        'cyclegan':{'type': 'nested'},
        'gaugan': {'type': 'simple'},
        'stargan':{'type': 'simple'},
        'stylegan': {'type': 'nested'},
        'stylegan2': {'type': 'nested'},
        'ADM':{'type': 'simple'},
        'DALLE2':{'type': 'simple'},
        'Glide':{'type': 'simple'},
        'Midjourney':{'type': 'simple'},
        'stable_diffusion_v_1_4': {'type': 'simple'},
        'stargan':{'type': 'simple'},
        'stable_diffusion_v_1_5':{'type': 'simple'},
        'VQDM': {'type': 'simple'},
        'whichfaceisreal': {'type': 'simple'},
        'wukong': {'type': 'simple'},

        # 添加更多测试集配置
    }

    # 定义测试集的路径
    base_test_path = "../AIGCBench/test"  # 所有测试集的索引文件都位于这个路径下

    # 初始化模型
    # 动态加载模型
    model_module = importlib.import_module('Models')
    model_class = getattr(model_module, opt.model_class)
    model = model_class(opt)
    # 加载预训练模型权重
    if opt.model_path is not None:
        model.load_networks(opt.model_path)
    else:
        raise ValueError("Model path is not provided. Please specify the path to the trained model.")

    # 遍历所有指定的测试集并进行测试
    logging.info(f'test model: {opt.name}')
    for test_dataset_name in opt.test_datasets.split(','):
        if test_dataset_name not in test_datasets:
            raise ValueError(f"Unknown test dataset: {test_dataset_name}. Available datasets: {list(test_datasets.keys())}")

        dataset_config = test_datasets[test_dataset_name]
        directory_structure = dataset_config['type']
        test_index_file = f"{base_test_path}/{test_dataset_name}"

        # 创建测试数据加载器
        test_dataloader = create_dataloader(test_index_file,
                                            num_workers=opt.num_workers,
                                            batch_size=opt.batch_size,
                                            directory_structure=directory_structure,
                                            shuffle=False)

        # 进行测试
        logging.info(f"Testing on dataset: {test_dataset_name}")
        test_acc, test_ap, test_r_acc, test_f_acc = test(model, test_dataloader, device)

if __name__ == "__main__":
    from Options import TestOpt
    options = TestOpt()
    opt = options.parse()
    log_file = "test_results.log"  # 日志文件名
    setup_logging(log_file)
    main(opt)