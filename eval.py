import logging
from Data import create_dataloader
import torch
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score
import importlib

evaluation_datasets = {
        'progan': {'type': 'nested'},
        'biggan': {'type': 'simple'},
        'cyclegan': {'type': 'nested'},
        'gaugan': {'type': 'simple'},
        'stargan': {'type': 'simple'},
        'stylegan': {'type': 'nested'},
        'stylegan2': {'type': 'nested'},
        'ADM': {'type': 'simple'},
        'DALLE2': {'type': 'simple'},
        'Glide': {'type': 'simple'},
        'Midjourney': {'type': 'simple'},
        'stable_diffusion_v_1_4': {'type': 'simple'},
        'stable_diffusion_v_1_5': {'type': 'simple'},
        'VQDM': {'type': 'simple'},
        'whichfaceisreal': {'type': 'simple'},
        'wukong': {'type': 'simple'},
    }
def setup_logging(log_file):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler()
                        ])


def evaluate(model, dataloader, device):
    model.eval()
    y_true, y_pred, y_scores = [], [], []

    with torch.no_grad():
        for *data, label in dataloader:
            model.set_input(*data, label)
            model.forward()
            outputs = model.output
            y_true.extend(label.cpu().numpy().flatten().tolist())
            y_pred.extend(torch.argmax(torch.softmax(outputs, dim=1), dim=1).cpu().numpy().flatten().tolist())
            y_scores.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy().flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    y_scores = np.array(y_scores)

    acc = accuracy_score(y_true, y_pred)
    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0])
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1])
    ap = average_precision_score(y_true, y_scores)

    logging.info('Evaluation - AP: {:2.2f}, Acc: {:2.2f}, Acc (real): {:2.2f}, Acc (fake): {:2.2f}'.format(
        ap * 100., acc * 100., r_acc * 100., f_acc * 100.))

    return acc, ap, r_acc, f_acc


def main(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    base_evaluation_path = "../AIGCBench/test"

    model_module = importlib.import_module('Models')
    model_class = getattr(model_module, opt.model_class)
    model = model_class(opt)

    if opt.model_path is not None:
        model.load_networks(opt.model_path)
    else:
        raise ValueError("Model path is not provided. Please specify the path to the trained model.")

    logging.info(f'Evaluating model: {opt.name}')
    for evaluation_dataset_name in opt.evaluation_datasets.split(','):
        if evaluation_dataset_name not in evaluation_datasets:
            raise ValueError(
                f"Unknown evaluation dataset: {evaluation_dataset_name}. Available datasets: {list(evaluation_datasets.keys())}")

        dataset_config = evaluation_datasets[evaluation_dataset_name]
        directory_structure = dataset_config['type']
        evaluation_index_file = f"{base_evaluation_path}/{evaluation_dataset_name}"

        evaluation_dataloader = create_dataloader(evaluation_index_file,
                                                  num_workers=opt.num_workers,
                                                  batch_size=opt.batch_size,
                                                  directory_structure=directory_structure,
                                                  shuffle=False)

        logging.info(f"Evaluating on dataset: {evaluation_dataset_name}")
        evaluation_acc, evaluation_ap, evaluation_r_acc, evaluation_f_acc = evaluate(model, evaluation_dataloader,
                                                                                     device)


if __name__ == "__main__":
    from options import TestOpt

    options = TestOpt()
    opt = options.parse()
    log_file = "evaluation_results.log"
    setup_logging(log_file)
    main(opt)