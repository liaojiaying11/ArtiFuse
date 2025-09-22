import argparse

class TrainOpt():
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Train the FAD_Model.")
        self.parser.add_argument('--train_index_file', type=str, default=r"../AIGCBench/train", required=False, help='Path to the training index file')
        self.parser.add_argument('--val_index_file', type=str, default=r"../AIGCBench/test/stable_diffusion_v_1_4", required=False, help='Path to the validation index file')
        self.parser.add_argument('--num_epochs', type=int, default=10, required=False, help='Number of epochs to train')
        self.parser.add_argument('--lr', type=float, default=0.0001, required=False, help='Initial learning rate')
        self.parser.add_argument('--min_lr', type=float, default=1e-6, required=False, help='Minimum learning rate')
        self.parser.add_argument('--num_workers', type=int, default=5, required=False, help='Number of workers for data loading')
        self.parser.add_argument('--model_path', type=str,required=False, help='Path to the pre-trained model weights')
        self.parser.add_argument('--isTrain', type=bool, default=True, required=False)
        self.parser.add_argument('--batch_size', type=int, default=32, required=False, help='Batch size for training and validation')
        self.parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', required=False, help='Directory to save checkpoints')
        self.parser.add_argument('--name', type=str, default='var', required=False, help='Name of the experiment')
        self.parser.add_argument('--smoothing', type=float, default=0.1, required=False, help='Label smoothing')
        self.parser.add_argument('--init_context_embedding', type=str, default='', help="Initial context embedding text.")
        self.parser.add_argument('--num_context_embedding', type=int, default=8, help="Number of context embeddings.")
        self.parser.add_argument('--pretrained_model_path', type=str, default='ViT-L/14', help="Pretrained model path.")
        self.parser.add_argument('--model_class')
    def parse(self):
        self.opt = self.parser.parse_args()
        return self.opt
class TestOpt():
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Train the FAD_Model.")

        self.parser.add_argument('--num_epochs', type=int, default=10, required=False,
                                 help='Number of epochs to train')
        self.parser.add_argument('--lr', type=float, default=0.00005, required=False, help='Initial learning rate')
        self.parser.add_argument('--min_lr', type=float, default=1e-6, required=False, help='Minimum learning rate')
        self.parser.add_argument('--num_workers', type=int, default=5, required=False,
                                 help='Number of workers for data loading')
        self.parser.add_argument('--model_path',type=str, required=False,
                                 help='Path to the pre-trained model weights')
        self.parser.add_argument('--isTrain', type=bool, default=False, required=False)
        self.parser.add_argument('--batch_size', type=int, default=32, required=False,
                                 help='Batch size for training and validation')
        self.parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', required=False,
                                 help='Directory to save checkpoints')
        self.parser.add_argument('--name', type=str, default='drop_out', required=False, help='Name of the experiment')
        self.parser.add_argument('--smoothing', type=float, default=0.1, required=False, help='Label smoothing')
        self.parser.add_argument("--test_datasets", type=str, required=True,
                                 help="Comma-separated list of test datasets (e.g., biggan,gaugan)")
        self.parser.add_argument('--init_context_embedding', type=str, default='',
                                 help="Initial context embedding text.")
        self.parser.add_argument('--num_context_embedding', type=int, default=8, help="Number of context embeddings.")
        self.parser.add_argument('--pretrained_model_path', type=str, default='ViT-L/14', help="Pretrained model path.")
        self.parser.add_argument('--model_class')
    def parse(self):
        self.opt = self.parser.parse_args()
        return self.opt