# from pix2pix
import os
import torch
import torch.nn as nn
from torch.nn import init
from torch.optim import lr_scheduler


class BaseModel(nn.Module):
    def __init__(self, opt):
        super(BaseModel, self).__init__()
        self.opt = opt
        self.total_steps = 0
        self.isTrain = opt.isTrain
        self.lr = opt.lr
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def save_networks(self, epoch):
        self.total_steps=self.total_steps+1
        save_filename = 'model_epoch_%s.pth' %self .total_steps
        save_path = os.path.join(self.save_dir, save_filename)
        os.makedirs(self.save_dir, exist_ok=True)
        # serialize model and optimizer to dict
        state_dict = {
            'model': self.model.state_dict(),
            'optimizer' : self.optimizer.state_dict(),
            'total_steps' : self.total_steps,
        }

        torch.save(state_dict, save_path)
        print(f'Saving model {save_path}')

    # load models from the disk
    def load_networks(self, epoch):
        load_filename = 'model_epoch_%s.pth' % epoch
        load_path = os.path.join(self.save_dir, load_filename)

        print('loading the model from %s' % load_path)
        # if you are using PyTorch newer than 0.4 (e.g., built from
        # GitHub source), you can remove str() on self.device
        state_dict = torch.load(load_path, map_location=self.device)
        if hasattr(state_dict, '_metadata'):
            del state_dict._metadata

        self.model.load_state_dict(state_dict['model'],strict=False)
        self.total_steps = state_dict['total_steps']

        if self.isTrain :
            self.optimizer.load_state_dict(state_dict['optimizer'])
            ### move optimizer state to GPU
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(self.device)

            for g in self.optimizer.param_groups:
                g['lr'] = self.opt.lr

    def eval(self):
        self.model.eval()

    def train(self):
        self.model.train()

    def test(self):
        with torch.no_grad():
            self.forward()

    def set_input(self, *args):
        """设置输入数据"""
        # 清空之前的输入
        self.inputs = []
        # 将 args 中的每个参数动态赋值给类的属性
        for idx, value in enumerate(args[:-1]):  # 处理除了最后一个参数之外的所有参数
            setattr(self, f"input{idx}", value.to(self.device))
            self.inputs.append(getattr(self, f"input{idx}"))
        # 将最后一个参数设置为 self.label

        self.labels = args[-1].to(self.device)
    def init_model(self):
        init_weights(self.model)



    def forward(self):
        """前向传播"""
        self.output = self.model(*self.inputs)

    def backward(self):
        """计算损失并执行反向传播"""
        self.loss = self.criterion(self.output, self.labels)
        self.loss.backward()

    def optimize_parameters(self):
        """优化模型参数"""
        self.forward()
        self.optimizer.zero_grad()
        self.backward()
        self.optimizer.step()
    def update_learning_rate(self, min_lr=1e-6):
        """更新学习率"""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = max(param_group['lr'] * 0.5, min_lr)
            if param_group['lr'] < min_lr:
                return False
        return True

def init_weights(net, init_type='normal', gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight'):
            # 检查权重是否已经被初始化（即是否为默认值）
            if m.weight.data.norm() == 0:
                if classname.find('Conv') != -1 or classname.find('Linear') != -1:
                    if init_type == 'normal':
                        init.normal_(m.weight.data, 0.0, gain)
                    elif init_type == 'xavier':
                        init.xavier_normal_(m.weight.data, gain=gain)
                    elif init_type == 'kaiming':
                        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
                    elif init_type == 'orthogonal':
                        init.orthogonal_(m.weight.data, gain=gain)
                    else:
                        raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
                elif classname.find('BatchNorm2d') != -1:
                    init.normal_(m.weight.data, 1.0, gain)
                else:
                    print(f"Warning: Initialization for {classname} is not handled.")


        if hasattr(m, 'bias') and m.bias is not None:
            # 检查偏置是否已经被初始化
            if m.bias.data.norm() == 0:
                init.constant_(m.bias.data, 0.0)
            

    print('initialize network with %s' % init_type)
    net.apply(init_func)



