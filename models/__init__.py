import torch
import torch.nn as nn
from timm.loss import LabelSmoothingCrossEntropy

from models.basic_model import BaseModel
from models.basic_model import init_weights
from models.ArtiFuse import fuseModel, srmModel, apvModel


class APVModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)

        self.model = apvModel(opt).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999))

        if opt.isTrain and opt.smoothing > 0:
            self.criterion = LabelSmoothingCrossEntropy(smoothing=opt.smoothing).to(self.device)
        else:
            self.criterion = nn.CrossEntropyLoss(torch.tensor([0.2, 0.8])).to(self.device)

    def forward(self):
        self.output = self.model(*self.inputs)

    def backward(self):
        self.loss = self.criterion(self.output, self.labels)
        self.loss.backward()


class ARTModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)

        self.model = artifactModel(opt).to(self.device)
        for param in self.model.f_extractor1.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999))

        if opt.isTrain and opt.smoothing > 0:
            self.criterion = LabelSmoothingCrossEntropy(smoothing=opt.smoothing).to(self.device)
        else:
            self.criterion = nn.CrossEntropyLoss(torch.tensor([0.2, 0.8])).to(self.device)

    def forward(self):
        self.output = self.model(*self.inputs)

    def backward(self):
        self.loss = self.criterion(self.output, self.labels)
        self.loss.backward()


class ASFuseModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)

        self.model = fuseModel(opt).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999))

        if opt.isTrain and opt.smoothing > 0:
            self.criterion1 = LabelSmoothingCrossEntropy(smoothing=opt.smoothing).to(self.device)
            self.criterion2 = LabelSmoothingCrossEntropy(smoothing=opt.smoothing).to(self.device)
        else:
            self.criterion = nn.CrossEntropyLoss(torch.tensor([0.2, 0.8])).to(self.device)

    def forward(self):
        self.output1, self.output2 = self.model(*self.inputs)

    def backward(self):
        self.loss = self.criterion1(self.output1, self.labels)
        self.loss2 = self.criterion2(self.output2, self.labels)
        self.loss = self.loss + self.loss2
        self.loss.backward()
























