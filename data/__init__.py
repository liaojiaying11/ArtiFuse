
from torch.utils.data import DataLoader

import torch
from data.Mydataset import Imageset




def create_dataloader(file_dir, directory_structure,batch_size, num_workers, is_augment=False, shuffle=False):
    dataset = Imageset(file_dir, is_augment, directory_structure=directory_structure)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return dataloader


