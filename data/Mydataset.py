import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from torch.utils.data import Dataset

import numpy as np
from PIL import Image

import cv2
import random
from io import BytesIO
from scipy.ndimage.filters import gaussian_filter

from utils import compute


class Imageset(Dataset):
    def __init__(self, root_dir, is_augment, directory_structure='simple'):
        window_size = 32
        stride = 16
        self.root_dir = root_dir
        self.is_augment = is_augment
        self.directory_structure = directory_structure
        self.data = self._load_data()
        self.data_augment = lambda img: data_augment(img, blur_prob=0.1,
                                                     blur_sig=[0.1, 3.0],
                                                     jpg_prob=0.1,
                                                     jpg_method=['cv2'],
                                                     jpg_qual=[30, 100])
        self.resize = transforms.Resize((224, 224))
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.unfold = nn.Unfold(kernel_size=(window_size, window_size), stride=stride)

    def _load_data(self):
        data = []
        if self.directory_structure == 'simple':
            self._load_simple_structure(data)
        elif self.directory_structure == 'nested':
            self._load_nested_structure(data)
        else:
            raise ValueError("Invalid directory_structure. Options: 'simple' or 'nested'.")
        return data

    def _load_simple_structure(self, data):
        for label_dir in os.listdir(self.root_dir):
            label_dir_path = os.path.join(self.root_dir, label_dir)
            if not os.path.isdir(label_dir_path):
                continue

            if label_dir == '0_real':
                label = 0
            elif label_dir == '1_fake':
                label = 1
            else:
                print(f"Unknown label directory: {label_dir}. Skipping.")
                continue

            for img_file in os.listdir(label_dir_path):
                img_path = os.path.join(label_dir_path, img_file)
                if not os.path.isfile(img_path):
                    continue

                if not self._is_image_file(img_file):
                    continue

                data.append((img_path, label))

    def _load_nested_structure(self, data):
        for category_dir in os.listdir(self.root_dir):
            category_dir_path = os.path.join(self.root_dir, category_dir)
            if not os.path.isdir(category_dir_path):
                continue

            for label_dir in os.listdir(category_dir_path):
                label_dir_path = os.path.join(category_dir_path, label_dir)
                if not os.path.isdir(label_dir_path):
                    continue

                if label_dir == '0_real':
                    label = 0
                elif label_dir == '1_fake':
                    label = 1
                else:
                    print(f"Unknown label directory: {label_dir} in {category_dir}. Skipping.")
                    continue

                for img_file in os.listdir(label_dir_path):
                    img_path = os.path.join(label_dir_path, img_file)
                    if not os.path.isfile(img_path):
                        continue

                    if not self._is_image_file(img_file):
                        continue

                    data.append((img_path, label))

    def _is_image_file(self, filename):
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']
        return any(filename.lower().endswith(ext) for ext in valid_extensions)

    def _adaptive_crop(self, img):
        height, width = img.shape[:2]
        if width < 64:
            width = 64
        if height < 64:
            height = 64
        if width != img.shape[1] or height != img.shape[0]:
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        new_width = width - (width % 32)
        new_height = height - (height % 32)
        cropped_img = img[:new_height, :new_width]
        return cropped_img

    def sort_patch(self, patches):
        n = patches.size(0)
        scores = torch.tensor([compute(patches[i]) for i in range(n)], device=patches.device)
        sorted_indices = torch.argsort(scores, descending=True)
        return sorted_indices






    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        block_size = 32
        img_path, label = self.data[idx]
        img=imread_uint(img_path)




        if self.is_augment:
            img=self.data_augment(img)
        img1=self.resize(Image.fromarray(img))
        img2=self._adaptive_crop(img)
        img1 = self.transform(img1)
        img2 = self.transform(Image.fromarray(img2))
        C, W, H = img2.shape
        patchs = self.unfold(img2.unsqueeze(0)).squeeze(0)

        _, L = patchs.shape
        patchs = patchs.transpose(0, 1).reshape(L, C, block_size, block_size)
        # patchs = image.unfold(1, block_size, block_size).unfold(2, block_size, block_size).permute(1,2,0,3,4)
        # patchs=patchs.reshape(-1,3,block_size,block_size)

        patch_index =self.sort_patch(patchs)
        high_patch=patchs[patch_index [:4]]
        high_patch=torch.cat(
                            (torch.cat((high_patch[0],high_patch[1]),dim=1),
                             torch.cat((high_patch[2],high_patch[3]),dim=1)),
                            dim=2)
        low_patch=patchs[patch_index [-4:]]
        low_patch=torch.cat(
                            (torch.cat((low_patch[0],low_patch[1]),dim=1),
                             torch.cat((low_patch[2],low_patch[3]),dim=1)),
                            dim=2)




        return img1,high_patch,low_patch,label











def data_augment(img, blur_prob, blur_sig, jpg_prob, jpg_method, jpg_qual):

    img = np.array(img)

    if random.random() < blur_prob:
        sig = sample_continuous(blur_sig)
        gaussian_blur(img, sig)

    if random.random() < jpg_prob:
        method = sample_discrete(jpg_method)
        qual = sample_discrete(jpg_qual)
        img = jpeg_from_key(img, qual, method)

    return img

def sample_continuous(s):
    if len(s) == 1:
        return s[0]
    if len(s) == 2:
        rg = s[1] - s[0]
        return random.random() * rg + s[0]
    raise ValueError("Length of iterable s should be 1 or 2.")

def sample_discrete(s):
    if len(s) == 1:
        return s[0]
    return random.choice(s)

def gaussian_blur(img, sigma):
    gaussian_filter(img[:,:,0], output=img[:,:,0], sigma=sigma)
    gaussian_filter(img[:,:,1], output=img[:,:,1], sigma=sigma)
    gaussian_filter(img[:,:,2], output=img[:,:,2], sigma=sigma)

def cv2_jpg(img, compress_val):
    img_cv2 = img[:,:,::-1]
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), compress_val]
    result, encimg = cv2.imencode('.jpg', img_cv2, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return decimg[:,:,::-1]

def pil_jpg(img, compress_val):
    out = BytesIO()
    img = Image.fromarray(img)
    img.save(out, format='jpeg', quality=compress_val)
    img = Image.open(out)
    img = np.array(img)
    out.close()
    return img

jpeg_dict = {'cv2': cv2_jpg, 'pil': pil_jpg}
def jpeg_from_key(img, compress_val, key):
    method = jpeg_dict[key]
    return method(img, compress_val)

rz_dict = {'bilinear': Image.BILINEAR,
           'bicubic': Image.BICUBIC,
           'lanczos': Image.LANCZOS,
           'nearest': Image.NEAREST}
def custom_resize(img, loadSize, rz_interp):
    interp = sample_discrete(rz_interp)
    return TF.resize(img, loadSize, interpolation=rz_dict[interp])


def imread_uint(path, n_channels=3):
    if n_channels == 1:
        img = cv2.imread(path, 0)  # cv2.IMREAD_GRAYSCALE
        img = np.expand_dims(img, axis=2)  # HxWx1
    elif n_channels == 3:
        img = cv2.imread(path)  # BGR or G
        try:
            if img.dtype != "uint8":
                img = cv2.convertScaleAbs(img)
        except:
            with open(path, 'rb') as f:
                f=f.read()
            f=f+B'\xff'+B'\xd9'
            img = Image.open(BytesIO(f)).convert("RGB").save(f"temp/temp.png")
            img = cv2.imread(f"temp/temp.png")
            if img.dtype != "uint8":
                img = cv2.convertScaleAbs(img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) # GGG
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # RGB
    return img

