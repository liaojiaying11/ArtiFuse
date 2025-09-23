# ArtiFuse: Texture-Aware Artifact Fusion for Generalizable AI-Generated Image Detection



## Overall Framework
<p align="center"><img src="docs/Artifuse_overview.jpg" width="800"/></p>


## Requirements


Recommended tested environment:
- CUDA 11.8
- Python 3.10
- Pytorch 2.5.1

The code may also run under other compatible versions; however, the above configuration is recommended for best reproducibility.

## Setup 

Clone the repository locally:
```
https://github.com/liaojiaying11/ArtiFuse
```
Then, create a virtual environment and run:
```
pip install -r requirements.txt
```
(tested with Python 3.10)


## Dataset


### Training Set

We adopt the training set in [CNNSpot](https://github.com/peterwang512/CNNDetection). 


### Testing Set

The whole test set we used in our experiments can be downloaded from [AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark?tab=readme-ov-file). Extract the `.zip` file and place the `testset` directory inside the root directory of this repository.
```
testset
├── ADM
│   ├── 0_real
│   └── 1_fake
├── biggan
│   ├── 0_real
│   └── 1_fake
├── cyclegan
│   ├── 0_real
│   └── 1_fake
└── ...
```


## Get Started

### Training
Training on ProGAN, run the following command:
```
python train.py --name test --trainset dataset/progan/train --valset dataset/progan/val
```


### Testing
To test the model, run the following command:
```
python  eval.py --name test --model_path [patch/to/checkpoint] --test_datasets [patch/to/testset]
```


## Acknowledgements
Our code is developed based on [AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark?tab=readme-ov-file), [ConvNeXt](https://github.com/facebookresearch/ConvNeXt-V2) and [CLIP](https://github.com/openai/CLIP). Thanks for their wonderful works. 

