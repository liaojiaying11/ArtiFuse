# ArtiFuse: Texture-Aware Artifact Fusion for Generalizable AI-Generated Image Detection


## Setup 

Clone the respository locally:
```
https://github.com/liaojiaying11/ArtiFuse
```
Then, create a virtual eviroment and run:
```
pip install -r requirements.txt
```
(tested with python 3.10)


## Dataset


### Training Set

We adopt the training set in [CNNSpot](https://github.com/peterwang512/CNNDetection). 


### Test Set

The whole test set we used in our experiments can be downloaded from [AIGCDetectBenchmark](https://github.com/Ekko-zn/AIGCDetectBenchmark?tab=readme-ov-file).Extract the `.zip` file and place the `testset` directory inside the root directory of this repository.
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

