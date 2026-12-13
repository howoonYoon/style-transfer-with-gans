# Style Transfer with GANs

> Undergraduate lab seminar project (2021), implemented in PyTorch on Google Colab.

![overview](https://user-images.githubusercontent.com/75998991/143183824-214a01c6-61df-46c2-a9d1-788b6601226c.png)

I studied image generation and unpaired image-to-image translation by implementing GAN models step by step, from DCGAN to CycleGAN, and then tried to fix a known weakness of CycleGAN by borrowing ideas from DiscoGAN.

## Contents

| File | Description |
| --- | --- |
| [DCGAN.ipynb](DCGAN.ipynb) | DCGAN trained on **CelebA** (64×64) to generate face images |
| [CycleGAN.ipynb](CycleGAN.ipynb) | CycleGAN for unpaired translation on **horse2zebra** and **apple2orange** (256×256), plus a modified version with a feature-matching loss |
| [lab_seminar2.pdf](lab_seminar2.pdf) | Seminar slides summarising the experiments |

## CycleGAN setup

| | |
| --- | --- |
| Dataset | horse2zebra: 1,327 training / 140 test images, 256×256 |
| Optimizer | Adam, lr 2e-4, β = (0.5, 0.999), LambdaLR decay |
| Batch size / epochs | 1 / 200 |
| Losses | GAN: MSE (LSGAN) · Cycle: L1 (×10) · Identity: L1 (×5) |
| Tricks | Replay buffer of 50 generated images for the discriminator |

## Results

![results](https://user-images.githubusercontent.com/75998991/143184603-bd0d1a70-9d18-4805-961a-395e0889f9d8.png)

CycleGAN gave the best results among the models I tried, but it had two clear limitations:

1. **It changes texture and colour but not shape.** The generator has no component that learns higher-level features, so outlines of objects stay the same after translation.
2. **Dataset bias.** The training set has no pictures of people riding zebras, so when a rider appeared in a horse image the model painted zebra stripes on the person as well.

## Improvement: feature-matching loss

![improved](https://user-images.githubusercontent.com/75998991/143183632-c9635dcc-eb8e-4b60-8c8a-505f95cb1bf5.png)

To help CycleGAN change object shape, I followed the approach used in DiscoGAN:

- A new discriminator (`Discriminator2`) that returns its intermediate feature maps along with its prediction.
- A **feature-matching loss** (from *Improved Techniques for Training GANs*) added to the generator objective. It pulls the statistics of fake-image features towards those of real-image features.
- A U-Net-style generator with residual blocks and skip connections.

This version is called `Custom1GAN` in the notebook and was compared against the baseline on apple2orange.

## How to run

The notebooks were written for **Google Colab** with Google Drive mounted.

- **DCGAN:** put `img_align_celeba.zip` (CelebA) in your Drive root.
- **CycleGAN:** the notebook downloads the dataset from the [official CycleGAN dataset page](https://people.eecs.berkeley.edu/~taesung_park/CycleGAN/datasets/).

Then edit the `data_dir` / `ckpt_dir` paths to match your Drive layout. A GPU runtime is required.

## References

- Radford et al., *Unsupervised Representation Learning with Deep Convolutional GANs* (DCGAN), 2015
- Zhu et al., *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks* (CycleGAN), 2017
- Kim et al., *Learning to Discover Cross-Domain Relations with Generative Adversarial Networks* (DiscoGAN), 2017
- Salimans et al., *Improved Techniques for Training GANs*, 2016
