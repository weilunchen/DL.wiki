Deep Learning (CS4240)
Reproduction Project Blog Post
Group number 17

Paper: 
Automated Pavement Crack Segmentation Using U-Net-Based Convolutional Neural Network

Weilun Chen (4390377), w.chen-6@student.tudelft.nl
Marciano Jorden (4203992), m.r.f.jorden@student.tudelft.nl 

16th April 2021

![](https://github.com/weilunchen/DL/blob/unet_model/images/8438fda5b3ea123bd487c68bd6754bf2.png)

# Introduction

This blog has the educative purpose of showing the process behind our project of replicating the results of the paper: Automated Pavement Crack Segmentation Using U-Net-Based Convolutional Neural Network, written by Lau et al. (2020)1.

Automated pavement crack image segmentation is of great importance, as crack formations in pavements could pose risks to the users of the road. The proposed paper illustrates that there are great costs in accidents caused by pavement tearing. This would be $217.5 billion in the US alone1.

Many pavement crack systems utilise line-scan or area-scan cameras to detect cracks. A computational improvement would be to segment the pavement cracks from the road background. Techniques such as thresholding, mathematical morphology or edge detection come to mind.  However, these techniques are very prone to noise in images and typically do not generalize well. 

This paper proposes a deep learning approach to the image segmentation problem in pavement cracks. More specifically, this paper proposes a network architecture based on the U-Net model coupled with a pre-trained ResNet-34 model as encoder. The proclaimed results of the paper would illustrate that this deep learning approach outperformed existing models.

The aim of this project is to reproduce the obtained results of the authors found in tables 1 and 2 of their paper.  We will try to elaborate our approach to several aspects to this reproduction attempt. In particular we will dive deeper into the following aspects:

Reproduction of the model used in the paper
The used datasets and methods used to process them
The results of the running the model with the datasets

All code written for this project can be found here: https://github.com/weilunchen/DL



# Replication & Implementation of the model

We have decided to fully replicate the model used in the paper ourselves. The model was coded in Pytorch. The following figure depicts the model proposed in the paper: 
![](https://github.com/weilunchen/DL/blob/unet_model/images/90ee81446ff188d8d157906d01dcd461.png)
Figure 1: Network Architecture of the proposed model1 


This model is based on the U-Net model proposed by O. Ronneberger, P. Fischer and T. Brox. However, figure 1 illustrates a ResNet model as an encoder on the left side of the “U”.

We dissected the model into several components, illustrated by the various numbered blocks in figure 1, and named them appropriately:

ResNet Startblock: This block consists of a 2D convolutional layer followed by a batch normalization then finally a rectified Linear Unit layer (ReLU).
ResNet Block: This block represents a single ResNet unit block consisting of a double convolution. That is, two sequences of a 2D convolutional layer, batch normalization and ReLU.
UpSample Block: This block consists of the following operations; ReLU, batch normalization, a Concurrent Spatial, Channel Squeeze and Excitation layer2 (scSE) and finally a transpose convolutional layer.

Concurrent Spatial, Channel Squeeze and Excitation (scSE) is a concurrent action performance by a Spatial Squeeze and Channel Excitation block (cSE) as well as a Channel Squeeze and Spatial Excitation block (sSE). This method is proposed here and the needed operations can be depicted in figure 2.

![](https://github.com/weilunchen/DL/blob/unet_model/images/ebd9cf14ae4382348c271b542c433277%20(1).png)
Figure 2: Concurrent Spatial, Channel Squeeze and Excitation (scSE)2

We will provide code snippets for each of the main components.

![](https://github.com/weilunchen/DL/blob/unet_model/images/651a8753dd84b3cc1d2d12d7338275eb.png)
Figure 3: Code snippet of the ResNet Start block

![](https://github.com/weilunchen/DL/blob/unet_model/images/707f24c5de3425c45aa3498f23bbbfde.png)
Figure 4: Code snippet of the ResNet Unit block

![](https://github.com/weilunchen/DL/blob/unet_model/images/f1a677c4790d50f9fd427729ca4bad69.png)
Figure 5: Code snippet of the UpSample block

Furthermore, as figure 1 already depicts, each ResNet module consists of varying sizes of ResNet unit blocks. In the code repository, under the file resnet34_scratch.py, the class UNet implements the various components into the proposed model. In the forward method of this UNet class, we define the possible skip connections, and concatenations found in the model. 

The paper used a dice coefficient loss function3 to determine the loss of the model. This loss function was proposed to counter the severe class imbalance. The dice coefficient loss is determined by the following: 
![](https://github.com/weilunchen/DL/blob/unet_model/images/3c3268aa1fb095aee635da0519dabe50.png)
Where ŷ is the predicted output and y is the ground truth. Then the loss is determined by the division of the element wise multiplication and the sum of all matrix elements of the output and the ground truth.

The paper proposed an AdamW optimizer and a One Cycle scheduler for optimizer and scheduling during training. Pytorch provided both methods.
# Datasets

In order to evaluate and debug the models we used the following datasets:

Segmented MNIST, CFD4 and Crack5005
## Segmented MNIST 

The segmented MNIST is the first dataset that we used, and it was the most often used. We created this dataset by taking the images of the standard MNIST dataset and masking its pixel intensity values. The standard MNIST is a collection of 60,000 handwritten digits and is used a lot by machine learning users. MNIST images have a one-dimensional color space with pixel values ranging from 0 (represented as pure black) to 255 (represented as pure white). The mask simply converts all pixel values above 128 (the half-point) to 255 and values lower to 0. The intention of these segmented images is to be used as labels for the original images. The original MNIST dataset can be found here: http://yann.lecun.com/exdb/mnist/

![](https://github.com/weilunchen/DL/blob/unet_model/images/5.jpg)![](https://github.com/weilunchen/DL/blob/unet_model/images/unnamed.jpg)
Left: a standard MNIST image (upscaled). Right: the same image after segmentation.

You might think that there is not much of a challenge to learn to segment MNIST data, and you are entirely correct. The purpose of this dataset is to test whether the model trains correctly. We start with a dataset that would be simple to learn, so whenever the model does not perform well we can know for sure that the problem is related to bugs in the model and not the complexity of the dataset.

Another thing to mention is that at the same time that we mask the images we also scale the images to create multiple versions of this dataset. The smallest images have a size of 32 x 32 pixels, while the largest images are 320 x 320 pixels. The 32 x 32 sized images train considerably faster than the larger images, so we mainly used these to speed up development.
## CFD

CFD, or CrackForest Dataset, consists of 118 images of pavement cracks. This dataset was used in a ratio of 60:40 by the authors of the paper to their U-Net based model. The authors expanded this dataset by resizing the images to 128, 256 and 320. This dataset contains coloured images and ground truths of cracks in pavements. The ground truths are available in a MAT file format. By preprocessing these MAT files in Python, we can get the corresponding segmentation ground truth image back. The following figures illustrate a pavement crack and its processed ground truth:

![](https://github.com/weilunchen/DL/blob/unet_model/images/unnamed%20(1).jpg)![](https://github.com/weilunchen/DL/blob/unet_model/images/001.png)
A full colour image of a crack in CFD dataset and its corresponding segmentation

## Crack500

Crack500 is a dataset that consists of 1500 high-resolution images, also of coloured images of cracks in roads and pavements. The dataset has been pre-separated into train, validation and test subsets. Furthermore, each image is also available as multiple cropped images that can connect together to form the full image. As these images are smaller, they are easier to work with. These images have a resolution of 640 x 360 pixels. Each of the JPG images is accompanied by its segmented PNG counterpart that has the same file name (minus the file extension, of course).

![](https://github.com/weilunchen/DL/blob/unet_model/images/eefbafdd9f7f785f4021f19891856561.png)
Crack500 full sized image



→


Cropped images



The Crack500 and CFD files can be downloaded on this GitHub page: https://github.com/fyangneil/pavement-crack-detection

## Transformations

Just like in the experiment we try to reproduce we rescale the images to 128 x 128, 256 x 256 and 320 x 320 pixels. Before feeding the batches into the model we randomly transform the images. This is useful as it teaches the model to generalize to images in multiple orientations, which should increase the test accuracy. Three kinds transformations are performed:
Random rotations over any degree, the corners are augmented with mirrored versions of the image if needed.
Random horizontal and vertical flips.
Random increase or decrease of the light balance and contrast by a change of 0.05.



# Hardware acceleration

In order to speed up the training of the model, we applied GPU acceleration with PyTorch and CUDA. As our computers were dated in terms of internal hardware, we looked at cloud alternatives. With Google Cloud Computing credits assigned at the start of this project, it only seemed natural to choose Google Cloud as the platform to train our model on. However, we found that virtual machine instances with GPUs were not available all the time. This is likely a result of the current GPU shortage and will resolve over time.

For feeding the model we used PyTorch’s DataLoader class. This allowed the model to use all available CPU cores for fetching images.


# Results

The following table depicts the results obtained by the authors:
![](https://github.com/weilunchen/DL/blob/unet_model/images/93ffc37d4811c2077c6f5b05c58c89c6.png)

Unfortunately, we were unable to reproduce the given results due to technical complications. Our implemented model did improve on the loss in training. However, after a while the loss converged and would not decrease further. Sadly, this loss was still too high to make any meaningful segmentations. This is the reason we could not provide result tables to match the original paper.
# Debugging


We have spent many hours to debug the model. As we noticed that good model and parameter debugging guides are scarce we provide a summary of our process.

Firstly, we double checked all of the layers in the model to see whether they were implemented correctly and in the right order. Most layer components that we used came from the PyTorch library, but we needed to implement the scSE blocks ourselves. As there is quite some complexity in this block we replaced them with simpler elements, but the problem persisted.

The used optimizer and loss criterion was implemented with the PyTorch library. Somewhere down the line, we figured that the AdamW optimizer or the dice coefficient loss could contribute to the fact that the model was not performing as we would expect. Thus, we decided to try different optimizers, criterions and schedulers. However, this proved to be futile, as there was little to none difference in the results.

A next step would be to examine the written train method. The structure of our train method was fairly standard. For a number of epochs, we would train our model on the train set and verify on the test set. At the start of each training iteration, the gradient of the optimizer/model would be put on zero with optimizer.zero_grad() and at the end of each training iteration we would move forward with optimizer.step() and scheduler.step().

Furthermore, we tried to simplify the model to determine if the complexity of the initial model is the cause of the error. We have reduced the U-Net model to only the upper two levels and after that only the upper level. We also replaced the Upsample blocks with simple transpose convolutions. However, these alterations coped with the same problem and proved to be non beneficial in our debugging journey.

In order to dig deeper we made use of the library and dashboard of Weights and Biases (wandb) to debug our model at the parameter level. We ran the model and collected data, which was sent to the Weights and Biases dashboard. After the run we looked at the change of parameters over time to see whether we could spot anomalies, but these efforts also remained fruitless.


# Conclusion

We have implemented the U-Net based model with ResNet-34 as an encoder from scratch. The used datasets were preprocessed as the paper had mentioned. However, we were not able to produce results from the implemented model. Although the model did seem to be learning, it would not converge to a minimum. Given more time, we could improve our model or opt to use existing code to reproduce the paper.


# References

[1] Lau, S. L. H., Chong, E. K. P., Yang, X., & Wang, X. (2020). Automated Pavement Crack Segmentation Using U-Net-Based Convolutional Neural Network. IEEE Access, 8, 114892–114899. https://doi.org/10.1109/access.2020.3003638

[2] Roy, A. G., Navab, N., & Wachinger, C. (2018). Concurrent spatial and CHANNEL ‘Squeeze & Excitation’ in fully convolutional networks. Medical Image Computing and Computer Assisted Intervention – MICCAI 2018, 421-429. doi:10.1007/978-3-030-00928-1_48

[3] F. Milletari, N. Navab, and S.-A. Ahmadi, ``V-Net: Fully convolutional
neural networks for volumetric medical image segmentation,'' 2016,
arXiv:1606.04797. [Online]. Available: http://arxiv.org/abs/1606.04797

[4] Shi, Y., Cui, L., Qi, Z., Meng, F., & Chen, Z. (2016). Automatic Road Crack Detection Using Random Structured Forests. IEEE Transactions on Intelligent Transportation Systems, 17(12), 3434–3445. https://doi.org/10.1109/tits.2016.2552248

[5] Zhang, L., Yang, F., Daniel Zhang, Y., & Zhu, Y. J. (2016). Road crack detection using deep convolutional neural network. 2016 IEEE International Conference on Image Processing (ICIP), 3708–3712. https://doi.org/10.1109/icip.2016.7533052

