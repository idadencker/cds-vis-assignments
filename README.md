# Cultural Data Science (Visual Analytics) Exam 2024:

This repository holds all the assignments for visual analytics as part of the course Cultural Data Science 2024.


## Portfolio 1: Building image search algorithms
This program contains scripts that will load images of 1360 different flowers to determine, based on features, what five
other flowers are most similar to a chosen target image. One script uses the package OpenCV to extract a color
histogram for each image and compare across all flowers to determine which flowers resemble the target image the
most.
Another script applies the pre-trained image recognition and classification model, VGG16, to extract features from the
images and uses a nearest neighbor algorithm to calculate the cosine similarity between images. VGG16 is a
convolutional neural network model pretrained on the ImageNet dataset, which contains more than 14 million annotated
images of different categories. VGG16 is considered to be one of the best computer vision models to date.

## Portfolio 2: Image classification
This program contains scripts that will load, preprocess and classify the multiclass cifar10 dataset. One script implements
a logistic regression classifier, including hyperparameter tuning of defined hyperparameters to determine the model with
the greatest accuracy. The other script implements an architecturally more complex model, a multilayer perceptron (MLP)
model. MLP is a feedforward artificial neural network, consisting of fully connected neurons, capable of learning complex
patterns and relationships within data.

## Portfolio 3: Transfer learning with pretrained CNN
This program contains scripts that will load and fine-tune the VGG16 model to test how well the models perform on
predicting the class of different scanned documents of the Tobacco3482 dataset.
The VGG16 model is a convolutional neural network model pre-trained on the ImageNet dataset which contains more
than 14 million annotated images of different categories. VGG16 is considered to be one of the best computer vision
models to date. Training CNNs from scratch is extremely time-consuming and computationally heavy. When doing
transfer learning, we can load a pre-trained model and fine-tune it on new data to make it more task-specific.
However one problematic aspect of CNNs are their tendency to overfit when training on small datasets. To account for
such issue, batch normalization and data augmentation (DA) is applied to secure robustness.

## Portfolio 4: Detecting faces in historical newspapers
This program contains a script that will load images of scanned papers from three different Swiss newspapers to
investigate the presence of human faces over the years of publication.
This program will use a pre-trained CNN model fine-tuned for face detection.



