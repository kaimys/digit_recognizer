# Digit Recognizer

**As Kaggle describes it:**

> MNIST ("Modified National Institute of Standards and Technology") is the de facto “hello world” dataset of computer vision. Since its release in 1999, this classic dataset of handwritten images has served as the basis for benchmarking classification algorithms. As new machine learning techniques emerge, MNIST remains a reliable resource for researchers and learners alike.

For me, it was an opportunity to learn about PyTorch using real data and experiment with different network layouts. Surprisingly, you can achieve an accuracy of 97.675% with just one hidden layer of 64 neurons. Adding an extra layer (186 and 44 neurons) only improves the accuracy slightly to 97.853%, but with a third layer, the accuracy actually drops again. The standard approach is to use convolutional neural networks (CNNs), which achieved an accuracy of Score: 99,2%, comparable with the latest papers on this topic.

Additional features like sorting out outliers or dropout (yet not implemented) can further improve the performance. By sorting out outliers my model could achieve **99.45%**.

[Kaggle Competition](https://www.kaggle.com/competitions/digit-recognizer)

## Research

_The result obtained by CapsNet is an accuracy rate of **99.75%**, and it is the best result published so far. Another inspiring result is that CapsNet only needs a small amount of data to get the excellent performance._  
[Assessing Four Neural Networks on Handwritten Digit Recognition Dataset (MNIST)](https://arxiv.org/pdf/1811.08278)

[Example notebook](https://www.kaggle.com/code/abhigupta4981/capsule-net-for-mnist-using-pytorch) with a CapsNet implementation and an accuracy of 98.885%

_Our hybrid model, which uses CNNs for feature extraction and Support Vector Machines (SVMs) for classification, achieves an accuracy of **99.30%**._  
[Handwritten Digit Recognition: An Ensemble-Based Approach for Superior Performance ](https://arxiv.org/pdf/2503.06104)

_Using MNIST standard handwritten numeral data samples, after pre-processing them, they are divided into training and test sets, and the AlexNet model is trained and tested on the collected handwritten brush numeral samples and the accuracy of the obtained numerals recognition reaches **98.92%**._  
[AlexNet-based digital recognition system for handwritten brushes](https://dl.acm.org/doi/10.1145/3558819.3565134)

_Finally the overall evaluated performance our model based performance metrics comparing the others fundamental algorithms are shown in the Table 1.
where the accuracy and Recall of the models between the range of 74.8% to 97.8% and the F1-score and Precision of the models between the range of 74.7%
to 97.8%. But in our model accuracy is **98.9%**, Recall is 99.7%, F1-score is 99.9% and Precision is 99.3%._  
[MNIST Handwritten Digit Recognition Using a Deep Learning-based Modified Dual Input Convolutional Neural Network (DICNN) Model](https://www.researchgate.net/publication/379839626_MNIST_Handwritten_Digit_Recognition_Using_a_Deep_Learning-based_Modified_Dual_Input_Convolutional_Neural_Network_DICNN_Model)

## Usage

The script allows to experiment with different network layouts and the hyper parameters. It also supports CUDA and data augmentation with [torchvision.transforms](https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_transforms_illustrations.html).

```
usage: dr.py [-h] [--network NETWORK] [--epochs EPOCHS] [--batch_size BATCH_SIZE] [--learning_rate LEARNING_RATE]
             [--data_augment] [--device {cpu,cuda}] [--model_path MODEL_PATH]
             {train,eval,submit} csv_path

positional arguments:
  {train,eval,submit}   Command to execute: train, eval, or submit
  csv_path              Path to the CSV file for training or evaluation

options:
  -h, --help            show this help message and exit
  --network NETWORK     Comma-separated sizes of hidden layers, e.g., '64' or '186,44' or just 'cnn' for convolutional
                        network
  --epochs EPOCHS       Number of training epochs
  --batch_size BATCH_SIZE
                        Batch size for training
  --learning_rate LEARNING_RATE
                        Learning rate for optimizer
  --data_augment        Enable data augmentation
  --device {cpu,cuda}   Device to use for training. Defaults to cuda if available
  --model_path MODEL_PATH
                        Path to save or load the model
```

## Training

### One Hidden Layer

This is the simplest leayout with only one hidden layer and 64 neurons. I splittet the originial training set into a dev set (80%) and an eval set (20%) to evaluate models internally.

```
py ./dr.py train --network 64 --batch_size 60 --epochs 100 --learning_rate 0.2 ./data/dev.csv
Epoch 100/100, Loss: 0.027590968853259883
py ./dr.py eval ./data/eval.csv
Accuracy: 97.51160852482438%
Kaggle Score: 0.97492
```

![](graphs/loss_graph-lr02.png)

This was quite a good result, so do a run on the full training set and enable data augmentation.

```
py ./dr.py train --network 64 --batch_size 60 --epochs 400 --learning_rate 0.2 --data_augment ./data/train.csv
Epoch 100/400, Loss: 0.02388781671997484
Epoch 400/400, Loss: 0.009229173346276898
py ./dr.py eval ./data/train.csv
Accuracy: 99.93333333333334%
Kaggle Score: 0.97675
```

![](graphs/loss_graph-lr02-augmented-400e.png)

### Two hidden Layers

```
py ./dr.py train --network 283,43 --batch_size 60 --epochs 100 --learning_rate 0.2 ./data/dev.csv
Epoch 100/100, Loss: 7.713268837303242e-05
py ./dr.py eval --network 283,43 ./data/eval.csv
Accuracy: 97.85688772472913%
```

![](graphs/loss_graph-283-43.png)

```
py ./dr.py train --network 283,43 --batch_size 60 --epochs 150 --learning_rate 0.2 ./data/train.csv
Epoch 100/150, Loss: 6.472342207469442e-05
Epoch 150/150, Loss: 3.918153312305605e-05
py ./dr.py eval --network 283,43 ./data/train.csv
Accuracy: 100.0%
Kaggle Score: 0.97853
```

![](graphs/loss_graph-283-43-150e-lr02.png)

### Three Hidden Layers

```
py ./dr.py train --network 263,89,30 --batch_size 60 --epochs 150 --learning_rate 0.2 ./data/dev.csv
Epoch 100/150, Loss: 0.000310951989618578
Epoch 150/150, Loss: 0.0001515323884687501
py ./dr.py eval --network 263,89,30 ./data/eval.csv
Accuracy: 97.32110965591141%
```

![](graphs/loss_graph-263-89-30.png)

### Convolutional Neural Network

```
py ./dr.py train --network cnn --batch_size 60 --epochs 150 --learning_rate 0.2 ./data/dev.csv
Epoch 100/150, Loss: 1.165769253278625e-05
Epoch 150/150, Loss: 7.156575124611475e-06
py ./dr.py eval --network cnn ./data/eval.csv
Accuracy: 98.77366353137278%
```

![](graphs/loss_graph-cnn.png)

```
py ./dr.py train --network cnn --batch_size 60 --epochs 200 --learning_rate 0.2 --data_augment ./data/train.csv
Epoch 100/200, Loss: 0.0013513909553409878
Epoch 200/200, Loss: 0.0011359801497333676
py ./dr.py eval --network cnn ./data/train.csv
Accuracy: 99.99761904761905%
Kaggle Score: 0.99200
```

![](graphs/loss_graph-cnn-train-augmented-200e.png)

## Outliers

Outliers are images with poor quality because the are mislabeld, have poor handwriting, are corrupted. They can effect model performance
negativly and you can sort them out with `--sort_outliers`during evaluation of the trainig set.

```
py ./dr.py train --network cnn --batch_size 60 --epochs 100 --learning_rate 0.1 --data_augment --sort_outliers --split 1:5 ./data/train.csv
py ./dr.py train --network cnn --batch_size 60 --epochs 100 --learning_rate 0.1 --data_augment --sort_outliers --split 2:5 ./data/train.csv
py ./dr.py train --network cnn --batch_size 60 --epochs 100 --learning_rate 0.1 --data_augment --sort_outliers --split 3:5 ./data/train.csv
py ./dr.py train --network cnn --batch_size 60 --epochs 100 --learning_rate 0.1 --data_augment --sort_outliers --split 4:5 ./data/train.csv
py ./dr.py train --network cnn --batch_size 60 --epochs 100 --learning_rate 0.1 --data_augment --sort_outliers --split 5:5 ./data/train.csv
```

This splits the trainig set in 5 parts and usses the 1., 2., 3., 4. and 5. for evaluation. Every missclassified image will be shown in a
popup and you can decide it to put on an ignore list. You have to do this 5 times (depending on your split) to get every outlier.

If train the model with `--sort_outliers` on the full set you can remove the outliers from training.

```
py .\dr.py train --network cnn --batch_size 60 --epochs 200 --learning_rate 0.1 --data_augment  --sort_outliers .\data\train.csv
py .\dr.py eval --network cnn .\data\train.csv
Accuracy: 99.93809523809524%
Kaggle Score: 0.99450
```

## Evaluation

The _eval_ command prints out the accuracy and generates useful diagrams, such as an overview of all incorrectly classified images, sorted by true value (T). The label shows the true value (T), the predicted value (P) and the probability of the prediction (the softmax of the ten output neurons). It also shows the image index in case you wish to exclude images from the training set. This could help to improve the quality of the training set.

![](graphs/wrongly_classified_images.png)

This diagram shows that "7" and "0" are the digits that are most often predicted incorrectly. The wrong predictions most often assign "8" and "9".

![](graphs/wrong_cases_distribution.png)

The confusion matrix shows which pairs of predictions occur most frequently.

![](graphs/confusion_matrix.png)

## Submission

The _submit_ command creates the CSV file for Kaggle in the `data/submission.csv` folder.

```
py ./dr.py submit --network cnn ./data/test.csv
```
