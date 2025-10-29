# Read Me

_Using MNIST standard handwritten numeral data samples, after pre-processing them, they are divided into training and test sets, and the AlexNet model is trained and tested on the collected handwritten brush numeral samples and the accuracy of the obtained numerals recognition reaches 98.92%._

[Kaggle Competition](https://www.kaggle.com/competitions/digit-recognizer)

```
usage: dr.py [-h] [--hidden_size HIDDEN_SIZE] [--epochs EPOCHS] [--batch_size BATCH_SIZE]
             [--learning_rate LEARNING_RATE] [--device DEVICE]
             {train,eval,submit} csv_path

positional arguments:
  {train,eval,submit}
  csv_path

options:
  -h, --help            show this help message and exit
  --hidden_size HIDDEN_SIZE
  --epochs EPOCHS
  --batch_size BATCH_SIZE
  --learning_rate LEARNING_RATE
  --device DEVICE
```

## Neural Network

1. Setup 1  
   There is one hidden layer with 64 neurons. So all layers are 784, 64, 10.

2. Setup 2  
   With one additional hidden layer: 784, 186, 44, 10

## First Results

```
py .\dr.py train --batch_size 100 --epochs 100 --learning_rate 0.3 .\data\train.csv
Epoch 100/100, Loss: 0.0007816037104930729
Score: 0.97235

py .\dr.py train --batch_size 100 --epochs 100 --learning_rate 0.35 .\data\dev.csv
Epoch 100/100, Loss: 0.0009711158408929155
Accuracy: 96.88058102155019%

py .\dr.py train --batch_size 100 --epochs 320 --learning_rate 0.25 .\data\dev.csv
Epoch 100/320, Loss: 0.0011485072806407075
Epoch 320/320, Loss: 0.0002411205531797477
Accuracy: 97.36873437313966%
Score: 0.97235

py .\dr.py train --batch_size 100 --epochs 336 --learning_rate 0.35 .\data\dev.csv
Epoch 100/336, Loss: 0.000682906238492761
Epoch 336/336, Loss: 0.00014584148189648662
Accuracy: 97.22586022145494%

py .\dr.py train --batch_size 1000 --epochs 672 --learning_rate 0.35 .\data\train.csv
Epoch 100/672, Loss: 0.030539081077135745

py .\dr.py train --batch_size 100 --epochs 1000 --learning_rate 0.35 .\data\train.csv
Epoch 100/1000, Loss: 0.0006137425853272102
Epoch 320/1000, Loss: 0.0001399478993681398
Epoch 336/1000, Loss: 0.0001320716167009821
Epoch 1000/1000, Loss: 3.641342449056884e-05
PS C:\Users\kai\Workspace\torch-test1> py .\dr.py eval .\data\train.csv
Accuracy: 100.0%
Score: 0.97292
```

## With CUDA

```
py .\dr.py train --batch_size 100 --epochs 100 --learning_rate 0.35 .\data\dev.csv
Epoch 100/100, Loss: 0.00280857442604248
Accuracy: 95.07084176687701%
```

![](models/loss_graph-cuda.png)

## With Data Aumentation

```
py .\dr.py train --batch_size 100 --epochs 100 --learning_rate 0.35 .\data\dev.csv
Epoch 100/100, Loss: 0.08618947811623709
Accuracy: 94.5945945945946%
```

![](models/loss_graph-aumentation.png)

## Lower Learning Rate

```
py .\dr.py train --batch_size 60 --epochs 100 --learning_rate 0.2 .\data\dev.csv
Epoch 100/100, Loss: 0.027590968853259883
Accuracy: 97.51160852482438%
Score: 0.97492
```

![](models/loss_graph-lr02.png)

```
py .\dr.py train --batch_size 60 --epochs 400 --learning_rate 0.2 .\data\train.csv
Epoch 100/400, Loss: 0.02388781671997484
Epoch 400/400, Loss: 0.009229173346276898
py .\dr.py eval .\data\train.csv
Accuracy: 99.93333333333334%
Score: 0.97675
```

![](models/loss_graph-lr02-augmented-400e.png)

## Two hidden Layers

```
py .\dr.py train --hidden_size 283,43 --batch_size 60 --epochs 100 --learning_rate 0.2 .\data\dev.csv
Epoch 100/100, Loss: 7.713268837303242e-05
py .\dr.py eval --hidden_size 283,43 .\data\eval.csv
Accuracy: 97.85688772472913%
```

![](models/loss_graph-283-43.png)

```
py .\dr.py train --hidden_size 283,43 --batch_size 60 --epochs 200 --learning_rate 0.2 .\data\dev.csv
Epoch 100/200, Loss: 7.7846252253621e-05
Epoch 200/200, Loss: 3.343705575119797e-05
py .\dr.py eval --hidden_size 283,43 .\data\eval.csv
Accuracy: 97.73782593165853%
```

![](models/loss_graph-283-43-200e.png)

```
py .\dr.py train --hidden_size 283,43 --batch_size 60 --epochs 150 --learning_rate 0.2 .\data\train.csv
Epoch 100/150, Loss: 6.472342207469442e-05
Epoch 150/150, Loss: 3.918153312305605e-05
```

## Three Hidden Layers

```
py .\dr.py train --hidden_size 263,89,30 --batch_size 60 --epochs 150 --learning_rate 0.2 .\data\dev.csv
Epoch 100/150, Loss: 0.000310951989618578
Epoch 150/150, Loss: 0.0001515323884687501
py .\dr.py eval --hidden_size 263,89,30 .\data\eval.csv
Accuracy: 97.32110965591141%
```

![](models/loss_graph-263-89-30.png)
