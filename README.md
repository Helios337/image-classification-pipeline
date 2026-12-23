# Image Classification Pipeline

> [!WARNING]
> After training, the saved model usually cannot be loaded.
> Training writes two different things to the same `best_model.pth`, so `server.py` and `hermes_agent.py` fail to read it.

This project trains a neural network to recognise what is in a picture, checks how good it is, and serves it through a web API.
It works with CIFAR-100, Food-101 or your own folder of images.

## What it does

- Loads CIFAR-100, Food-101 or your own images, one folder per class.
- Makes training harder on purpose with flips, rotations, noise, blur and colour changes, so the model copes with real pictures.
- Trains a ResNet18 network with one of two classification heads.
- Stops early when the model no longer improves, and keeps the best version.
- Exports the model to ONNX and can log each run with MLflow.
- Serves predictions with FastAPI.

## How it works

```mermaid
flowchart TD
    data["Images<br/>CIFAR-100, Food-101 or your own"] --> aug["src/dataset.py<br/>resize and augment"]
    aug --> train["train.py<br/>ResNet18, AdamW, early stopping"]
    train --> best[("checkpoints/<br/>best model")]
    train --> onnx["model.onnx"]
    best --> server["server.py<br/>FastAPI on port 8000"]
    best --> eval["hermes_agent.py<br/>evaluation and predictions"]
    photo["Your photo"] -->|POST /predict| server
```

| Model | Choose it with | Classification head |
|---|---|---|
| `CustomResNet` | `--model resnet18` (default) | Dropout and one layer, trained from scratch |
| `CNNClassifier` | `--model cnn_classifier` | Two layers with dropout, `--pretrained` starts from ImageNet weights |

## Run it

```bash
git clone https://github.com/Helios337/image-classification-pipeline.git
cd image-classification-pipeline
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Train on CIFAR-100, which is downloaded for you:

```bash
python train.py --dataset cifar100 --epochs 50 --batch-size 64
```

Train on your own images.
Give each class its own folder inside `--data-dir`, for example `my_images/cat/` and `my_images/dog/`.
One fifth of the images is kept for validation.

```bash
python train.py --dataset custom --data-dir ./my_images --epochs 50
```

Start the server and ask it about a picture:

```bash
MODEL_PATH=./checkpoints/best_model.pth python server.py
curl -X POST -F "file=@image.jpg" http://localhost:8000/predict
```

Run `python train.py --help` for every option.

## Test it

```bash
python test_pipeline.py
```

It runs four tests and needs no dataset.
It makes small random images in a temporary folder and checks the augmentations, both models, the data loading and two short rounds of training.
It ends with "All tests passed" when everything works.

While the server runs, http://localhost:8000/health tells you whether a model is loaded.

## Project layout

```text
src/dataset.py      loading, splitting and augmenting images
src/models.py       both models, training loop, early stopping, ONNX export
train.py            training from the command line
server.py           the web API
hermes_agent.py     evaluation and prediction files after training
test_pipeline.py    the tests
```

## Known limits

- **The saved model usually cannot be loaded.** Early stopping writes to the same `best_model.pth` as the full checkpoint and leaves out the class names, so `server.py` and `hermes_agent.py` fail to read it. The two need different file names.
- No trained model is included, so train one before you start the server.
- There are no published accuracy figures yet.
- The server uses `MODEL_TYPE=resnet` by default. Set `MODEL_TYPE=cnn_classifier` when you trained the other model.
