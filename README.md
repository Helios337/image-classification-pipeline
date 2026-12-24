# Image Classification Pipeline

This project trains a neural network to recognise what is in a picture, checks how good it is, and serves it through a web API.
It works with CIFAR-100, Food-101 or your own folder of images.

![The upload page with a photo of a coffee cup. The model is not sure and lists bowl, can, cup, plate and orange with their shares.](docs/upload-page.png)

*A coffee cup from above. The model is not sure, and the page says so. Photo: Rachel Michetti, CC0.*

## What it does

- Loads CIFAR-100, Food-101 or your own images, one folder per class.
- Makes training harder on purpose with flips, rotations, noise, blur and colour changes, so the model copes with real pictures.
- Trains a ResNet18 network with one of two classification heads.
- Stops early when the model no longer improves, and keeps the best version.
- Exports the model to ONNX and can log each run with MLflow.
- Serves predictions with FastAPI, with a page where you can try your own pictures.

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

## How good it is

A model trained with the command below names 100 kinds of things from CIFAR-100.

| On the 10,000 CIFAR-100 test images | |
|---|---|
| The first answer is right | **71.8%** |
| The right answer is among the first five | **93.0%** |
| The first answer is right when the model is at least 70% sure (54% of the images) | 93.0% |

```bash
python train.py --dataset cifar100 --model cnn_classifier --pretrained --image-size 128 \
  --batch-size 64 --lr 0.0003 --lr-scheduler-patience 0 --epochs 8
python hermes_agent.py --checkpoint checkpoints/best_model.pth
```

Training took 34 minutes on an Apple M3.
The accuracy still rose in the last epoch, so longer training should help.

Training also uses these test images to pick its best epoch, which can make the numbers slightly too good.
CIFAR-100 images are only 32 by 32 pixels, so expect more mistakes with your own photos.
It does best with motorcycles (97%) and sunflowers (96%), and worst with seals (21%) and boys (36%).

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

Training uses an Nvidia card or the graphics part of a Mac when there is one.
Choose another device with `--device cuda`, `--device mps` or `--device cpu`.

Train on your own images.
Give each class its own folder inside `--data-dir`, for example `my_images/cat/` and `my_images/dog/`.
One fifth of the images is kept for validation.

```bash
python train.py --dataset custom --data-dir ./my_images --epochs 50
```

See how good your model is.
This writes a report per class, a confusion matrix and every prediction to `outputs/`:

```bash
python hermes_agent.py --checkpoint checkpoints/best_model.pth --dataset custom --data-dir ./my_images
```

Start the server, then open http://localhost:8000 and choose a picture:

```bash
python server.py
```

Programs can ask it too:

```bash
curl -X POST -F "file=@image.jpg" http://localhost:8000/predict
```

The server uses `checkpoints/best_model.pth`.
Set `MODEL_PATH` for another model, `PORT` for another port and `DEVICE` to run on a graphics card.

Run `python train.py --help` for every option.

## Test it

```bash
python test_pipeline.py
```

It runs eight tests and needs no dataset.
It makes small images in a temporary folder, trains both models on them, then evaluates and serves each saved model.
It also checks the augmentations, the data loading, unreadable files and photos that a phone saved sideways.
It ends with "All tests passed" when everything works.

While the server runs, http://localhost:8000/health tells you whether a model is loaded.

## Project layout

```text
src/dataset.py      loading, splitting and augmenting images
src/models.py       both models, training loop, early stopping, ONNX export
train.py            training from the command line
server.py           the web API
index.html          the page for trying your own pictures
hermes_agent.py     accuracy, confusion matrix and predictions after training
test_pipeline.py    the tests
```

## Known limits

- No trained model is included, so train one before you start the server.
- The model always picks one of the classes it was trained on, also for a picture of something else. The page says so when it is less than 50% sure.
- The server reads JPG and PNG files, but not the HEIC files of an iPhone.

## Licence

[MIT](LICENSE)
