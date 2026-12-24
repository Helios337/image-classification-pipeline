#!/usr/bin/env python3
"""
Check a trained model.

It runs the model on every validation image once, then writes:
1. how good it is: accuracy, a report per class and a confusion matrix
2. every prediction, as CSV and JSON
3. run_api.py, which starts the web server with this model
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import load_cifar100, load_food101, create_dataloaders
from src.models import load_checkpoint, pick_device


def load_validation_data(dataset_type, data_dir, image_size):
    """The same validation images, at the same size, that training used."""
    loaders = {'cifar100': load_cifar100, 'food101': load_food101, 'custom': create_dataloaders}
    _, val_loader, _ = loaders[dataset_type](
        data_dir=data_dir, batch_size=64, image_size=image_size, num_workers=0
    )
    return val_loader


def predict_validation_set(checkpoint_path, data_dir, dataset_type='cifar100', device='auto'):
    """Return the class names, the probability of every class for every image, and the right answers."""
    device = pick_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    val_loader = load_validation_data(dataset_type, data_dir, checkpoint['image_size'])

    probs, targets = [], []
    with torch.no_grad():
        for inputs, batch_targets in val_loader:
            probs.append(torch.softmax(model(inputs.to(device)), dim=1).cpu())
            targets.append(batch_targets)
    return checkpoint['classes'], torch.cat(probs), torch.cat(targets)


def evaluate_model(classes, probs, targets, output_dir):
    """Measure the model and save a report per class and the confusion matrix."""
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt

    predicted = probs.argmax(dim=1)
    best_five = probs.topk(min(5, len(classes)), dim=1).indices
    accuracy = (predicted == targets).float().mean().item()
    top5_accuracy = (best_five == targets.unsqueeze(1)).any(dim=1).float().mean().item()

    labels = list(range(len(classes)))
    report = classification_report(
        targets, predicted, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(targets, predicted, labels=labels)
    mistakes = Counter(
        (classes[t], classes[p]) for t, p in zip(targets.tolist(), predicted.tolist()) if t != p
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'classification_report.json', 'w') as f:
        json.dump({**report, 'top_5_accuracy': top5_accuracy}, f, indent=4)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    if len(classes) <= 30:  # More names than this do not fit
        ax.set_xticks(labels, classes, rotation=90)
        ax.set_yticks(labels, classes)
    plt.savefig(output_dir / 'confusion_matrix.png', bbox_inches='tight')
    plt.close()

    print(f"Validation images: {len(targets)}")
    print(f"Accuracy: {accuracy:.2%}")
    if len(classes) > 5:
        print(f"Right answer among the first five: {top5_accuracy:.2%}")
    if mistakes:
        print("Most common mistakes:")
        for (true, wrong), count in mistakes.most_common(5):
            print(f"  {true} taken for {wrong}: {count}")
    return {
        'accuracy': accuracy,
        'top_5_accuracy': top5_accuracy,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
    }


def export_predictions(classes, probs, targets, output_path):
    """Save every prediction as JSON, and as CSV next to it."""
    predictions = []
    for prob, target in zip(probs, targets.tolist()):
        best_five = prob.topk(min(5, len(classes))).indices.tolist()
        predictions.append({
            'image_id': len(predictions),
            'predicted_class': classes[best_five[0]],
            'predicted_index': best_five[0],
            'true_class': classes[target],
            'true_index': target,
            'confidence': prob[best_five[0]].item(),
            'top_5_predictions': [
                {'class': classes[i], 'confidence': prob[i].item()} for i in best_five
            ],
        })

    output_path = Path(output_path)
    pd.DataFrame(predictions).to_csv(output_path.with_suffix('.csv'), index=False)
    with open(output_path, 'w') as f:
        json.dump(predictions, f, indent=4)
    return predictions


def create_api_run_script(checkpoint_path):
    """Create a script for running the API server."""

    api_script = f"""#!/usr/bin/env python3
import os
os.environ['MODEL_PATH'] = {str(Path(checkpoint_path).resolve())!r}

from server import app
import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
"""

    script_path = Path('run_api.py')
    script_path.write_text(api_script)
    script_path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description='Check a trained model and save its predictions')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'food101', 'custom'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--output-dir', type=str, default='./outputs')
    parser.add_argument('--device', type=str, default='auto', help='auto, cuda, mps or cpu')

    args = parser.parse_args()

    classes, probs, targets = predict_validation_set(
        args.checkpoint, args.data_dir, args.dataset, args.device
    )
    evaluate_model(classes, probs, targets, args.output_dir)
    export_predictions(classes, probs, targets, Path(args.output_dir) / 'predictions.json')
    create_api_run_script(args.checkpoint)

    print(f"\nReport, confusion matrix and predictions are in {args.output_dir}")
    print("Start the server with this model: python run_api.py")


if __name__ == '__main__':
    main()
