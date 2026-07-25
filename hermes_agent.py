#!/usr/bin/env python3
"""
Hermes Agent Script: Complete Remaining Tasks for Image Classification Pipeline

This script automates the remaining components of the pipeline that need to be completed:
1. Evaluation + Metrics (Slice 3) - Generate detailed evaluation metrics
2. Prediction Export (Slice 4) - Export predictions to CSV/JSON
3. REST API (Slice 5) - Update and test FastAPI server

Run this script to complete the pipeline.
"""

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import torchvision

sys.path.insert(0, str(Path(__file__).parent))

from src.dataset import load_cifar100, load_food101, create_dataloaders, get_val_transforms
from src.models import CustomResNet, CNNClassifier, Trainer


def get_classes_from_checkpoint(checkpoint_path):
    """Load classes list from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return checkpoint.get('classes', [])


def evaluate_model(checkpoint_path, data_dir, dataset_type='cifar100'):
    """
    Slice 3: Evaluate model on full validation set and generate metrics.
    """
    print("=" * 60)
    print("SLICE 3: Evaluation + Metrics")
    print("=" * 60)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    classes = checkpoint.get('classes', [])
    
    # Create model
    model = CustomResNet(num_classes=len(classes))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load validation data
    if dataset_type == 'cifar100':
        _, val_loader, _ = load_cifar100(
            data_dir=data_dir,
            batch_size=64,
            image_size=32,
            num_workers=0
        )
    elif dataset_type == 'food101':
        _, val_loader, _ = load_food101(
            data_dir=data_dir,
            batch_size=64,
            image_size=224,
            num_workers=0
        )
    
    # Collect predictions
    all_preds = []
    all_targets = []
    all_confidences = []
    
    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            confidences = torch.softmax(outputs, dim=1).max(dim=1)[0]
            
            all_preds.extend(predicted.tolist())
            all_targets.extend(targets.tolist())
            all_confidences.extend(confidences.tolist())
    
    # Calculate metrics
    accuracy = sum(p == t for p, t in zip(all_preds, all_targets)) / len(all_preds)
    
    # Generate classification report
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    report = classification_report(all_targets, all_preds, target_names=classes, output_dict=True)
    cm = confusion_matrix(all_targets, all_preds)
    
    # Save metrics
    output_dir = Path(checkpoint_path).parent / 'evaluation'
    output_dir.mkdir(exist_ok=True)
    
    # Save classification report
    import json
    with open(output_dir / 'classification_report.json', 'w') as f:
        json.dump(report, f, indent=4)
    
    # Save confusion matrix
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap='Blues')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix')
    plt.savefig(output_dir / 'confusion_matrix.png')
    plt.close()
    
    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Evaluation saved to: {output_dir}")
    
    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'output_dir': str(output_dir)
    }


def export_predictions(checkpoint_path, output_path, dataset_type='cifar100', data_dir='./data'):
    """
    Slice 4: Export predictions to CSV/JSON format.
    """
    print("=" * 60)
    print("SLICE 4: Export Predictions (CSV/JSON)")
    print("=" * 60)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    classes = checkpoint.get('classes', [])
    
    # Load validation data
    if dataset_type == 'cifar100':
        _, val_loader, _ = load_cifar100(
            data_dir=data_dir,
            batch_size=64,
            image_size=32,
            num_workers=0
        )
    elif dataset_type == 'food101':
        _, val_loader, _ = load_food101(
            data_dir=data_dir,
            batch_size=64,
            image_size=224,
            num_workers=0
        )
    
    # Create model
    model = CustomResNet(num_classes=len(classes))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    predictions = []
    
    with torch.no_grad():
        for idx, (inputs, targets) in enumerate(val_loader):
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            
            for i, (prob, target) in enumerate(zip(probs, targets)):
                pred_idx = prob.argmax().item()
                predictions.append({
                    'image_id': idx * len(inputs) + i,
                    'predicted_class': classes[pred_idx] if classes else str(pred_idx),
                    'predicted_index': pred_idx,
                    'true_class': classes[target.item()] if classes else str(target.item()),
                    'true_index': target.item(),
                    'confidence': prob[pred_idx].item(),
                    'top_5_predictions': [
                        {
                            'class': classes[i] if classes else str(i),
                            'confidence': float(prob[i])
                        }
                        for i in prob.topk(5).indices.tolist()
                    ]
                })
    
    # Export to CSV
    df = pd.DataFrame(predictions)
    df.to_csv(output_path.replace('.json', '.csv'), index=False)
    
    # Export to JSON
    import json
    with open(output_path, 'w') as f:
        json.dump(predictions, f, indent=4)
    
    print(f"Predictions exported to:")
    print(f"  - CSV: {output_path.replace('.json', '.csv')}")
    print(f"  - JSON: {output_path}")
    
    return predictions


def create_api_run_script(checkpoint_path, data_dir, dataset_type):
    """Create a script for running the API server."""
    
    api_script = f"""
#!/usr/bin/env python3
import os
os.environ['MODEL_PATH'] = '{checkpoint_path}'
os.environ['DATASET_TYPE'] = '{dataset_type}'
os.environ['DATA_DIR'] = '{data_dir}'

from server import app
import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
"""
    
    script_path = Path('run_api.py')
    script_path.write_text(api_script)
    script_path.chmod(0o755)
    
    print(f"API run script created: {script_path}")


def main():
    parser = argparse.ArgumentParser(description='Complete image classification pipeline')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='cifar100', choices=['cifar100', 'food101', 'custom'])
    parser.add_argument('--data-dir', type=str, default='./data')
    parser.add_argument('--output-dir', type=str, default='./outputs')
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Slice 3: Evaluate
    eval_results = evaluate_model(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        dataset_type=args.dataset
    )
    
    # Slice 4: Export predictions
    predictions = export_predictions(
        checkpoint_path=args.checkpoint,
        output_path=f"{args.output_dir}/predictions.json",
        dataset_type=args.dataset,
        data_dir=args.data_dir
    )
    
    # Create API run script
    create_api_run_script(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        dataset_type=args.dataset
    )
    
    print("\n" + "=" * 60)
    print("Pipeline Completed Successfully!")
    print("=" * 60)
    print(f"Evaluation: {eval_results['output_dir']}")
    print(f"Predictions: {args.output_dir}/predictions.json")
    print(f"Run API: python run_api.py")


if __name__ == '__main__':
    main()