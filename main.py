#!/usr/bin/env python3
"""
MNIST CNN Training Script

This script trains a CNN on the MNIST dataset.
Run with: python main.py
"""

import torch
import argparse
import os
from model import CNN
from train import MNISTTrainer

def parse_arguments():
    parser = argparse.ArgumentParser(description='Train CNN on MNIST')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='cnn', 
                       choices=['cnn', 'simple'], 
                       help='Model architecture to use')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for regularization')
    parser.add_argument('--dropout_rate', type=float, default=0.25,
                       help='Dropout rate')
    
    # System arguments
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of workers for data loading')
    
    # Output arguments
    parser.add_argument('--save_model', action='store_true',
                       help='Save the trained model')
    parser.add_argument('--plot_results', action='store_true', default=True,
                       help='Plot training results')
    parser.add_argument('--test_samples', action='store_true', default=True,
                       help='Show sample predictions')
    
    return parser.parse_args()

def setup_device(device_arg):
    """Setup computing device"""
    if device_arg == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_arg
    
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return device

def create_model(dropout_rate):
    """Create the specified model"""
    model = CNN(num_classes=10, dropout_rate=dropout_rate)    
    return model

def print_model_info(model):
    """Print model information"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {total_params * 4 / 1e6:.2f} MB")

def main():
    args = parse_arguments()
    
    print("="*60)
    print("MNIST CNN Training")
    print("="*60)
    
    # Setup device
    device = setup_device(args.device)
    
    # Create model
    model = create_model(args.model, args.dropout_rate)
    print_model_info(model)
    
    # Create trainer
    trainer = MNISTTrainer(model, device)
    
    # Load data
    print("\nLoading MNIST dataset...")
    trainer.load_data(
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Train model
    print("\nStarting training...")
    best_accuracy = trainer.train(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Save model
    if args.save_model:
        model_path = f'{args.model}_mnist_final.pth'
        torch.save(model.state_dict(), model_path)
        print(f"\nFinal model saved to: {model_path}")
    
    # Plot results
    if args.plot_results:
        print("\nGenerating training plots...")
        trainer.plot_training_history()
    
    # Test sample predictions
    if args.test_samples:
        print("\nGenerating sample predictions...")
        trainer.test_sample_predictions()
    
    # Final results
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    print(f"Model saved as: best_model.pth")
    
    return best_accuracy

def quick_train():
    """Quick training function for interactive use"""
    print("Quick MNIST CNN Training")
    print("-" * 30)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CNN(num_classes=10)
    trainer = MNISTTrainer(model, device)
    
    # Load data and train
    trainer.load_data(batch_size=128)
    best_acc = trainer.train(epochs=10, learning_rate=0.001)
    
    # Show results
    trainer.plot_training_history()
    trainer.test_sample_predictions()
    
    return trainer, best_acc

if __name__ == '__main__':
    # Check if running with arguments or interactively
    import sys
    if len(sys.argv) == 1:
        # No arguments provided, run quick training
        trainer, accuracy = quick_train()
    else:
        # Arguments provided, run full training
        accuracy = main()
    
    print(f"\nFinal accuracy: {accuracy:.2f}%")