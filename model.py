import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, num_classes=10, dropout_rate=0.05):
        super(CNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding="valid")
        self.bn1 = nn.BatchNorm2d(8)
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(8, 12, kernel_size=3, padding="valid")
        self.bn2 = nn.BatchNorm2d(12)
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(12, 16, kernel_size=3, padding="valid")
        self.bn3 = nn.BatchNorm2d(16)
        
        # Max pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Fully connected layers
        # After 3 pooling operations: 28x28 -> 14x14 -> 7x7 -> 3x3 (with padding considerations)
        self.fc1 = nn.Linear(16* 3 * 3, 72)
        self.fc2 = nn.Linear(72, 18)
        self.fc3 = nn.Linear(18, num_classes)
    
    def forward(self, x):
        # First conv block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout(x)
        
        # Second conv block
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        
        # Third conv block
        x = self.bn3(self.conv3(x))
        
        # Flatten for fully connected layers
        x = x.view(-1, 16 * 3 * 3)
        
        # Fully connected layers with dropout
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.fc3(x)
        
        return x

def count_parameters(model):
    """Count the number of parameters in a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print(f"Model size (approx): {total_params * 4 / 1e6:.2f} MB")
    
    return total_params, trainable_params

def get_model_summary(model, input_size=(1, 3, 28, 28)):
    """Get a detailed summary of the model architecture"""
    print(f"\n{'='*50}")
    print(f"Model Architecture: {model.__class__.__name__}")
    print(f"{'='*50}")
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    
    # Print layer details
    print(f"\n{'Layer':<20} {'Output Shape':<15} {'Parameters':<15}")
    print("-" * 50)
    
    total_layer_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                print(f"{name:<20} {'':<15} {params:,}")
                total_layer_params += params
    
    print("-" * 50)
    print(f"{'Total':<20} {'':<15} {total_layer_params:,}")
    
    return model

# Example usage
if __name__ == "__main__":
    # Test the models
    print("Testing CNN model:")
    cnn_model = CNN()
    get_model_summary(cnn_model)
    
    # Test forward pass
    print("\n" + "="*60)
    print("Testing forward pass:")
    dummy_input = torch.randn(1, 1, 28, 28)
    print("shape of dummy input", dummy_input.shape)
    cnn_output = cnn_model(dummy_input)
    
    print(f"CNN output shape: {cnn_output.shape}")
    print("Forward pass successful!")