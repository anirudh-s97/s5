import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, num_classes=10, dropout_rate=0.05):
        super(CNN, self).__init__()
        
        # Block 1: 4 kernels (1 -> 4 channels)
        self.conv1_1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.conv1_3 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.conv1_4 = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        
        # Block 2: 6 kernels (4 -> 6 channels)
        self.conv2_1 = nn.Conv2d(4, 6, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(6, 6, kernel_size=3, padding=1)
        self.conv2_3 = nn.Conv2d(6, 6, kernel_size=3, padding=1)
        self.conv2_4 = nn.Conv2d(6, 6, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(6)
        
        # Block 3: 8 kernels (6 -> 8 channels)
        self.conv3_1 = nn.Conv2d(6, 8, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.conv3_3 = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.conv3_4 = nn.Conv2d(8, 8, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(8)
        
        # Block 4: 10 kernels (8 -> 10 channels)
        self.conv4_1 = nn.Conv2d(8, 10, kernel_size=3, padding=1)
        self.conv4_2 = nn.Conv2d(10, 10, kernel_size=3, padding=1)
        self.conv4_3 = nn.Conv2d(10, 10, kernel_size=3, padding=1)
        self.conv4_4 = nn.Conv2d(10, 10, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(10)
        
        # Block 5: 12 kernels (10 -> 12 channels)
        # First 2 layers: normal (with ReLU at end)
        self.conv5_1 = nn.Conv2d(10, 12, kernel_size=3, padding=1)
        self.conv5_2 = nn.Conv2d(12, 12, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(12)  # BatchNorm for first 2 layers
        # Last 2 layers: no ReLU, BatchNorm, or Dropout
        self.conv5_3 = nn.Conv2d(12, 16, kernel_size=3, padding=1)
        self.conv5_4 = nn.Conv2d(16, 20, kernel_size=3, padding=1)
        self.conv5_5 = nn.Conv2d(20, 24, kernel_size=3, padding=0)
        
        # Max pooling and dropout
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Calculate feature map size after convolutions and pooling
        # MNIST: 28x28 -> after 3 maxpool operations (blocks 2,3,4): 28->14->7->3
        # Final feature map: 3x3x12 = 108
        self.fc1 = nn.Linear(24 * 1 * 1, 12)
        self.fc2 = nn.Linear(12, num_classes)
    
    def forward(self, x):
        # Block 1: 4 kernels - No maxpool
        x = F.relu(self.conv1_1(x))
        x = F.relu(self.conv1_2(x))
        x = F.relu(self.conv1_3(x))
        x = F.relu(self.conv1_4(x))
        x = self.bn1(x)  # BatchNorm at end of block
        x = self.dropout(x)
        # x shape: [batch, 4, 28, 28]
        
        # Block 2: 6 kernels - With maxpool
        x = F.relu(self.conv2_1(x))
        x = F.relu(self.conv2_2(x))
        x = F.relu(self.conv2_3(x))
        x = F.relu(self.conv2_4(x))
        x = self.bn2(x)  # BatchNorm at end of block
        x = self.dropout(x)
        x = self.pool(x)  # MaxPool after block 2
        # x shape: [batch, 6, 14, 14]
        
        # Block 3: 8 kernels - With maxpool
        x = F.relu(self.conv3_1(x))
        x = F.relu(self.conv3_2(x))
        x = F.relu(self.conv3_3(x))
        x = F.relu(self.conv3_4(x))
        x = self.bn3(x)  # BatchNorm at end of block
        x = self.dropout(x)
        x = self.pool(x)  # MaxPool after block 3
        # x shape: [batch, 8, 7, 7]
        
        # Block 4: 10 kernels - With maxpool
        x = F.relu(self.conv4_1(x))
        x = F.relu(self.conv4_2(x))
        x = F.relu(self.conv4_3(x))
        x = F.relu(self.conv4_4(x))
        x = self.bn4(x)  # BatchNorm at end of block
        x = self.dropout(x)
        x = self.pool(x)  # MaxPool after block 4
        # x shape: [batch, 10, 3, 3]
        
        # Block 5: 12 kernels - No maxpool
        # First 2 layers: with ReLU
        x = F.relu(self.conv5_1(x))
        x = F.relu(self.conv5_2(x))
        x = self.bn5(x)
        x = self.dropout(x)
        # Last 2 layers: no ReLU, BatchNorm, or Dropout
        x = self.conv5_3(x)
        x = self.conv5_4(x)
        x = self.conv5_5(x)
        # x shape: [batch, 12, 3, 3]
        
        # Flatten for fully connected layers
        x = x.view(-1, 24 * 1 * 1)
        
        # Fully connected layers
        x = self.fc1(x)
        x = self.fc2(x)

        x = F.log_softmax(x)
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

def get_model_summary(model, input_size=(1, 1, 28, 28)):
    """Get a detailed summary of the model architecture"""
    print(f"\n{'='*60}")
    print(f"Model Architecture: {model.__class__.__name__}")
    print(f"Input Size: {input_size}")
    print(f"{'='*60}")
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    
    # Print layer details
    print(f"\n{'Layer':<25} {'Type':<15} {'Parameters':<15}")
    print("-" * 55)
    
    total_layer_params = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Only leaf modules
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                layer_type = module.__class__.__name__
                print(f"{name:<25} {layer_type:<15} {params:,}")
                total_layer_params += params
    
    print("-" * 55)
    print(f"{'Total':<25} {'':<15} {total_layer_params:,}")
    
    return model

# Example usage
if __name__ == "__main__":
    # Test the modified CNN model for MNIST
    print("Testing CNN model for MNIST dataset:")
    cnn_model = CNN(num_classes=10)
    get_model_summary(cnn_model)
    
    # Test forward pass with MNIST-like input
    print("\n" + "="*60)
    print("Testing forward pass:")
    dummy_input = torch.randn(1, 1, 28, 28)  # MNIST format: 1 channel, 28x28
    print("Shape of dummy input:", dummy_input.shape)
    
    cnn_output = cnn_model(dummy_input)
    print(f"CNN output shape: {cnn_output.shape}")
    print("Forward pass successful!")
    
    # Print architecture summary
    print(f"\n{'='*60}")
    print("MNIST CNN Architecture Summary:")
    print(f"{'='*60}")
    print("Block 1 (4 kernels):  28×28 → 28×28 (no pooling)")
    print("Block 2 (6 kernels):  28×28 → 14×14 (with pooling)")
    print("Block 3 (8 kernels):  14×14 → 7×7  (with pooling)")
    print("Block 4 (10 kernels): 7×7   → 3×3  (with pooling)")
    print("Block 5 (12 kernels): 3×3   → 3×3  (no pooling)")
    print("FC layers: 108 → 72 → 18 → 10")
    print("\nSpecial features:")
    print("- Each block has 4 conv layers with ReLU")
    print("- BatchNorm + Dropout applied at END of each block")
    print("- MaxPool applied after blocks 2, 3, and 4")
    print("- Block 5: BatchNorm+Dropout after first 2 layers only")