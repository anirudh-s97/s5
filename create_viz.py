import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np

def parse_misclassification_data(folder_path):
    """
    Parse the misclassification data from the folder structure and file names.
    Returns a list of dictionaries with image info.
    """
    misclassified = []
    
    # Walk through the directory structure
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.png'):
                # Extract information from the file path
                rel_path = os.path.relpath(os.path.join(root, file), folder_path)
                path_parts = rel_path.split(os.sep)
                
                # Check if this follows the pattern we expect
                if len(path_parts) >= 2:
                    # The parent folder name might contain the true_pred info
                    parent_folder = path_parts[-2]  # Folder containing the image
                    
                    if parent_folder.startswith('true_') and '_pred_' in parent_folder:
                        # Extract true and predicted labels
                        try:
                            true_label = int(parent_folder.split('_')[1])
                            pred_label = int(parent_folder.split('_')[3])
                            
                            misclassified.append({
                                'path': os.path.join(root, file),
                                'true_label': true_label,
                                'predicted_label': pred_label,  # Fixed this key name
                                'filename': file
                            })
                        except (IndexError, ValueError):
                            # Skip if the format doesn't match
                            continue
    
    return misclassified

def create_misclassification_grid(misclassified_data, output_path=None):
    """
    Create a grid visualization of misclassified images.
    """
    n_images = len(misclassified_data)
    
    # Calculate grid size (aim for roughly square layout)
    n_cols = int(np.ceil(np.sqrt(n_images)))
    n_rows = int(np.ceil(n_images / n_cols))
    
    # Create the figure
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 15))
    
    # If we have only one image, make axes an array for consistent processing
    if n_images == 1:
        axes = np.array([axes])
    
    # Flatten the axes array for easy iteration
    axes_flat = axes.flatten()
    
    # Plot each image
    for i, (ax, data) in enumerate(zip(axes_flat, misclassified_data)):
        try:
            # Load and display the image
            img = mpimg.imread(data['path'])
            ax.imshow(img)
            
            # Set title with true and predicted labels
            title = f'True: {data["true_label"]}, Pred: {data["predicted_label"]}\n{data["filename"]}'
            ax.set_title(title, fontsize=8)
            
        except Exception as e:
            # If there's an error loading the image, display a message
            ax.text(0.5, 0.5, f"Error loading image:\n{str(e)}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'True: {data["true_label"]}, Pred: {data["predicted_label"]}\n{data["filename"]}', 
                        fontsize=8)
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Hide any unused subplots
    for i in range(len(misclassified_data), len(axes_flat)):
        axes_flat[i].set_visible(False)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save if output path is provided
    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        print(f"Grid visualization saved to: {output_path}")
    
    plt.show()

def main():
    # Get the folder path from user input
    folder_path = r"C:\Users\aniru\Downloads\Projects_and_Assignments_ASU\era_v4_session_4\misclassified"
    
    # Validate the path
    if not os.path.exists(folder_path):
        print(f"Error: The path '{folder_path}' does not exist.")
        return
    
    # Parse the misclassification data
    print("Parsing misclassification data...")
    misclassified_data = parse_misclassification_data(folder_path)
    
    if not misclassified_data:
        print("No misclassified images found in the specified folder structure.")
        print("Please ensure the folder follows the pattern: true_X_pred_Y/image.png")
        return
    
    print(f"Found {len(misclassified_data)} misclassified images.")
    
    # Ask for output path
    output_path = r"C:\Users\aniru\Downloads\Projects_and_Assignments_ASU\era_v4_session_4\grid_viz.png"
    if not output_path:
        output_path = None
    
    # Create the visualization
    print("Creating grid visualization...")
    create_misclassification_grid(misclassified_data, output_path)

if __name__ == "__main__":
    main()