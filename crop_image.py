from PIL import Image
import os

# Path to your image
img_path = r'experiments\run_20251205_001610\analysis.png'

# Check if file exists
if not os.path.exists(img_path):
    print(f"Error: File not found at {img_path}")
    print("Current directory:", os.getcwd())
    exit()

# Load image
img = Image.open(img_path)
width, height = img.size
print(f"Image size: {width}x{height}")

# Create output directory
output_dir = 'cropped_plots'
os.makedirs(output_dir, exist_ok=True)

# Adjust these margins based on your image layout
# These are approximate - you may need to fine-tune
left_margin = 80
right_margin = 50
top_margin = 80
bottom_margin = 80
middle_gap_h = 100  # horizontal gap between plots
middle_gap_v = 100  # vertical gap between plots

# Calculate boundaries for 2x2 grid with margins
mid_x = width // 2
mid_y = height // 2

plots = {
    'prevention_rate': (
        left_margin, 
        top_margin, 
        mid_x - middle_gap_h//2, 
        mid_y - middle_gap_v//2
    ),
    'detection_scores': (
        mid_x + middle_gap_h//2, 
        top_margin, 
        width - right_margin, 
        mid_y - middle_gap_v//2
    ),
    'attack_outcomes': (
        left_margin, 
        mid_y + middle_gap_v//2, 
        mid_x - middle_gap_h//2, 
        height - bottom_margin
    ),
    'performance_effectiveness': (
        mid_x + middle_gap_h//2, 
        mid_y + middle_gap_v//2, 
        width - right_margin, 
        height - bottom_margin
    )
}

for name, coords in plots.items():
    cropped = img.crop(coords)
    output_path = os.path.join(output_dir, f'{name}.png')
    cropped.save(output_path, dpi=(300, 300))
    print(f"✓ Saved: {output_path}")

print(f"\n All plots saved to '{output_dir}' folder")

# Also save with more padding if needed
print("\n Creating versions with extra padding...")
for name, coords in plots.items():
    # Add 20 pixels padding on each side
    padded_coords = (
        max(0, coords[0] - 20),
        max(0, coords[1] - 20),
        min(width, coords[2] + 20),
        min(height, coords[3] + 20)
    )
    cropped = img.crop(padded_coords)
    output_path = os.path.join(output_dir, f'{name}_padded.png')
    cropped.save(output_path, dpi=(300, 300))
    print(f"✓ Saved: {output_path}")