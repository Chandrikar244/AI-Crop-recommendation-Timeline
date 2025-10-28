import pandas as pd

# Load the dataset
data = pd.read_csv('timeline.csv', sep=',', quotechar='"', engine='python', on_bad_lines='skip')

print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())

# Check for duplicate rows
duplicate_rows = data[data.duplicated()]
print(f"\nNumber of duplicate rows: {len(duplicate_rows)}")
if not duplicate_rows.empty:
    print("Duplicate rows:")
    print(duplicate_rows)

# Check for duplicates based on Crop and Stage
duplicate_crop_stage = data[data.duplicated(subset=['Crop', 'Stage'])]
print(f"\nNumber of duplicate Crop-Stage combinations: {len(duplicate_crop_stage)}")
if not duplicate_crop_stage.empty:
    print("Duplicate Crop-Stage combinations:")
    print(duplicate_crop_stage)

# Unique crops and stages
print(f"\nUnique Crops: {data['Crop'].nunique()}")
print(f"Unique Stages: {data['Stage'].nunique()}")

# Sample duplicates if any
if len(duplicate_crop_stage) > 0:
    print("\nSample duplicates:")
    for crop in duplicate_crop_stage['Crop'].unique():
        crop_dup = duplicate_crop_stage[duplicate_crop_stage['Crop'] == crop]
        print(f"Crop: {crop}")
        print(crop_dup[['Stage', 'Timeline', 'Key Actions']])
        print("---")
