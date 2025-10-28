import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load the dataset
try:
    data = pd.read_csv('timeline.csv', sep=',', quotechar='"', engine='python', on_bad_lines='skip')
except pd.errors.ParserError as e:
    print(f"ParserError: {e}")
    # Read lines and find problematic ones
    with open('timeline.csv', 'r') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.count(',') > 3:
            print(f"Line {i+1} has {line.count(',')} commas: {line.strip()}")
    raise

# Display basic info
print("Dataset shape:", data.shape)
print("Columns:", data.columns.tolist())
print("Sample data:")
print(data.head())

# Preprocess data
# Encode Crop
le_crop = LabelEncoder()
data['Crop_encoded'] = le_crop.fit_transform(data['Crop'])

# For Timeline, extract start and end months (simplified)
def extract_months(timeline):
    # Simple extraction: assume format like "May–early June"
    parts = timeline.replace('–', '-').split('-')
    months = []
    for part in parts:
        part = part.strip().lower()
        if 'may' in part:
            months.append(5)
        elif 'june' in part:
            months.append(6)
        elif 'july' in part:
            months.append(7)
        elif 'august' in part:
            months.append(8)
        elif 'september' in part:
            months.append(9)
        elif 'october' in part:
            months.append(10)
        elif 'november' in part:
            months.append(11)
        elif 'december' in part:
            months.append(12)
        elif 'january' in part:
            months.append(1)
        elif 'february' in part:
            months.append(2)
        elif 'march' in part:
            months.append(3)
        elif 'april' in part:
            months.append(4)
        else:
            months.append(0)  # unknown
    if len(months) == 1:
        months.append(months[0])  # if single month
    return months[0], months[1] if len(months) > 1 else months[0]

data['Start_Month'], data['End_Month'] = zip(*data['Timeline'].apply(extract_months))

# Features: Crop_encoded, Start_Month, End_Month
X = data[['Crop_encoded', 'Start_Month', 'End_Month']]

# Target: Stage
le_stage = LabelEncoder()
y = le_stage.fit_transform(data['Stage'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred, labels=le_stage.transform(le_stage.classes_), target_names=le_stage.classes_))

# Save model and encoders
joblib.dump(model, 'crop_timeline_model.pkl')
joblib.dump(le_crop, 'le_crop.pkl')
joblib.dump(le_stage, 'le_stage.pkl')

print("Model saved as crop_timeline_model.pkl")
