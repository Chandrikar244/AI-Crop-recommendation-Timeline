import pandas as pd
import csv
import joblib
from sklearn.preprocessing import LabelEncoder
import re
import datetime

# Load the dataset with custom parsing to handle commas in timeline
data = []
with open('timeline.csv', 'r', newline='', encoding='utf-8') as f:
    reader = csv.reader(f, quotechar='"', delimiter=',')
    for row in reader:
        if len(row) >= 4:
            crop = row[0]
            stage = row[1]
            if len(row) == 4:
                timeline = row[2]
                actions = row[3]
            else:
                timeline = ','.join(row[2:-1])
                actions = row[-1]
            data.append([crop, stage, timeline, actions])
data = pd.DataFrame(data, columns=['Crop', 'Stage', 'Timeline', 'Key Actions'])

# Load the trained ML model and encoders
model = joblib.load('crop_timeline_model.pkl')
le_crop = joblib.load('le_crop.pkl')
le_stage = joblib.load('le_stage.pkl')

# Function to extract start month from timeline
def extract_start_month(timeline):
    parts = timeline.replace('–', '-').split('-')
    month_str = parts[0].strip().lower()
    month_map = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4, 'may': 5, 'june': 6,
        'july': 7, 'august': 8, 'september': 9, 'october': 10, 'november': 11, 'december': 12
    }
    for key, val in month_map.items():
        if key in month_str:
            return val
    return 0  # unknown

# Function to get full timeline string
def get_timeline(stage_data):
    if not stage_data.empty:
        return stage_data['Timeline'].values[0]
    return "Not available"

# Function to get full watering info including actions
def get_watering_info(stage_data):
    if not stage_data.empty:
        timeline = stage_data['Timeline'].values[0]
        actions = stage_data['Key Actions'].values[0]
        return f"{timeline} - {actions}"
    return "Not available"

# Function to extract months from timeline for ML prediction
def extract_months(timeline):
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

# Function to parse timeline to start month and day
def parse_timeline_to_start(timeline):
    if not timeline or timeline == "Not available":
        return None
    timeline = timeline.lower().replace('–', '-').replace(' to ', '-')
    months = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december']
    for i, m in enumerate(months):
        if m in timeline:
            month = i+1
            if 'mid' in timeline:
                day = 15
            elif 'early' in timeline:
                day = 1
            elif 'late' in timeline:
                day = 25
            else:
                day = 1
            return month, day
    return None

# Function to parse fertilizer schedule to list of days after sowing
def parse_fertilizer_schedule(timeline):
    days = []
    # Find all ( ... days ... )
    matches = re.findall(r'\(.*?(\d+)[–-](\d+).*?days.*?\)', timeline)
    for match in matches:
        d1 = int(match[0])
        d2 = int(match[1])
        days.append((d1 + d2) // 2)
    # Also check for 'at transplanting' or 'at sowing'
    if 'at transplanting' in timeline.lower() or 'at sowing' in timeline.lower():
        days.insert(0, 0)
    return days

# Main function
if __name__ == "__main__":
    crop = input("Enter crop name: ").strip().title()  # Capitalize first letter for matching
    crop_data = data[data['Crop'].str.title() == crop]
    if crop_data.empty:
        print(f"No data found for crop: {crop}")
        exit()



    # Find crop period from Heavy Rain Precautions
    heavy_rain = crop_data[crop_data['Stage'] == 'Heavy Rain Precautions']
    if not heavy_rain.empty:
        crop_period = heavy_rain['Timeline'].values[0]
    else:
        crop_period = "Not available"

    # Find ploughing start
    land_prep = crop_data[crop_data['Stage'] == 'Land Preparation']
    ploughing = get_timeline(land_prep)

    # Find sowing/planting
    sowing = crop_data[crop_data['Stage'].str.contains('Sowing|Transplanting|Planting', case=False)]
    sowing_timeline = get_timeline(sowing)

    # Find harvesting
    harvest = crop_data[crop_data['Stage'] == 'Harvesting']
    harvest_timeline = get_timeline(harvest)

    # Find watering
    watering = crop_data[crop_data['Stage'] == 'Watering']
    watering_info = get_watering_info(watering)

    # Output
    print(f"For {crop}:")
    print(f"- Crop period: {crop_period}")
    print(f"- When to start ploughing: {ploughing}")
    print(f"- When to sow/plant: {sowing_timeline}")
    print(f"- When to harvest: {harvest_timeline}")
    print(f"- Watering: {watering_info}")
