import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

df = pd.read_csv('cust_satisfaction.csv')
df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].fillna(df['Arrival Delay in Minutes'].median())

le_dict = {}
cat_cols = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = (le, list(le.classes_))

df['satisfaction'] = df['satisfaction'].map({'neutral or dissatisfied': 0, 'satisfied': 1})
features = ['Gender', 'Customer Type', 'Type of Travel', 'Class', 'Age', 'Flight Distance', 
            'Inflight entertainment', 'Baggage handling', 'Cleanliness', 
            'Departure Delay in Minutes', 'Arrival Delay in Minutes']

model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
model.fit(df[features], df['satisfaction'])

dropdown_options = {}
for col in features:
    if col in le_dict: dropdown_options[col] = le_dict[col][1]
    else: dropdown_options[col] = sorted(df[col].unique().tolist())

with open('satisfaction_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'le_dict': le_dict, 'features': features, 'dropdown_options': dropdown_options}, f)
print("Model created!")