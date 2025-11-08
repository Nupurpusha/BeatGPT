# model.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib

data = {
    'Mood': ['Happy', 'Tired', 'Stressed', 'Focused', 'Bored', 'Happy', 'Tired', 'Focused', 'Stressed', 'Bored'],
    'Subject': ['Math', 'Literature', 'Science', 'Coding', 'Art', 'Coding', 'Math', 'Science', 'Literature', 'Art'],
    'Genre': ['Upbeat', 'Lo-fi', 'Classical', 'Lo-fi', 'Jazz', 'Upbeat', 'Lo-fi', 'Instrumental', 'Classical', 'Jazz']
}

df = pd.DataFrame(data)

le_mood = LabelEncoder()
le_subject = LabelEncoder()
le_genre = LabelEncoder()

df['Mood_enc'] = le_mood.fit_transform(df['Mood'])
df['Subject_enc'] = le_subject.fit_transform(df['Subject'])
df['Genre_enc'] = le_genre.fit_transform(df['Genre'])

X = df[['Mood_enc', 'Subject_enc']]
y = df['Genre_enc']

model = DecisionTreeClassifier()
model.fit(X, y)

joblib.dump(model, 'model.pkl')
joblib.dump(le_mood, 'le_mood.pkl')
joblib.dump(le_subject, 'le_subject.pkl')
joblib.dump(le_genre, 'le_genre.pkl')

print("✅ Model and encoders saved successfully.")
