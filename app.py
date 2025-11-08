from flask import Flask, request, render_template, jsonify
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')
le_mood = joblib.load('le_mood.pkl')
le_subject = joblib.load('le_subject.pkl')
le_genre = joblib.load('le_genre.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    mood = data.get('mood')
    subject = data.get('subject')

    try:
        mood_enc = le_mood.transform([mood])[0]
        subject_enc = le_subject.transform([subject])[0]
        pred = model.predict([[mood_enc, subject_enc]])[0]
        genre = le_genre.inverse_transform([pred])[0]
        return jsonify({"playlist": genre})
    except:
        return jsonify({"error": "Invalid input"}), 400


if __name__ == "__main__":
    app.run(debug=True)
