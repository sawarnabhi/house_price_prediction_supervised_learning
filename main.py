from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')
pipeline = joblib.load('pipeline.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction_text = None
    if request.method == 'POST':
        try:
            input_data = {
                'longitude': float(request.form['longitude']),
                'latitude': float(request.form['latitude']),
                'housing_median_age': float(request.form['housing_median_age']),
                'total_rooms': float(request.form['total_rooms']),
                'total_bedrooms': float(request.form['total_bedrooms']),
                'population': float(request.form['population']),
                'households': float(request.form['households']),
                'median_income': float(request.form['median_income']),
                'ocean_proximity': request.form['ocean_proximity']
            }
            input_df = pd.DataFrame([input_data])
            transformed_data = pipeline.transform(input_df)
            prediction = model.predict(transformed_data)[0]
            prediction_text = f"${prediction:,.2f}"
            
        except ValueError:
            prediction_text = "Error: Please enter valid numerical values for all fields."

    return render_template('index.html', prediction = prediction_text)

if __name__ == '__main__':
    app.run(debug=True)