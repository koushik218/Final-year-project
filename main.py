from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Global variable to hold our trained model
trained_model = None

# 1. Home Route
@app.route('/')
def index():
    return render_template('index.html')

# 2. Dataset Viewer Route
@app.route('/view')
def view():
    df = pd.read_csv('data.csv')
    dataset = df.head(100)
    return render_template('view.html', columns=dataset.columns.tolist(), rows=dataset.values.tolist())

# 3. Model Training Route
@app.route('/model', methods=['GET', 'POST'])
def model_training():
    global trained_model
    accuracy = None
    
    if request.method == 'POST':
        algorithm = request.form.get('algorithm')
        
        # Load and split data
        data = pd.read_csv('data.csv')
        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Select the chosen model
        if algorithm == "Logistic Regression":
            trained_model = LogisticRegression()
        elif algorithm == "Decision Tree":
            trained_model = DecisionTreeClassifier()
        elif algorithm == "Random Forest":
            trained_model = RandomForestClassifier()
            
        # Train model
        trained_model.fit(X_train, y_train)
        
        # Calculate accuracy
        predictions = trained_model.predict(X_test)
        accuracy = round(accuracy_score(y_test, predictions) * 100, 4)
        
    return render_template('model.html', accuracy=accuracy)

# 4. Prediction Route
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global trained_model
    prediction_result = None
    
    if request.method == 'POST':
        if trained_model is None:
            prediction_result = "⚠️ Please train a model under the 'Train Model' section first!"
        else:
            # Gather inputs from the form variables
            f1 = float(request.form.get('feature1'))
            f2 = float(request.form.get('feature2'))
            f3 = float(request.form.get('feature3'))
            f4 = float(request.form.get('feature4'))
            
            # Form an input array for calculation
            input_features = np.array([[f1, f2, f3, f4]])
            
            # Get the output prediction (0 or 1)
            prediction = trained_model.predict(input_features)[0]
            
            if prediction == 1:
                prediction_result = "🚨 This is a Fake Account!"
            else:
                prediction_result = "✅ This is a Real Account."
                
    return render_template('predict.html', prediction_result=prediction_result)

if __name__ == '__main__':
    app.run(debug=True)