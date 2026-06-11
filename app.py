#pip install flask
#python app.py
from flask import Flask, render_template_string, request, jsonify
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import os

app = Flask(__name__)

# Generate or load dataset
np.random.seed(42)

n_customers = 100

age = np.random.randint(18, 71, n_customers)
gender = np.random.choice(['M', 'F'], n_customers)

electronics = np.random.poisson(5, n_customers)
clothing = np.random.poisson(8, n_customers)
groceries = np.random.poisson(15, n_customers)
books = np.random.poisson(3, n_customers)
sports = np.random.poisson(4, n_customers)

temp_df = pd.DataFrame({
    'electronics': electronics,
    'clothing': clothing,
    'groceries': groceries,
    'books': books,
    'sports': sports
})

preferred_category = temp_df.idxmax(axis=1)

for i in range(n_customers):
    if age[i] < 30:
        if np.random.random() > 0.6:
            preferred_category[i] = np.random.choice(['electronics', 'sports'])
    elif age[i] > 50:
        if np.random.random() > 0.6:
            preferred_category[i] = np.random.choice(['books', 'groceries'])
    
    if preferred_category[i] == 'electronics':
        electronics[i] += np.random.randint(5, 15)
    elif preferred_category[i] == 'clothing':
        clothing[i] += np.random.randint(5, 20)
    elif preferred_category[i] == 'groceries':
        groceries[i] += np.random.randint(10, 25)
    elif preferred_category[i] == 'books':
        books[i] += np.random.randint(3, 12)
    elif preferred_category[i] == 'sports':
        sports[i] += np.random.randint(2, 10)

total_spend = (electronics * 1500 + clothing * 800 + groceries * 300 + 
               books * 600 + sports * 1200) + np.random.randint(-5000, 5000, n_customers)
total_spend = np.abs(total_spend)

df = pd.DataFrame({
    'customer_id': range(1, n_customers + 1),
    'age': age,
    'gender': gender,
    'total_spend': total_spend,
    'purchases_electronics': electronics,
    'purchases_clothing': clothing,
    'purchases_groceries': groceries,
    'purchases_books': books,
    'purchases_sports': sports,
    'preferred_category': preferred_category
})

# Clustering
features = ['purchases_electronics', 'purchases_clothing', 
            'purchases_groceries', 'purchases_books', 'purchases_sports']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Classification
feature_cols = ['age', 'total_spend', 'purchases_electronics', 'purchases_clothing', 
                'purchases_groceries', 'purchases_books', 'purchases_sports']
X_class = df[feature_cols]
y_class = df['preferred_category']
X_train, X_test, y_train, y_test = train_test_split(X_class, y_class, test_size=0.3, random_state=42)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
accuracy_knn = accuracy_score(y_test, y_pred_knn)

nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
accuracy_nb = accuracy_score(y_test, y_pred_nb)

# Recommendation Engine Class
class RecommendationEngine:
    def __init__(self):
        self.knn_model = None
        self.feature_cols = ['age', 'total_spend', 'purchases_electronics', 'purchases_clothing', 
                             'purchases_groceries', 'purchases_books', 'purchases_sports']
    
    def fit(self, data):
        X = data[self.feature_cols]
        y = data['preferred_category']
        self.knn_model = KNeighborsClassifier(n_neighbors=5)
        self.knn_model.fit(X, y)
    
    def recommend(self, customer_data):
        prediction = self.knn_model.predict([customer_data])
        return prediction[0]
    
    def get_top_3(self, customer_data):
        categories = ['electronics', 'clothing', 'groceries', 'books', 'sports']
        probabilities = self.knn_model.predict_proba([customer_data])[0]
        top_3_indices = probabilities.argsort()[-3:][::-1]
        return [(categories[i], probabilities[i]) for i in top_3_indices]

engine = RecommendationEngine()
engine.fit(df)

# Generate dashboard plot as base64 image
def get_dashboard_image():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    ax1 = axes[0, 0]
    cluster_counts = df['cluster'].value_counts().sort_index()
    ax1.bar(cluster_counts.index, cluster_counts.values, color=['red', 'blue', 'green'])
    ax1.set_xlabel('Cluster')
    ax1.set_ylabel('Number of Customers')
    ax1.set_title('Customer Segments Distribution')
    
    ax2 = axes[0, 1]
    avg_spend = df.groupby('preferred_category')['total_spend'].mean().sort_values()
    ax2.barh(avg_spend.index, avg_spend.values, color='purple')
    ax2.set_xlabel('Average Total Spend (KSh)')
    ax2.set_title('Average Spend by Preferred Category')
    
    ax3 = axes[1, 0]
    for cluster in range(3):
        cluster_data = df[df['cluster'] == cluster]
        ax3.hist(cluster_data['age'], bins=10, alpha=0.5, label=f'Cluster {cluster}')
    ax3.set_xlabel('Age')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Age Distribution by Customer Segment')
    ax3.legend()
    
    ax4 = axes[1, 1]
    models = ['KNN', 'Naive Bayes']
    accuracies = [accuracy_knn, accuracy_nb]
    ax4.bar(models, accuracies, color=['orange', 'green'])
    ax4.set_ylabel('Accuracy')
    ax4.set_title('Model Accuracy Comparison')
    ax4.set_ylim(0, 1.1)
    for i, acc in enumerate(accuracies):
        ax4.text(i, acc + 0.02, f'{acc:.2%}', ha='center')
    
    plt.tight_layout()
    
    img = BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plt.close()
    return base64.b64encode(img.getvalue()).decode()

# HTML Template
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Customer Purchase Recommendation System</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        h1 {
            color: #333;
            text-align: center;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .dashboard {
            text-align: center;
            margin-bottom: 30px;
        }
        .dashboard img {
            max-width: 100%;
            border: 1px solid #ddd;
            border-radius: 5px;
        }
        .form-section {
            background: #f9f9f9;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: inline-block;
            width: 200px;
            font-weight: bold;
        }
        input {
            padding: 8px;
            width: 200px;
            border: 1px solid #ddd;
            border-radius: 4px;
        }
        button {
            background-color: #007bff;
            color: white;
            padding: 10px 20px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            margin-left: 200px;
        }
        button:hover {
            background-color: #0056b3;
        }
        .results {
            background: #e8f4e8;
            padding: 15px;
            border-radius: 5px;
            margin-top: 20px;
        }
        .recommendation {
            font-size: 18px;
            padding: 10px;
            margin: 5px 0;
            background: white;
            border-left: 4px solid #007bff;
        }
        .accuracy {
            background: #fff3cd;
            padding: 10px;
            border-radius: 5px;
            margin-bottom: 20px;
        }
        hr {
            margin: 20px 0;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Customer Purchase Recommendation System</h1>
        
        <div class="accuracy">
            <h3>Model Performance</h3>
            <p>KNN Accuracy: <strong>{{ accuracy_knn * 100 }}%</strong></p>
            <p>Naive Bayes Accuracy: <strong>{{ accuracy_nb * 100 }}%</strong></p>
        </div>
        
        <div class="dashboard">
            <h3>Analytics Dashboard</h3>
            <img src="data:image/png;base64,{{ dashboard_image }}" alt="Dashboard">
        </div>
        
        <div class="form-section">
            <h3>Get Product Recommendations</h3>
            <form method="POST" action="/recommend">
                <div class="form-group">
                    <label>Age:</label>
                    <input type="number" name="age" required>
                </div>
                <div class="form-group">
                    <label>Total Spend (KSh):</label>
                    <input type="number" name="total_spend" required>
                </div>
                <div class="form-group">
                    <label>Electronics Purchases:</label>
                    <input type="number" name="electronics" value="0" required>
                </div>
                <div class="form-group">
                    <label>Clothing Purchases:</label>
                    <input type="number" name="clothing" value="0" required>
                </div>
                <div class="form-group">
                    <label>Groceries Purchases:</label>
                    <input type="number" name="groceries" value="0" required>
                </div>
                <div class="form-group">
                    <label>Books Purchases:</label>
                    <input type="number" name="books" value="0" required>
                </div>
                <div class="form-group">
                    <label>Sports Purchases:</label>
                    <input type="number" name="sports" value="0" required>
                </div>
                <button type="submit">Get Recommendations</button>
            </form>
        </div>
        
        {% if recommendations %}
        <div class="results">
            <h3>Top 3 Recommended Categories</h3>
            {% for category, prob in recommendations %}
            <div class="recommendation">
                <strong>{{ loop.index }}. {{ category|capitalize }}</strong> - Confidence: {{ "%.2f"|format(prob * 100) }}%
            </div>
            {% endfor %}
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/')
def index():
    dashboard_image = get_dashboard_image()
    return render_template_string(HTML_TEMPLATE, 
                                  dashboard_image=dashboard_image,
                                  accuracy_knn=accuracy_knn,
                                  accuracy_nb=accuracy_nb,
                                  recommendations=None)

@app.route('/recommend', methods=['POST'])
def recommend():
    age = int(request.form['age'])
    total_spend = float(request.form['total_spend'])
    electronics = int(request.form['electronics'])
    clothing = int(request.form['clothing'])
    groceries = int(request.form['groceries'])
    books = int(request.form['books'])
    sports = int(request.form['sports'])
    
    customer_features = [age, total_spend, electronics, clothing, groceries, books, sports]
    top_3 = engine.get_top_3(customer_features)
    
    dashboard_image = get_dashboard_image()
    return render_template_string(HTML_TEMPLATE,
                                  dashboard_image=dashboard_image,
                                  accuracy_knn=accuracy_knn,
                                  accuracy_nb=accuracy_nb,
                                  recommendations=top_3)

if __name__ == '__main__':
    print("Starting web server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    app.run(debug=True)