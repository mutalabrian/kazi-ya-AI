#pip install numpy pandas matplotlib scikit-learn flask
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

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

df.to_csv('customer_purchase_data.csv', index=False)
print(df.head(10))

# K-Means Clustering
features = ['purchases_electronics', 'purchases_clothing', 
            'purchases_groceries', 'purchases_books', 'purchases_sports']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

print("\nCluster distribution:")
print(df['cluster'].value_counts())
print("\nCluster centers (scaled):")
print(kmeans.cluster_centers_)

# Cluster Visualization
plt.figure(figsize=(10, 6))
colors = ['red', 'blue', 'green']
for cluster in range(3):
    cluster_data = df[df['cluster'] == cluster]
    plt.scatter(cluster_data['purchases_electronics'], 
                cluster_data['purchases_groceries'],
                c=colors[cluster], label=f'Cluster {cluster}', alpha=0.6)

plt.xlabel('Electronics Purchases')
plt.ylabel('Groceries Purchases')
plt.title('Customer Segments (K-Means Clustering)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('customer_clusters.png')
plt.show()

# Classification Models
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

print("\nClassification Results:")
print(f"KNN Accuracy: {accuracy_knn:.2f}")
print(f"Naive Bayes Accuracy: {accuracy_nb:.2f}")

# OOP Recommendation Engine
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
        print("\nRecommendation engine trained successfully")
    
    def recommend(self, customer_data):
        prediction = self.knn_model.predict([customer_data])
        return prediction[0]
    
    def evaluate(self, data):
        X = data[self.feature_cols]
        y = data['preferred_category']
        predictions = self.knn_model.predict(X)
        accuracy = accuracy_score(y, predictions)
        return accuracy

engine = RecommendationEngine()
engine.fit(df)
sample_customer = [35, 30000, 5, 10, 20, 2, 3]
recommendation = engine.recommend(sample_customer)
print(f"Recommended category for sample customer: {recommendation}")

# User Input Function
def get_top_3_recommendations(engine):
    print("\n=== Customer Recommendation System ===")
    print("Enter customer details to get top 3 product recommendations")
    
    age = int(input("Enter age: "))
    total_spend = float(input("Enter total spend (KSh): "))
    electronics = int(input("Enter electronics purchases count: "))
    clothing = int(input("Enter clothing purchases count: "))
    groceries = int(input("Enter groceries purchases count: "))
    books = int(input("Enter books purchases count: "))
    sports = int(input("Enter sports purchases count: "))
    
    customer_features = [age, total_spend, electronics, clothing, groceries, books, sports]
    
    categories = ['electronics', 'clothing', 'groceries', 'books', 'sports']
    probabilities = engine.knn_model.predict_proba([customer_features])[0]
    
    top_3_indices = probabilities.argsort()[-3:][::-1]
    top_3_recommendations = [(categories[i], probabilities[i]) for i in top_3_indices]
    
    print("\nTop 3 Recommended Categories:")
    for i, (category, prob) in enumerate(top_3_recommendations, 1):
        print(f"{i}. {category} (confidence: {prob:.2%})")
    
    return top_3_recommendations

# Visualisation Dashboard
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

ax1 = axes[0, 0]
cluster_counts = df['cluster'].value_counts().sort_index()
ax1.bar(cluster_counts.index, cluster_counts.values, color=['red', 'blue', 'green'])
ax1.set_xlabel('Cluster')
ax1.set_ylabel('Number of Customers')
ax1.set_title('Customer Segments Distribution')
ax1.set_xticks([0, 1, 2])

ax2 = axes[0, 1]
avg_spend = df.groupby('preferred_category')['total_spend'].mean().sort_values()
ax2.barh(avg_spend.index, avg_spend.values, color='purple')
ax2.set_xlabel('Average Total Spend (KSh)')
ax2.set_ylabel('Preferred Category')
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
plt.savefig('dashboard.png')
plt.show()

# Run the user input function
get_top_3_recommendations(engine)