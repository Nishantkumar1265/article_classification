import pandas as pd
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load the dataset
df = pd.read_csv('bbc-textclassification.csv')     

# Preprocessing the text data
def preprocess_text(text):
    text = text.lower()
    text = ''.join([c for c in text if c.isalpha() or c.isspace()]) 
    return text

df['text'] = df['text'].apply(preprocess_text) 

# Feature extraction using TF-IDF
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
X = tfidf.fit_transform(df['text']).toarray()
y = df['category']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Logistic Regression model
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)

# Function to predict category of a new article
def predict_category(article, model, vectorizer):
    article = preprocess_text(article)
    article_tfidf = vectorizer.transform([article]).toarray()
    return model.predict(article_tfidf)[0]

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        article = request.form['article']
        category = predict_category(article, logistic_model, tfidf)
        return render_template('index.html', prediction=category, article=article)

if __name__ == '__main__':
    app.run(debug=True)
