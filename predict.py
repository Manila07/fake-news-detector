import joblib
import sys

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_news(text):
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    return "FAKE NEWS" if prediction == 1 else "REAL NEWS"

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py 'news text here'")
        sys.exit(1)

    text = sys.argv[1]
    print(predict_news(text))
