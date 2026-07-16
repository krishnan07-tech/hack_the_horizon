import torch
import torch.nn as nn
from flask import Flask, request, render_template, jsonify
from nltk.tokenize import word_tokenize
import nltk

nltk.download("punkt")

# Load word2idx
word2idx = torch.load("word2idx.pth")
vocab_size = len(word2idx) + 1

# Define LSTM Model
class LSTMTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        return self.fc(hidden.squeeze(0))

# Define GRU Model
class GRUTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        _, hidden = self.gru(embedded)
        return self.fc(hidden.squeeze(0))

# Label Mapping
label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

# Function to load model dynamically
def load_model(model_name):
    if model_name == "gru":
        model = GRUTextClassifier(vocab_size)
        model.load_state_dict(torch.load("gru_text_classification.pth", map_location=torch.device('cpu')))
    else:
        model = LSTMTextClassifier(vocab_size)
        model.load_state_dict(torch.load("lstm_text_classification.pth", map_location=torch.device('cpu')))
    model.eval()
    return model

# Flask App
app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get("text", "")
    model_name = data.get("model", "lstm")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    model = load_model(model_name)
    tokens = word_tokenize(text)
    indices = [word2idx.get(token, 0) for token in tokens]
    input_tensor = torch.tensor([indices], dtype=torch.long)

    with torch.no_grad():
        output = model(input_tensor)

    predicted_label = torch.argmax(output, dim=1).item()
    return jsonify({"prediction": label_map[predicted_label]})

if __name__ == '__main__':
    app.run(debug=True)
