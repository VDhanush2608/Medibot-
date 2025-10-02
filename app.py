from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import torch
import torch.nn as nn
import json
import nltk
from nltk.stem.porter import PorterStemmer
from keras.models import load_model
import cv2
import os
import googlemaps  # Google Maps API
import requests  # For interacting with external NLP API
from dotenv import load_dotenv
import os


app = Flask(__name__)

# Load Decision Tree model and label encoder
with open('model\Medi Bot.pkl', 'rb') as f:
    dtc_model, dtc_le = pickle.load(f)

# Load Neural Network model
class NeuralNet(nn.Module):
    def _init_(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self)._init_()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        out = self.l2(out)
        out = self.relu(out)
        out = self.l3(out)
        return out

def load_nn_model(path):
    checkpoint = torch.load(path)
    model = NeuralNet(checkpoint['input_size'], checkpoint['hidden_size'], checkpoint['output_size'])
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model, checkpoint['all_words'], checkpoint['tags']

# nn_model, nn_all_words, nn_tags = load_nn_model('model_nn.pth')

# Load intents and initialize NLP components
with open('templates/intents.json') as f:
    intents = json.load(f)

stemmer = PorterStemmer()
all_words = []
tags = []
xy = []

for intent in intents['intents']:
    tag = intent['tag']
    tags.append(tag)
    for pattern in intent['patterns']:
        w = nltk.word_tokenize(pattern)
        all_words.extend(w)
        xy.append((w, tag))

ignore_words = ['?', '.', '!']
all_words = [stemmer.stem(w.lower()) for w in all_words if w not in ignore_words]
all_words = sorted(set(all_words))
tags = sorted(set(tags))

def bag_of_words(tokenized_sentence, words):
    sentence_words = [stemmer.stem(word.lower()) for word in tokenized_sentence]
    bag = np.zeros(len(words), dtype=np.float32)
    for idx, w in enumerate(words):
        if w in sentence_words:
            bag[idx] = 1
    return bag

def get_prediction_dtc(symptoms):
    input_vector = np.zeros(len(dtc_le.classes_))
    for item in symptoms:
        if item in dtc_le.classes_:
            input_vector[list(dtc_le.classes_).index(item)] = 1
    return dtc_le.inverse_transform([dtc_model.predict([input_vector])[0]])[0]

def get_prediction_nn(symptoms):
    input_vector = np.zeros(len(nn_all_words))
    for item in symptoms:
        if item in nn_all_words:
            input_vector[nn_all_words.index(item)] = 1
    input_tensor = torch.tensor(input_vector).float().unsqueeze(0)
    output = nn_model(input_tensor)
    _, predicted = torch.max(output, dim=1)
    return nn_tags[predicted.item()]

# Load the pre-trained CNN model
cnn_model = load_model('model/medibot3.h5')

# Define categories
categories = ['Normal', 'Doubtful', 'Mid', 'Moderate', 'Severe']

def preprocess_image(img_path):
    img_size = 256
    img = cv2.imread(img_path)
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (img_size, img_size))
        data = np.array(resized) / 255.0
        data = np.reshape(data, (1, img_size, img_size, 1))
        return data
    except Exception as e:
        print('Exception:', e)
        return None
    

# Load the .env file
load_dotenv()

# Get the Google Maps API key
google_maps_api_key = os.getenv('YOUR_GOOGLE_MAPS_API_KEY')

# Print to verify
print(f"Google Maps API Key: {google_maps_api_key}")

# Google Maps API Key (Replace with your actual API key)
gmaps = googlemaps.Client(key='google_maps_api_key')

def find_nearby_hospitals(location):
    places_result = gmaps.places_nearby(location=location, radius=5000, type='hospital')
    hospitals = []
    for place in places_result['results']:
        hospitals.append({
            'name': place['name'],
            'address': place.get('vicinity', 'N/A'),
            'rating': place.get('rating', 'N/A')
        })
    return hospitals

# External NLP API for advanced processing (replace with actual NLP API URL)
NLP_API_URL = 'https://your-nlp-api.com/process'

def process_nlp_query(query):
    response = requests.post(NLP_API_URL, json={'query': query})
    if response.status_code == 200:
        return response.json()
    else:
        return {'error': 'Failed to process query'}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/homepage')
def homepage():
    return render_template('homepage.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/signup')
def signup():
    return render_template('signup.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        data = request.form.get('symptoms')
        if not data:
            return jsonify({'error': 'No symptoms provided'}), 400

        symptoms = [s.strip() for s in data.split(',') if s.strip()]
        if not symptoms:
            return jsonify({'error': 'No valid symptoms provided'}), 400

        model_type = request.form.get('model_type')
        if model_type == 'DTC':
            prediction = get_prediction_dtc(symptoms)
        elif model_type == 'NN':
            prediction = get_prediction_nn(symptoms)
        else:
            return jsonify({'error': 'Invalid model type'}), 400

        return jsonify({'prediction': prediction})
    
    else:
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        # Ensure the 'temp' directory exists
        if not os.path.exists('temp'):
            os.makedirs('temp')

        # Save file temporarily
        img_path = os.path.join('temp', file.filename)
        file.save(img_path)

        # Preprocess image and make prediction
        img_data = preprocess_image(img_path)
        if img_data is None:
            return jsonify({'error': 'Image processing failed'}), 500

        predictions = cnn_model.predict(img_data)
        predicted_class = categories[np.argmax(predictions)]

        # Clean up
        os.remove(img_path)

        return jsonify({'prediction': predicted_class})

@app.route('/find_hospitals', methods=['POST'])
def find_hospitals():
    location = request.form.get('location')
    if not location:
        return jsonify({'error': 'No location provided'}), 400

    hospitals = find_nearby_hospitals(location)
    return jsonify({'hospitals': hospitals})

@app.route('/nlp_query', methods=['POST'])
def nlp_query():
    query = request.form.get('query')
    if not query:
        return jsonify({'error': 'No query provided'}), 400

    nlp_response = process_nlp_query(query)
    return jsonify(nlp_response)

if __name__ == '_main_':
    app.run(debug=True)