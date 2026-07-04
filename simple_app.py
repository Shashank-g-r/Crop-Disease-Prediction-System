from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import uuid
from PIL import Image
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Simple mock predictor for testing
class MockPredictor:
    def __init__(self):
        self.class_names = ['Tomato_healthy', 'Tomato_Early_blight', 'Potato_healthy', 'Pepper_healthy']
    
    def predict(self, image_path):
        # Mock prediction - always returns a random result
        import random
        predicted_class = random.choice(self.class_names)
        confidence = random.uniform(0.7, 0.95)
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top_predictions': [
                (predicted_class, confidence),
                (random.choice(self.class_names), random.uniform(0.1, 0.3)),
                (random.choice(self.class_names), random.uniform(0.05, 0.2))
            ]
        }

# Use mock predictor for now
predictor = MockPredictor()
model_loaded = True

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

@app.route('/')
def index():
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            if not os.path.exists(app.config['UPLOAD_FOLDER']):
                os.makedirs(app.config['UPLOAD_FOLDER'])
            
            file.save(filepath)
            
            # Get prediction
            result = predictor.predict(filepath)
            
            response = {
                'success': True,
                'prediction': result['predicted_class'],
                'confidence': f"{result['confidence']:.2%}",
                'image_url': f'/static/uploads/{unique_filename}',
                'top_predictions': [
                    {'class': cls, 'confidence': f"{conf:.2%}"} 
                    for cls, conf in result['top_predictions']
                ]
            }
            
            return jsonify(response)
        
        return jsonify({'error': 'Invalid file type'})
    
    except Exception as e:
        return jsonify({'error': f'Error: {str(e)}'})

if __name__ == '__main__':
    print("Starting simple test application...")
    app.run(debug=True, host='0.0.0.0', port=5000)
    