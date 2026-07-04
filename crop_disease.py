from flask import Flask, render_template, request, jsonify
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import uuid
import numpy as np
from tensorflow import keras
from PIL import Image, ImageOps
import traceback
import random  # Added for weather simulation

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

class CropDiseasePredictor:
    def __init__(self, model_path, class_names_path):
        try:
            self.model = keras.models.load_model(model_path)
            self.class_names = np.load(class_names_path, allow_pickle=True)
            self.img_size = self.model.input_shape[1:3]
            print(f"✓ Model loaded successfully. Input shape: {self.img_size}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise

    def preprocess_image(self, image_path):
        try:
            img = Image.open(image_path).convert('RGB')
            img = ImageOps.fit(img, self.img_size, Image.LANCZOS, centering=(0.5, 0.5))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            return img_array, img
        except Exception as e:
            print(f"✗ Image preprocessing error: {e}")
            raise

    def predict(self, image_path):
        try:
            processed_image, original_image = self.preprocess_image(image_path)
            predictions = self.model.predict(processed_image, verbose=0)
            
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]
            predicted_class = self.class_names[predicted_class_idx]
            
            top3_idx = np.argsort(predictions[0])[-3:][::-1]
            top3_classes = [self.class_names[i] for i in top3_idx]
            top3_confidences = [predictions[0][i] for i in top3_idx]
            
            # Convert numpy values to Python native types for JSON serialization
            return {
                'predicted_class': str(predicted_class),  # Ensure string type
                'confidence': float(confidence),  # Convert to Python float
                'top_predictions': list(zip(
                    [str(cls) for cls in top3_classes],  # Ensure strings
                    [float(conf) for conf in top3_confidences]  # Convert to Python floats
                )),
                'original_image': original_image
            }
        except Exception as e:
            print(f"✗ Prediction error: {e}")
            raise

    # ========== ADDED DETAILED REPORT METHODS ==========
    def generate_detailed_report(self, prediction_result):
        """Generate comprehensive analysis report with solutions"""
        disease_info = self.get_disease_info(prediction_result['predicted_class'])
        weather_conditions = self.get_weather_conditions()
        pesticides = self.get_recommended_pesticides(prediction_result['predicted_class'])
        
        # Convert numpy values to Python native types
        return {
            'disease_name': str(prediction_result['predicted_class']),
            'confidence': float(prediction_result['confidence']),
            'disease_info': disease_info,
            'recommended_pesticides': pesticides,
            'weather_conditions': weather_conditions,
            'management_strategy': self.get_management_strategy(prediction_result['predicted_class']),
            'prevention_tips': self.get_prevention_tips(prediction_result['predicted_class'])
        }
    
    def get_disease_info(self, disease_name):
        """Get detailed information about the disease"""
        disease_db = {
            'Tomato_Early_blight': {
                'description': 'Fungal disease causing concentric rings on leaves',
                'symptoms': 'Brown spots with concentric rings, yellowing leaves, defoliation',
                'conditions': 'Warm, humid weather (20-30°C), high moisture',
                'impact': 'Reduced yield up to 50%, poor fruit quality'
            },
            'Tomato_Late_blight': {
                'description': 'Devastating fungal disease affecting leaves and fruits',
                'symptoms': 'Water-soaked lesions, white mold, rapid plant death',
                'conditions': 'Cool, wet weather (10-24°C), high humidity',
                'impact': 'Complete crop loss possible if untreated'
            },
            'Tomato_healthy': {
                'description': 'Healthy plant with no disease symptoms',
                'symptoms': 'Vibrant green leaves, strong stem, normal growth',
                'conditions': 'Ideal growing conditions',
                'impact': 'Optimal yield and quality'
            },
            'Potato___Early_blight': {
                'description': 'Common fungal disease in potato crops',
                'symptoms': 'Dark spots with target pattern, yellow leaves',
                'conditions': 'Warm temperatures with alternating wet/dry periods',
                'impact': 'Reduced tuber size and quantity'
            },
            'Potato___Late_blight': {
                'description': 'Serious disease that caused Irish Potato Famine',
                'symptoms': 'Water-soaked lesions, rapid spreading, foul odor',
                'conditions': 'Cool, moist weather (7-21°C)',
                'impact': 'Complete destruction of crop possible'
            },
            'Pepper__bell___Bacterial_spot': {
                'description': 'Bacterial disease affecting pepper plants',
                'symptoms': 'Small water-soaked spots, leaf yellowing, fruit lesions',
                'conditions': 'Warm, wet weather, splashing water',
                'impact': 'Reduced fruit quality and marketability'
            },
            'Pepper__bell___healthy': {
                'description': 'Healthy pepper plant with no disease symptoms',
                'symptoms': 'Green foliage, normal growth, healthy fruits',
                'conditions': 'Optimal growing environment',
                'impact': 'Good yield and quality'
            },
            'Tomato_Bacterial_spot': {
                'description': 'Bacterial infection causing leaf spots and fruit damage',
                'symptoms': 'Small water-soaked spots, leaf yellowing, fruit lesions',
                'conditions': 'Warm, humid conditions with rain',
                'impact': 'Reduced yield and fruit quality'
            },
            'Tomato_Leaf_Mold': {
                'description': 'Fungal disease affecting tomato leaves',
                'symptoms': 'Yellow spots on upper leaves, gray mold underneath',
                'conditions': 'High humidity, poor air circulation',
                'impact': 'Reduced photosynthesis and yield'
            }
        }
        
        return disease_db.get(disease_name, {
            'description': 'Plant disease affecting crop health',
            'symptoms': 'Various symptoms based on disease type',
            'conditions': 'Dependent on environmental factors',
            'impact': 'Potential yield reduction if untreated'
        })
    
    def get_recommended_pesticides(self, disease_name):
        """Get recommended pesticides for the disease"""
        pesticide_db = {
            'Tomato_Early_blight': [
                {'name': 'Chlorothalonil', 'type': 'Fungicide', 'dosage': '2ml/liter', 'frequency': 'Every 7-10 days'},
                {'name': 'Mancozeb', 'type': 'Fungicide', 'dosage': '2.5g/liter', 'frequency': 'Every 10 days'}
            ],
            'Tomato_Late_blight': [
                {'name': 'Metalaxyl', 'type': 'Systemic Fungicide', 'dosage': '1.5g/liter', 'frequency': 'Every 5-7 days'},
                {'name': 'Copper hydroxide', 'type': 'Protective Fungicide', 'dosage': '3g/liter', 'frequency': 'Weekly'}
            ],
            'Potato___Early_blight': [
                {'name': 'Azoxystrobin', 'type': 'Fungicide', 'dosage': '0.8ml/liter', 'frequency': 'Every 14 days'},
                {'name': 'Pyraclostrobin', 'type': 'Fungicide', 'dosage': '1ml/liter', 'frequency': 'Every 10 days'}
            ],
            'Potato___Late_blight': [
                {'name': 'Dimethomorph', 'type': 'Systemic Fungicide', 'dosage': '0.6g/liter', 'frequency': 'Every 7 days'},
                {'name': 'Famoxadone', 'type': 'Fungicide', 'dosage': '0.5g/liter', 'frequency': 'Every 5 days'}
            ],
            'Pepper__bell___Bacterial_spot': [
                {'name': 'Copper-based bactericide', 'type': 'Bactericide', 'dosage': '3g/liter', 'frequency': 'Every 7-10 days'},
                {'name': 'Streptomycin', 'type': 'Antibiotic', 'dosage': '1g/liter', 'frequency': 'Every 10 days'}
            ],
            'Tomato_Bacterial_spot': [
                {'name': 'Copper hydroxide', 'type': 'Bactericide', 'dosage': '3g/liter', 'frequency': 'Every 7 days'},
                {'name': 'Bacillus subtilis', 'type': 'Biological control', 'dosage': '5g/liter', 'frequency': 'Every 10 days'}
            ],
            'Tomato_Leaf_Mold': [
                {'name': 'Chlorothalonil', 'type': 'Fungicide', 'dosage': '2ml/liter', 'frequency': 'Every 7-10 days'},
                {'name': 'Myclobutanil', 'type': 'Fungicide', 'dosage': '1ml/liter', 'frequency': 'Every 14 days'}
            ]
        }
        
        return pesticide_db.get(disease_name, [
            {'name': 'General Fungicide', 'type': 'Broad-spectrum', 'dosage': 'As per manufacturer', 'frequency': 'Weekly'}
        ])
    
    def get_weather_conditions(self):
        """Generate simulated weather conditions"""
        weather_types = ['Sunny', 'Partly Cloudy', 'Cloudy', 'Light Rain', 'Humid']
        return {
            'temperature': f"{random.randint(20, 35)}°C",
            'humidity': f"{random.randint(40, 95)}%",
            'rainfall': f"{random.randint(0, 15)}mm",
            'wind_speed': f"{random.randint(5, 25)} km/h",
            'condition': random.choice(weather_types),
            'forecast': 'Favorable for disease spread' if random.random() > 0.5 else 'Unfavorable for disease spread'
        }
    
    def get_management_strategy(self, disease_name):
        """Get management strategies for the disease"""
        strategies = {
            'Tomato_Early_blight': [
                'Remove infected leaves immediately',
                'Improve air circulation around plants',
                'Water at base to avoid wetting leaves',
                'Apply fungicide preventatively'
            ],
            'Tomato_Late_blight': [
                'Destroy infected plants completely',
                'Use resistant varieties next season',
                'Apply systemic fungicides',
                'Avoid overhead irrigation'
            ],
            'Tomato_healthy': [
                'Maintain current practices',
                'Monitor regularly for early signs',
                'Ensure proper nutrition',
                'Continue preventive measures'
            ],
            'Potato___Early_blight': [
                'Remove infected foliage',
                'Practice crop rotation',
                'Use certified seed potatoes',
                'Apply protective fungicides'
            ],
            'Potato___Late_blight': [
                'Destroy all infected plants',
                'Harvest early if infection is severe',
                'Store potatoes in cool, dry conditions',
                'Use resistant varieties next season'
            ],
            'Pepper__bell___Bacterial_spot': [
                'Remove and destroy infected plants',
                'Avoid working with plants when wet',
                'Use drip irrigation instead of overhead',
                'Practice 2-3 year crop rotation'
            ],
            'Tomato_Bacterial_spot': [
                'Remove infected plant material',
                'Use drip irrigation to avoid leaf wetness',
                'Apply copper-based sprays preventatively',
                'Practice strict sanitation'
            ],
            'Tomato_Leaf_Mold': [
                'Improve greenhouse ventilation',
                'Reduce watering frequency',
                'Space plants for better air flow',
                'Apply fungicides before symptoms appear'
            ]
        }
        
        return strategies.get(disease_name, [
            'Monitor plants regularly',
            'Maintain proper spacing',
            'Use disease-resistant varieties',
            'Practice crop rotation'
        ])
    
    def get_prevention_tips(self, disease_name):
        """Get prevention tips for future crops"""
        return [
            'Practice crop rotation (3-4 year cycle)',
            'Use certified disease-free seeds',
            'Maintain proper plant spacing',
            'Water early in the day',
            'Remove plant debris after harvest',
            'Use mulch to prevent soil splashing',
            'Monitor plants weekly for early signs',
            'Disinfect tools between uses',
            'Choose resistant varieties when available'
        ]
    # ========== END OF ADDED METHODS ==========

# Try to load the model
model_loaded = False
predictor = None

try:
    model_files = [f for f in os.listdir('models') if f.endswith('.h5') and 'crop_disease_model' in f]
    if model_files:
        latest_model = sorted(model_files)[-1]
        model_path = os.path.join('models', latest_model)
        
        classes_files = [f for f in os.listdir('models') if f.endswith('.npy') and 'classes' in f]
        classes_path = os.path.join('models', classes_files[0]) if classes_files else 'models/crop_disease_model_classes.npy'
        
        predictor = CropDiseasePredictor(model_path, classes_path)
        model_loaded = True
        print(f"✓ Model loaded successfully: {latest_model}")
    else:
        print("✗ No model files found in 'models' directory")
        print("Available files:", os.listdir('models') if os.path.exists('models') else "No models directory")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("Traceback:", traceback.format_exc())

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        print("Predict endpoint called")
        
        if not model_loaded or predictor is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
        
        # Generate unique filename
        filename = secure_filename(file.filename)
        unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        
        # Create upload directory if it doesn't exist
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        
        # Save file
        file.save(filepath)
        print(f"File saved: {filepath}")
        
        try:
            # Make prediction
            result = predictor.predict(filepath)
            
            # Generate detailed report
            detailed_report = predictor.generate_detailed_report(result)
            
            # Format response - ensure all values are JSON serializable
            response = {
                'success': True,
                'detailed_report': detailed_report,
                'image_url': f'/static/uploads/{unique_filename}',
                'top_predictions': [
                    {'class': str(cls), 'confidence': f"{float(conf):.2%}"} 
                    for cls, conf in result['top_predictions']
                ]
            }
            
            print(f"Prediction successful: {result['predicted_class']}")
            return jsonify(response)
            
        except Exception as e:
            # Clean up the file if prediction failed
            if os.path.exists(filepath):
                os.remove(filepath)
            print(f"Prediction error: {e}")
            print("Traceback:", traceback.format_exc())
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
            
    except Exception as e:
        print(f"Unexpected error in /predict: {e}")
        print("Traceback:", traceback.format_exc())
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        print("Batch predict endpoint called")
        
        if not model_loaded or predictor is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
        
        if 'files' not in request.files:
            return jsonify({'error': 'No files uploaded'}), 400
        
        files = request.files.getlist('files')
        if not files or all(file.filename == '' for file in files):
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        for file in files:
            if file and allowed_file(file.filename):
                # Generate unique filename
                filename = secure_filename(file.filename)
                unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
                
                # Create upload directory if it doesn't exist
                os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
                
                # Save file
                file.save(filepath)
                print(f"File saved: {filepath}")
                
                try:
                    # Make prediction and generate detailed report
                    result = predictor.predict(filepath)
                    detailed_report = predictor.generate_detailed_report(result)
                    
                    results.append({
                        'filename': filename,
                        'prediction': str(result['predicted_class']),
                        'confidence': f"{float(result['confidence']):.2%}",
                        'image_url': f'/static/uploads/{unique_filename}',
                        'detailed_report': detailed_report,
                        'success': True
                    })
                    
                except Exception as e:
                    # Clean up the file if prediction failed
                    if os.path.exists(filepath):
                        os.remove(filepath)
                    print(f"Prediction error for {filename}: {e}")
                    
                    results.append({
                        'filename': filename,
                        'error': f'Prediction failed: {str(e)}',
                        'success': False
                    })
        
        if not results:
            return jsonify({'error': 'No valid images were processed'}), 400
        
        return jsonify({'results': results})
            
    except Exception as e:
        print(f"Unexpected error in /batch_predict: {e}")
        print("Traceback:", traceback.format_exc())
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404

if __name__ == '__main__':
    print("Starting Crop Disease Predictor Web Application...")
    print(f"Model loaded: {model_loaded}")
    if not model_loaded:
        print("Warning: Running without model. Predictions will not work.")
    app.run(debug=True, host='0.0.0.0', port=5000)