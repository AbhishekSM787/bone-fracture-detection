import os
import cv2
import numpy as np
import pickle
import json
from datetime import datetime
import warnings

# Deep Learning Imports
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score

# Flask API
from flask import Flask, request, jsonify
from flask_cors import CORS

warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
class Config:
    TRAIN_FRACTURED_PATH = "images/Fractured Bone/"
    TRAIN_NORMAL_PATH = "images/Normal Bone/"
    MODEL_PATH = "models/"
    RESULTS_PATH = "results/"
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 15  # Increased epochs for CNN convergence
    LEARNING_RATE = 0.001
    
    @staticmethod
    def ensure_directories():
        for path in [Config.MODEL_PATH, Config.RESULTS_PATH, Config.TRAIN_FRACTURED_PATH, Config.TRAIN_NORMAL_PATH]:
            os.makedirs(path, exist_ok=True)

# ==================== VISUALIZATION HELPERS ====================
# We keep this strictly for the React UI to draw boxes and charts.
# The CNN does NOT use this for classification.
class UIHelper:
    @staticmethod
    def get_visual_regions(img_path, img_size=(224, 224)):
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img_resized = cv2.resize(img, img_size)
            
            regions = []
            thresh = cv2.adaptiveThreshold(img_resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 21, 5)
            
            bone_widths = []
            for row in thresh:
                white_pixels = np.sum(row == 255)
                bone_widths.append(int(white_pixels))
            
            bone_widths_np = np.array(bone_widths)
            valid_widths = bone_widths_np[bone_widths_np > 10]
            
            if len(valid_widths) > 0:
                avg_width = np.mean(valid_widths)
                std_width = np.std(valid_widths)
                deviation_threshold = std_width * 1.5 

                for i in range(5, len(bone_widths) - 5): 
                    if bone_widths[i] < 10: continue
                    local_avg = np.mean(bone_widths[i-5:i+5])
                    deviation = abs(bone_widths[i] - local_avg)
                    
                    if deviation > deviation_threshold and deviation > (avg_width * 0.2):
                        y_coord = i
                        white_indices = np.where(thresh[i] == 255)[0]
                        if len(white_indices) > 0:
                            x_coord = int(np.mean(white_indices))
                            is_new_region = all(abs(r['y'] - y_coord) >= 20 for r in regions)
                            if is_new_region:
                                regions.append({
                                    'x': int(x_coord), 
                                    'y': int(y_coord), 
                                    'deviation': float(deviation)
                                })
            
            return {'regions': regions, 'bone_width_profile': bone_widths}
        except Exception as e:
            print(f"Visual Helper Error: {e}")
            return {'regions': [], 'bone_width_profile': []}

# ==================== CNN MODEL BUILDER ====================
class CNNBuilder:
    @staticmethod
    def build_model():
        model = Sequential([
            Input(shape=(224, 224, 3)),
            
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D((2, 2)),
            
            # Flatten and Dense
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5), # Prevents overfitting
            Dense(1, activation='sigmoid') # Binary classification (0=Normal, 1=Fractured)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=Config.LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model

# ==================== TRAINER ====================
class BoneFractureCNNTrainer:
    def __init__(self):
        Config.ensure_directories()
        self.model = None
        self.history = None
        self.metadata = {}
        
    def train(self):
        print("\n" + "="*60 + "\nINITIALIZING CNN TRAINING PIPELINE\n" + "="*60)
        
        # Data Generators with Augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2 
        )

        # We need to organize data for flow_from_directory
        # Expects: images/class_a/img.jpg, images/class_b/img.jpg
        # Since we have separate folders, we point to the parent 'images' folder
        # BUT the script config has explicit paths. Let's create a temporary structure logic
        # or assume the user puts folders correctly in 'images/'
        
        # For simplicity, we assume standard keras folder structure:
        # root/images/Normal Bone/
        # root/images/Fractured Bone/
        
        base_dir = "images"
        
        print(f"Loading images from {base_dir}...")
        
        train_generator = train_datagen.flow_from_directory(
            base_dir,
            target_size=Config.IMG_SIZE,
            batch_size=Config.BATCH_SIZE,
            class_mode='binary',
            subset='training',
            classes=['Normal Bone', 'Fractured Bone'] # 0: Normal, 1: Fractured
        )

        validation_generator = train_datagen.flow_from_directory(
            base_dir,
            target_size=Config.IMG_SIZE,
            batch_size=Config.BATCH_SIZE,
            class_mode='binary',
            subset='validation',
            classes=['Normal Bone', 'Fractured Bone'],
            shuffle=False 
        )

        if train_generator.samples == 0:
            print("ERROR: No images found. Ensure 'images/Normal Bone' and 'images/Fractured Bone' exist.")
            return

        self.model = CNNBuilder.build_model()
        self.model.summary()

        print("\nStarting Training...")
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=train_generator.samples // Config.BATCH_SIZE,
            validation_data=validation_generator,
            validation_steps=validation_generator.samples // Config.BATCH_SIZE,
            epochs=Config.EPOCHS
        )
        
        self._evaluate_model(validation_generator)
        self.save_model()

    def _evaluate_model(self, val_generator):
        print("\nEvaluating Model Performance...")
        
        # Reset generator to start
        val_generator.reset()
        
        # Get True Labels
        y_true = val_generator.classes
        
        # Get Predictions
        y_pred_probs = self.model.predict(val_generator)
        y_pred = (y_pred_probs > 0.5).astype(int).flatten()
        
        # Calculate Metrics
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True, target_names=['Normal', 'Fractured'])
        auc = roc_auc_score(y_true, y_pred_probs)
        fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
        precision, recall, _ = precision_recall_curve(y_true, y_pred_probs)

        self.metadata = {
            'model_name': 'CNN_ResNet_Style',
            'model_type': 'CNN (Deep Learning)',
            'training_history': {
                'num_samples': int(val_generator.samples + val_generator.samples * 4), # approx total
                'final_accuracy': float(self.history.history['accuracy'][-1])
            },
            'classification_report': report,
            'performance_metrics': {
                'confusion_matrix': cm.tolist(),
                'auc': float(auc),
                'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
                'pr_curve': {'precision': precision.tolist(), 'recall': recall.tolist()}
            }
        }
        print(f"Test Accuracy: {report['accuracy']:.2%}")

    def save_model(self):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save Keras Model
        keras_filename = f"bone_fracture_cnn_{timestamp}.keras"
        keras_path = os.path.join(Config.MODEL_PATH, keras_filename)
        self.model.save(keras_path)
        
        # Save Metadata (Metrics/Stats) separately as Pickle
        meta_filename = f"bone_fracture_cnn_{timestamp}_meta.pkl"
        meta_path = os.path.join(Config.MODEL_PATH, meta_filename)
        
        # Add the path to the keras model in the metadata
        self.metadata['keras_model_path'] = keras_filename
        
        with open(meta_path, 'wb') as f:
            pickle.dump(self.metadata, f)
            
        print(f"\nModel saved to: {keras_path}")
        print(f"Metadata saved to: {meta_path}")

# ==================== FLASK API ====================
app = Flask(__name__)
CORS(app)

loaded_model = None
model_metadata = None

def load_trained_model(meta_path):
    global loaded_model, model_metadata
    try:
        # Load Metadata
        with open(meta_path, 'rb') as f:
            model_metadata = pickle.load(f)
            
        # Load Keras Model
        keras_filename = model_metadata.get('keras_model_path')
        if not keras_filename:
             # Fallback if path isn't in metadata, assume same name logic
             keras_filename = meta_path.replace('_meta.pkl', '.keras')
             
        keras_path = os.path.join(Config.MODEL_PATH, keras_filename)
        loaded_model = load_model(keras_path)
        
        print(f"CNN Model loaded: {keras_filename}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if loaded_model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        temp_path = 'temp_upload.jpg'
        file.save(temp_path)
        
        # 1. Preprocess for CNN (Resize, Normalize)
        img = cv2.imread(temp_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, Config.IMG_SIZE)
        img_array = np.expand_dims(img_resized, axis=0) / 255.0
        
        # 2. Predict
        probability = loaded_model.predict(img_array)[0][0] # Output is 0 to 1
        
        # 3. Interpret Prediction
        # Classes were ['Normal Bone', 'Fractured Bone']
        # 0 = Normal, 1 = Fractured
        is_fractured = probability > 0.5
        status = "Fractured" if is_fractured else "Normal"
        
        # Calculate Confidence
        # If prob is 0.9 (Fractured), confidence is 90%
        # If prob is 0.1 (Normal), confidence is 90%
        confidence = probability if is_fractured else (1 - probability)
        confidence = float(confidence * 100)
        
        severity = float(probability * 100) # Simple mapping for CNN
        
        # 4. Get Visual Regions (Legacy helper for UI)
        visual_data = UIHelper.get_visual_regions(temp_path)
        os.remove(temp_path)
        
        result = {
            'prediction': status,
            'confidence': confidence,
            'severity': severity,
            'probabilities': {
                'normal': float((1 - probability) * 100),
                'fractured': float(probability * 100)
            },
            'detectedRegions': visual_data['regions'], 
            'boneWidthProfile': visual_data['bone_width_profile'], 
            'model_name': model_metadata.get('model_name', 'CNN'),
            'model_type': 'CNN'
        }
        return jsonify(result)
        
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/model/info', methods=['GET'])
def model_info():
    if loaded_model is None: return jsonify({'error': 'No model loaded'}), 404
    return jsonify(model_metadata)

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': loaded_model is not None,
        'model_type': 'CNN'
    })

# ==================== MAIN ====================
if __name__ == "__main__":
    import sys
    
    # CLI Command: python script.py --api --model models/xxx_meta.pkl
    if len(sys.argv) > 1 and sys.argv[1] == '--api':
        if len(sys.argv) > 3 and sys.argv[2] == '--model':
            meta_path = sys.argv[3]
            if load_trained_model(meta_path):
                print(f"\nStarting API server...")
                app.run(host='0.0.0.0', port=5000, debug=False)
            else:
                print("Failed to load model!")
        else:
            print("Usage: python script.py --api --model <path_to_meta_pkl>")
    else:
        # Training Mode
        trainer = BoneFractureCNNTrainer()
        trainer.train()
        print("\nTo run API: python bone_fracture_classifier.py --api --model models/bone_fracture_cnn_TIMESTAMP_meta.pkl")