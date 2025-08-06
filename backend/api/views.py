from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from django.conf import settings
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import logging
import threading

# Set up logging
logger = logging.getLogger(__name__)

# Create your views here.

# Model paths for selection
MODEL_PATHS = {
    'old': os.path.join(settings.BASE_DIR, 'gesture_model.h5'),
    'ka_to_gyan': os.path.join(settings.BASE_DIR, 'ka_to_gyan_model.h5'),
}
# Class labels for each model
MODEL_LABELS = {
    'old': ['dhanyabaad', 'ghar', 'ma', 'namaskaar'],
    'ka_to_gyan': [
        'क',  # 0
        'ख',  # 1
        'ग',  # 2
        'घ',  # 3
        'ङ',  # 4
        'च',  # 5
        'छ',  # 6
        'ज',  # 7
        'झ',  # 8
        'ञ',  # 9
        'ट',  # 10
        'ठ',  # 11
        'ड',  # 12
        'ढ',  # 13
        'ण',  # 14
        'त',  # 15
        'थ',  # 16
        'द',  # 17
        'ध',  # 18
        'न',  # 19
        'प',  # 20
        'फ',  # 21
        'ब',  # 22
        'भ',  # 23
        'म',  # 24
        'य',  # 25
        'र',  # 26
        'ल',  # 27
        'व',  # 28
        'श',  # 29
        'ष',  # 30
        'स',  # 31
        'ह',  # 32
        'क्ष', # 33
        'त्र', # 34
        'ज्ञ', # 35
    ],
}
# Thread-safe model cache
loaded_models = {}
model_locks = {k: threading.Lock() for k in MODEL_PATHS}
def get_model(model_key):
    if model_key not in MODEL_PATHS:
        raise ValueError('Invalid model key')
    with model_locks[model_key]:
        if model_key not in loaded_models:
            loaded_models[model_key] = tf.keras.models.load_model(MODEL_PATHS[model_key])
        return loaded_models[model_key]

class PredictGestureView(APIView):
    parser_classes = (MultiPartParser, FormParser)

    def post(self, request, *args, **kwargs):
        try:
            model_key = request.data.get('model_name', 'old')
            if model_key not in MODEL_PATHS:
                return Response({'error': 'Invalid model selected.'}, status=400)
            try:
                model = get_model(model_key)
            except Exception as e:
                logger.error(f"Failed to load model: {str(e)}")
                return Response({'error': 'Model could not be loaded.'}, status=500)

            file_obj = request.FILES.get('image')
            if not file_obj:
                return Response({
                    'error': 'No image provided.',
                    'predicted_class': None,
                    'confidence': 0.0
                }, status=400)

            # Load and preprocess image
            image = Image.open(file_obj).convert('RGB')
            
            # Check image dimensions
            if image.size[0] < 64 or image.size[1] < 64:
                return Response({
                    'error': 'Image too small. Please ensure hands are clearly visible.',
                    'predicted_class': None,
                    'confidence': 0.0
                }, status=400)

            # Resize to model's expected input size
            image = image.resize((128, 128))
            
            # Convert to numpy array and normalize
            img_array = np.array(image) / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            # Make prediction
            predictions = model.predict(img_array, verbose=0)
            
            # Get predicted class and confidence
            predicted_class = int(np.argmax(predictions, axis=1)[0])
            confidence = float(np.max(predictions, axis=1)[0])
            
            # Define class labels
            class_names = MODEL_LABELS[model_key]
            logger.info(f"Predicted class: {predicted_class}, class_names length: {len(class_names)}, model_key: {model_key}")
            if 0 <= predicted_class < len(class_names):
                predicted_label = class_names[predicted_class]
            else:
                predicted_label = f'Class {predicted_class}'
            
            # Log prediction for debugging
            logger.info(f"Prediction: {predicted_label} (class {predicted_class}) with confidence {confidence:.3f}")
            
            return Response({
                'predicted_class': predicted_class,
                'predicted_label': predicted_label,
                'confidence': confidence,
                'all_probabilities': predictions[0].tolist(),
                'class_names': class_names,
                'class_index_to_label': {str(i): label for i, label in enumerate(class_names)}
            })
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return Response({
                'error': f'Prediction failed: {str(e)}',
                'predicted_class': None,
                'confidence': 0.0
            }, status=500)
