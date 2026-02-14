from deepface import DeepFace
import cv2
import numpy as np
from PIL import Image
import io
from django.conf import settings


def detect_faces_and_embeddings(image_file):
    """
    Detect faces and generate embeddings using DeepFace
    Returns: list of embeddings or None
    """
    try:
        # Read image
        image = Image.open(image_file)
        image_np = np.array(image)
        
        # Convert to BGR for DeepFace/OpenCV
        if len(image_np.shape) == 2:  # Grayscale
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        elif image_np.shape[2] == 4:  # RGBA
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        elif image_np.shape[2] == 3:  # RGB
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Use DeepFace to extract embeddings
        # enforce_detection=False allows processing even if face detection is uncertain
        embeddings_objs = DeepFace.represent(
            img_path=image_np,
            model_name=settings.DEEPFACE_MODEL,
            detector_backend=settings.DEEPFACE_DETECTOR,
            enforce_detection=False
        )
        
        if not embeddings_objs:
            return None
        
        # Extract embedding vectors
        embeddings = []
        for obj in embeddings_objs:
            embedding = obj['embedding']
            embeddings.append(embedding)
        
        return embeddings
    
    except Exception as e:
        print(f"Error detecting faces: {str(e)}")
        return None


def generate_face_embedding(image_file):
    """
    Generate single face embedding from image
    Returns: embedding list or None
    """
    embeddings = detect_faces_and_embeddings(image_file)
    
    if embeddings and len(embeddings) > 0:
        return embeddings[0]
    
    return None


def resize_image(image_file, max_width=800):
    """
    Resize image to reduce processing load
    Returns: resized image file object
    """
    try:
        image = Image.open(image_file)
        
        # Calculate new dimensions
        if image.width > max_width:
            ratio = max_width / image.width
            new_height = int(image.height * ratio)
            image = image.resize((max_width, new_height), Image.Resampling.LANCZOS)
        
        # Save to BytesIO
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=85)
        output.seek(0)
        
        return output
    
    except Exception as e:
        print(f"Error resizing image: {str(e)}")
        return image_file