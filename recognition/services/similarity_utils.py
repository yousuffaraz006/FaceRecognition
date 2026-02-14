import numpy as np


def calculate_cosine_similarity(embedding1, embedding2):
    """
    Calculate cosine similarity between two embeddings
    Returns: similarity score (0 to 1, higher is more similar)
    """
    try:
        # Convert to numpy arrays
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Calculate cosine similarity: dot product / (magnitude1 * magnitude2)
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        return float(similarity)
    
    except Exception as e:
        print(f"Error calculating similarity: {str(e)}")
        return 0.0

def find_matching_person(face_embedding, all_person_images, threshold=0.75):
    """
    Find matching person from database by comparing with all their images
    Returns: (matched_person, confidence) or (None, 0.0)
    """
    best_match = None
    best_similarity = 0.0
    
    for person_image in all_person_images:
        person_embedding = person_image.embedding
        similarity = calculate_cosine_similarity(face_embedding, person_embedding)
        
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = person_image.person
    
    # Only return match if it meets threshold
    if best_similarity >= threshold:
        return best_match, best_similarity
    
    return None, 0.0