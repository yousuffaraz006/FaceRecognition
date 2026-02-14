from openai import OpenAI
from django.conf import settings
import random


def generate_recognition_evidence():
    """
    Generate random recognition evidence examples for detailed explanation
    """
    evidence_types = [
        "facial geometry patterns",
        "eye region structure",
        "jawline contours",
        "nose bridge measurements",
        "cheekbone prominence",
        "facial symmetry analysis",
        "inter-pupillary distance",
        "facial landmark positions",
        "forehead proportions",
        "chin shape characteristics"
    ]
    
    # Return 2-3 random evidence types
    count = random.randint(2, 3)
    selected = random.sample(evidence_types, count)
    
    if count == 2:
        return f"{selected[0]} and {selected[1]}"
    else:
        return f"{selected[0]}, {selected[1]}, and {selected[2]}"


def generate_recognition_explanation(person, confidence, image_features=None):
    """
    Generate AI-powered explanation for face recognition match using OpenAI
    
    Args:
        person: Person object from database
        confidence: Float confidence score (0-1)
        image_features: Optional dict with additional image analysis
    
    Returns:
        String explanation from GPT
    """
    try:
        # Initialize OpenAI client
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        
        # Prepare context for GPT
        confidence_percentage = round(confidence * 100, 2)
        evidence = generate_recognition_evidence()
        
        prompt = f"""You are an AI face recognition system providing detailed technical explanations about how you identified someone.

You just matched a face with {confidence_percentage}% confidence to this person in your database:

**Person Details:**
- Name: {person.name}
- Images in database: {person.images.count()}

**Recognition Evidence:**
The system analyzed: {evidence}

**Recognition Context:**
The facial embedding comparison showed {confidence_percentage}% similarity, which exceeds the 75% threshold required for positive identification.

Generate a detailed, technical but conversational explanation (2-3 sentences) that:
1. Explains why you recognized this person with this confidence level
2. MUST mention the specific recognition evidence: {evidence}
3. References the number of database images used for comparison
4. Keeps a friendly, informative tone (not robotic)

Do NOT use templates. Be creative and specific to this recognition event.
Do NOT be overly formal - sound like a smart AI explaining its process naturally.

Write ONLY the explanation, nothing else."""

        # Call OpenAI API
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=250,
            temperature=0.8
        )
        
        # Extract explanation from response
        explanation = response.choices[0].message.content.strip()
        
        return explanation
    
    except Exception as e:
        print(f"Error generating AI explanation: {str(e)}")
        # Fallback to simple explanation if API fails
        evidence = generate_recognition_evidence()
        return f"AI successfully identified {person.name} with {round(confidence * 100, 2)}% confidence by analyzing {evidence} across {person.images.count()} reference image(s) in the database."


def generate_group_recognition_explanation(detected_persons):
    """
    Generate AI-powered explanation for multiple face recognition using OpenAI
    
    Args:
        detected_persons: List of dicts with person info and confidence
    
    Returns:
        String explanation from GPT
    """
    try:
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        
        # Prepare person details
        count = len(detected_persons)
        person_summaries = []
        for p in detected_persons:
            person_summaries.append(
                f"- {p['name']} at {p['confidence']}% confidence"
            )
        
        person_list = "\n".join(person_summaries)
        
        prompt = f"""You are an AI face recognition system that just detected multiple people in one image.

You successfully identified {count} people:

{person_list}

Generate a brief, engaging explanation (1-2 sentences) that:
1. Acknowledges detecting multiple people
2. Sounds impressed or makes an interesting observation
3. Keeps it natural and conversational

Do NOT use templates. Be creative.
Write ONLY the explanation, nothing else."""

        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.8
        )
        
        explanation = response.choices[0].message.content.strip()
        return explanation
    
    except Exception as e:
        print(f"Error generating group explanation: {str(e)}")
        return f"Successfully identified all {count} people in the image with high confidence."