from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from .models import Person, PersonImage, DetectionLog
from .services.face_service import detect_faces_and_embeddings, generate_face_embedding, resize_image
from .services.similarity_utils import find_matching_person
from .services.roast_generator import generate_unknown_message
from .services.ai_explanation_service import generate_recognition_explanation, generate_group_recognition_explanation

def home(request):
    """
    Main homepage view
    """
    return render(request, 'recognition/home.html')


def upload_image(request):
    """
    Handle image upload and face recognition
    """
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            image_file = request.FILES['image']
            
            # Check file size
            if image_file.size > settings.MAX_UPLOAD_SIZE:
                return JsonResponse({
                    'success': False,
                    'message': 'Image too large. Maximum size is 5MB.'
                })
            
            # Resize image for faster processing
            resized_image = resize_image(image_file)
            
            # Detect faces and get embeddings using DeepFace
            face_embeddings = detect_faces_and_embeddings(resized_image)
            
            if not face_embeddings:
                return JsonResponse({
                    'success': False,
                    'message': 'No clear face detected. Please upload a clearer image.'
                })
            
            # Get all person images from database
            all_person_images = PersonImage.objects.select_related('person').all()
            
            # Process each detected face
            detected_results = []
            unknown_faces = []
            
            for idx, face_embedding in enumerate(face_embeddings):
                # Find matching person
                matched_person, confidence = find_matching_person(
                    face_embedding,
                    all_person_images,
                    threshold=settings.FACE_RECOGNITION_TOLERANCE
                )
                
                if matched_person:
                    # Generate AI-powered recognition explanation
                    explanation = generate_recognition_explanation(matched_person, confidence)
                    
                    # Log detection
                    DetectionLog.objects.create(
                        person=matched_person,
                        confidence=confidence,
                        was_new_user=False
                    )
                    
                    detected_results.append({
                        'person_id': matched_person.id,
                        'name': matched_person.name,
                        'confidence': round(confidence * 100, 2),
                        'explanation': explanation
                    })
                else:
                    # Unknown face - store embedding for later registration
                    unknown_faces.append({
                        'face_index': idx,
                        'embedding': face_embedding
                    })
            
            # Determine response based on results
            if detected_results and not unknown_faces:
                # All faces recognized
                if len(detected_results) > 1:
                    group_explanation = generate_group_recognition_explanation(detected_persons=detected_results)
                    return JsonResponse({
                        'success': True,
                        'type': 'group',
                        'detected_persons': detected_results,
                        'group_message': group_explanation
                    })
                else:
                    return JsonResponse({
                        'success': True,
                        'type': 'single',
                        'detected_persons': detected_results
                    })
            
            elif unknown_faces:
                # Store ALL unknown face embeddings in session for sequential registration
                request.session['unknown_face_embeddings'] = [face['embedding'] for face in unknown_faces]
                request.session['current_unknown_index'] = 0
                request.session['total_unknown_faces'] = len(unknown_faces)
                
                # Get all existing persons for dropdown
                all_persons = Person.objects.all().values('id', 'name')
                
                # Also include any recognized faces
                return JsonResponse({
                    'success': True,
                    'type': 'unknown',
                    'detected_persons': detected_results,
                    'unknown_message': generate_unknown_message(),
                    'has_known_faces': len(detected_results) > 0,
                    'existing_persons': list(all_persons),
                    'unknown_count': len(unknown_faces),
                    'current_unknown_number': 1
                })
            
            else:
                return JsonResponse({
                    'success': False,
                    'message': 'Something went wrong processing your image.'
                })
        
        except Exception as e:
            return JsonResponse({
                'success': False,
                'message': f'Error processing image: {str(e)}'
            })
    
    return JsonResponse({
        'success': False,
        'message': 'Invalid request'
    })


@csrf_exempt
def save_new_person(request):
    """
    Save new person or add image to existing person
    """
    if request.method == 'POST':
        try:
            is_existing = request.POST.get('is_existing', 'false') == 'true'
            image_file = request.FILES.get('image')
            
            # Validate image
            if not image_file:
                return JsonResponse({
                    'success': False,
                    'message': 'Image is required'
                })
            
            # Get face embedding from session
            unknown_embeddings = request.session.get('unknown_face_embeddings', [])
            current_index = request.session.get('current_unknown_index', 0)
            
            if unknown_embeddings and current_index < len(unknown_embeddings):
                face_embedding = unknown_embeddings[current_index]
            else:
                # Generate new embedding from uploaded image
                face_embedding = generate_face_embedding(image_file)
                
                if not face_embedding:
                    return JsonResponse({
                        'success': False,
                        'message': 'Could not detect face in image'
                    })
            
            if is_existing:
                # Add image to existing person
                person_id = request.POST.get('existing_person_id')
                
                if not person_id:
                    return JsonResponse({
                        'success': False,
                        'message': 'Please select a person'
                    })
                
                try:
                    person = Person.objects.get(id=person_id)
                except Person.DoesNotExist:
                    return JsonResponse({
                        'success': False,
                        'message': 'Selected person not found'
                    })
                
                # Create new PersonImage for existing person
                PersonImage.objects.create(
                    person=person,
                    image=image_file,
                    embedding=face_embedding
                )
                
                message = f'New image added for {person.name}. Now AI will recognize them even better!'
                
            else:
                # Create new person
                name = request.POST.get('name')
                
                # Validate inputs
                if not name:
                    return JsonResponse({
                        'success': False,
                        'message': 'Name is required'
                    })
                
                # Check if person with same name exists
                if Person.objects.filter(name=name).exists():
                    return JsonResponse({
                        'success': False,
                        'message': f'A person named {name} already exists. Please select from existing persons.'
                    })
                
                # Create new person
                person = Person.objects.create(
                    name=name,
                )
                
                # Create PersonImage
                PersonImage.objects.create(
                    person=person,
                    image=image_file,
                    embedding=face_embedding
                )
                
            # Log as new user
            DetectionLog.objects.create(
                person=person,
                confidence=1.0,
                was_new_user=True
            )
            
            # Check if there are more unknown faces to register
            total_unknown = request.session.get('total_unknown_faces', 0)
            current_index = request.session.get('current_unknown_index', 0)
            
            if total_unknown > 1 and current_index < total_unknown - 1:
                # Move to next unknown face
                request.session['current_unknown_index'] = current_index + 1
                next_number = current_index + 2
                
                return JsonResponse({
                    'success': True,
                    'message': f'{person.name} added successfully!',
                    'person_id': person.id,
                    'has_more_unknown': True,
                    'next_unknown_number': next_number,
                    'total_unknown': total_unknown
                })
            else:
                # All unknown faces registered - clear session
                if 'unknown_face_embeddings' in request.session:
                    del request.session['unknown_face_embeddings']
                if 'current_unknown_index' in request.session:
                    del request.session['current_unknown_index']
                if 'total_unknown_faces' in request.session:
                    del request.session['total_unknown_faces']
                
                return JsonResponse({
                    'success': True,
                    'message': f'All done! {person.name} was the last person to register. 😈',
                    'person_id': person.id,
                    'has_more_unknown': False
                })
        
        except Exception as e:
            return JsonResponse({
                'success': False,
                'message': f'Error saving person: {str(e)}'
            })
    
    return JsonResponse({
        'success': False,
        'message': 'Invalid request'
    })



