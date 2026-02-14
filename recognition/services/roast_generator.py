import random

def generate_unknown_message():
    """
    Message for unknown face
    """
    messages = [
        "AI Doesn't Know You Yet 😏",
        "New Face Alert! 🚨",
        "Unknown Human Detected! 🤔",
        "First Time Here? Let's Fix That! 👋",
    ]
    return random.choice(messages)