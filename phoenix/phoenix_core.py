"""
Phoenix Voice Assistant Module
The AI voice bot that activates with "Phoenix Rise"
"""

PHOENIX_COMMAND_MAP = {
    # Perceptron triggers
    "perceptron": "perceptron",
    "single layer": "perceptron",
    "multilayer": "perceptron",
    "mlp": "perceptron",
    "neuron": "perceptron",
    "classification": "perceptron",

    # Forward prop triggers
    "forward": "forward_prop",
    "forward propagation": "forward_prop",
    "forward pass": "forward_prop",
    "activation": "forward_prop",
    "feedforward": "forward_prop",
    "layers": "forward_prop",

    # Backward prop triggers
    "backward": "backward_prop",
    "backpropagation": "backward_prop",
    "back propagation": "backward_prop",
    "backprop": "backward_prop",
    "gradient": "backward_prop",
    "training": "backward_prop",
    "loss": "backward_prop",

    # Sentiment triggers
    "sentiment": "sentiment_rnn",
    "rnn": "sentiment_rnn",
    "text analysis": "sentiment_rnn",
    "emotion": "sentiment_rnn",
    "language": "sentiment_rnn",
    "sentence": "sentiment_rnn",
    "words": "sentiment_rnn",

    # Vision triggers
    "vision": "opencv_hub",
    "image": "opencv_hub",
    "filter": "opencv_hub",
    "edge detection": "opencv_hub",
    "opencv": "opencv_hub",
    "camera": "opencv_hub",
    "picture": "opencv_hub",
    "photo": "opencv_hub",

    # CNN triggers
    "cnn": "cnn_visualizer",
    "convolutional": "cnn_visualizer",
    "feature map": "cnn_visualizer",
    "convolution": "cnn_visualizer",
    "architecture": "cnn_visualizer",

    # Loss/optimizer triggers
    "optimizer": "loss_optimizers",
    "adam": "loss_optimizers",
    "gradient descent": "loss_optimizers",
    "sgd": "loss_optimizers",
    "mean squared": "loss_optimizers",
    "cross entropy": "loss_optimizers",
}

MODULE_INFO = {
    "perceptron": {
        "name": "Perceptron Lab",
        "description": "Single and multi-layer perceptrons, decision boundaries, training animations.",
        "icon": "🧠",
    },
    "forward_prop": {
        "name": "Forward Propagation",
        "description": "Visualize how data flows through neural network layers with activation functions.",
        "icon": "⚡",
    },
    "backward_prop": {
        "name": "Backpropagation Explorer",
        "description": "Understand gradient flow, chain rule, and weight updates during training.",
        "icon": "🔄",
    },
    "sentiment_rnn": {
        "name": "Sentiment RNN",
        "description": "Analyze text sentiment using recurrent neural networks and word embeddings.",
        "icon": "💬",
    },
    "opencv_hub": {
        "name": "Computer Vision Hub",
        "description": "Apply CNN filters, edge detection, and visualize feature maps on images.",
        "icon": "👁️",
    },
    "cnn_visualizer": {
        "name": "CNN Architecture Visualizer",
        "description": "Build CNN pipelines and visualize feature maps layer by layer.",
        "icon": "🔭",
    },
    "loss_optimizers": {
        "name": "Loss & Optimizers",
        "description": "Compare loss functions and optimizer paths on complex loss landscapes.",
        "icon": "📉",
    },
}


def match_command(text: str) -> str | None:
    """Return module key from voice command text, or None."""
    text_lower = text.lower()
    for keyword, module in PHOENIX_COMMAND_MAP.items():
        if keyword in text_lower:
            return module
    return None


def is_wake_word(text: str) -> bool:
    t = text.lower().strip()
    return "phoenix" in t and ("rise" in t or "wake" in t or "start" in t or "hey" in t)


def wants_example(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["example", "show me", "demonstrate", "demo", "sample"])


def wants_explanation(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["explain", "what is", "tell me", "describe", "theory", "how does"])


PHOENIX_RESPONSES = {
    "wake": [
        "Phoenix is awake, Sir. Neural Network Lab at your command. What shall we explore today?",
        "I am Phoenix, rising from the code. Ready to illuminate the depths of neural networks. Speak your command.",
        "Phoenix online, Sir. All neural network modules are loaded and ready. What would you like to discover?",
        "Greetings! Phoenix has awakened. The Neural Network Lab is fully operational. How may I assist you?",
    ],
    "open_module": [
        "Navigating to {module_name} now, Sir.",
        "Opening {module_name} for you.",
        "Launching {module_name}. Prepare to explore.",
        "Bringing up {module_name} now, Sir. Let's dive in.",
    ],
    "example": [
        "Certainly! Loading a live example in {module_name} with full step-by-step explanation.",
        "Of course, Sir. Preparing a demonstration with commentary.",
        "Activating example mode in {module_name}. Watch and learn.",
    ],
    "explain": [
        "Allow me to explain {module_name} in depth. Opening the theory section.",
        "Excellent question, Sir. Here is a comprehensive explanation.",
        "I will illuminate this concept for you now.",
    ],
    "not_found": [
        "I didn't quite catch that, Sir. Could you specify which neural network topic you'd like to explore? Options include: perceptron, backpropagation, CNN, sentiment analysis, and more.",
        "Hmm, that command wasn't recognized. Try saying something like 'show me perceptron' or 'explain backpropagation', Sir.",
        "Command unclear. Please mention a topic — perceptron, forward propagation, CNN, sentiment, vision, or optimizers.",
    ],
    "sleep": [
        "Going dormant, Sir. Say 'Phoenix Rise' when you need me again.",
        "Phoenix returning to standby. The lab remains at your service.",
    ]
}

import random

def get_response(response_type: str, **kwargs) -> str:
    templates = PHOENIX_RESPONSES.get(response_type, PHOENIX_RESPONSES["not_found"])
    template = random.choice(templates)
    return template.format(**kwargs)