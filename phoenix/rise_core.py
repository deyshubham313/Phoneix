"""
Rise AI Core - ModelOps Workspace
Voice assistant command routing and response generation.
"""

import random

RISE_COMMAND_MAP = {
    # Perceptron
    "perceptron": "perceptron",
    "single layer": "perceptron",
    "multilayer": "perceptron",
    "mlp": "perceptron",
    "neuron": "perceptron",
    "classification": "perceptron",

    # Forward prop
    "forward": "forward_prop",
    "forward propagation": "forward_prop",
    "forward pass": "forward_prop",
    "activation": "forward_prop",
    "feedforward": "forward_prop",
    "layers": "forward_prop",

    # Backward prop
    "backward": "backward_prop",
    "backpropagation": "backward_prop",
    "back propagation": "backward_prop",
    "backprop": "backward_prop",
    "gradient": "backward_prop",
    "training": "backward_prop",

    # Sentiment RNN (legacy module)
    "sentiment": "sentiment_rnn",
    "text analysis": "sentiment_rnn",
    "emotion": "sentiment_rnn",

    # RNN sequence (new)
    "rnn": "rnn_sequence",
    "recurrent": "rnn_sequence",
    "sequence": "rnn_sequence",
    "time series": "rnn_sequence",
    "forecast": "rnn_sequence",
    "language model": "rnn_sequence",
    "character": "rnn_sequence",

    # Hopfield (new)
    "hopfield": "hopfield_network",
    "memory": "hopfield_network",
    "associative": "hopfield_network",
    "recall": "hopfield_network",
    "attractor": "hopfield_network",
    "pattern": "hopfield_network",
    "hebbian": "hopfield_network",

    # Vision
    "vision": "opencv_hub",
    "image": "opencv_hub",
    "filter": "opencv_hub",
    "edge detection": "opencv_hub",
    "opencv": "opencv_hub",
    "picture": "opencv_hub",
    "photo": "opencv_hub",

    # Vision AI (Hand/Face/Emotion)
    "hand": "hand_detection",
    "webcam": "hand_detection",
    "camera": "hand_detection",
    "gesture": "hand_detection",
    "face": "hand_detection",
    "emotion": "hand_detection",
    "landmark": "hand_detection",
    "mediapipe": "hand_detection",

    # CNN
    "cnn": "cnn_visualizer",
    "convolutional": "cnn_visualizer",
    "feature map": "cnn_visualizer",
    "convolution": "cnn_visualizer",
    "architecture": "cnn_visualizer",

    # Loss/optimizer
    "optimizer": "loss_optimizers",
    "adam": "loss_optimizers",
    "gradient descent": "loss_optimizers",
    "sgd": "loss_optimizers",
    "mean squared": "loss_optimizers",
    "cross entropy": "loss_optimizers",
    "loss": "loss_optimizers",
}

MODULE_INFO = {
    "perceptron": {
        "name": "Perceptron Lab",
        "description": "Single and multi-layer perceptrons, decision boundaries, and training animations.",
        "icon": "🧠",
        "tag": "Classic",
    },
    "forward_prop": {
        "name": "Forward Propagation",
        "description": "Visualize data flow through neural network layers with activation functions.",
        "icon": "⚡",
        "tag": "Core",
    },
    "backward_prop": {
        "name": "Backpropagation Explorer",
        "description": "Understand gradient flow, chain rule, and weight updates during training.",
        "icon": "🔄",
        "tag": "Core",
    },
    "rnn_sequence": {
        "name": "RNN Sequence Modeling",
        "description": "Real RNN with BPTT — char-level language models and time-series forecasting.",
        "icon": "🔁",
        "tag": "New",
    },
    "hopfield_network": {
        "name": "Hopfield Network",
        "description": "Associative memory via Hebbian learning and energy minimization.",
        "icon": "🔮",
        "tag": "New",
    },
    "hand_detection": {
        "name": "AI Vision Hub",
        "description": "Real-time webcam tracking for Hands, Faces, and Emotions using MediaPipe & face-api.js.",
        "icon": "👁️‍🗨️",
        "tag": "Vision",
    },
    "sentiment_rnn": {
        "name": "Sentiment Analysis",
        "description": "Analyze text sentiment with rule-based + RNN hybrid approach.",
        "icon": "💬",
        "tag": "NLP",
    },
    "opencv_hub": {
        "name": "Computer Vision Hub",
        "description": "Apply CNN filters, edge detection, and visualize feature maps on images.",
        "icon": "👁️",
        "tag": "Vision",
    },
    "cnn_visualizer": {
        "name": "CNN Architecture Visualizer",
        "description": "Build CNN pipelines and visualize feature maps layer by layer.",
        "icon": "🔭",
        "tag": "Deep",
    },
    "loss_optimizers": {
        "name": "Loss & Optimizers",
        "description": "Compare loss functions and optimizer paths on complex loss landscapes.",
        "icon": "📉",
        "tag": "Training",
    },
}


def match_command(text: str) -> str | None:
    text_lower = text.lower()
    for keyword, module in RISE_COMMAND_MAP.items():
        if keyword in text_lower:
            return module
    return None


def is_wake_word(text: str) -> bool:
    t = text.lower().strip()
    return "phoenix" in t or "fenix" in t


def wants_example(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["example", "show me", "demonstrate", "demo", "sample", "action"])


def wants_explanation(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ["explain", "what is", "tell me", "describe", "theory", "how does", "meaning"])


RISE_RESPONSES = {
    "wake": [
        "Phoenix is online. ModelOps Workspace fully loaded. What shall we explore?",
        "Phoenix active. Neural network systems initialized. Speak your command.",
        "Online and ready. How may I assist?",
        "Phoenix here. All AI modules are operational. What would you like to build today?",
    ],
    "open_module": [
        "Navigating to {module_name} now.",
        "Opening {module_name} for you.",
        "Launching {module_name}. Let's dive in.",
        "Bringing up {module_name}.",
    ],
    "example": [
        "Loading a live example in {module_name} with step-by-step walkthrough.",
        "Preparing a demonstration in {module_name}. Watch and learn.",
        "Activating example mode in {module_name}.",
    ],
    "explain": [
        "Opening the theory section for {module_name}.",
        "Here is a comprehensive explanation of {module_name}.",
        "Illuminating the concepts behind {module_name} now.",
    ],
    "explain_and_demo": [
        "Explaining and demonstrating {module_name} now.",
        "Loading theory and interactive examples for {module_name}.",
        "Let's dive into both the concepts and a live demo of {module_name}.",
    ],
    "not_found": [
        "Command not recognized. Try saying: 'open perceptron', 'explain backpropagation', or 'demonstrate RNN'.",
        "Hmm, I didn't catch that. Available modules include: RNN, Hopfield Network, Hand Detection, CNN, and more.",
        "Command unclear. Say something like 'show me RNN' or 'open Hopfield network'.",
    ],
    "sleep": [
        "Phoenix returning to standby. Say 'Phoenix' to reactivate.",
        "Going dormant. The workspace remains at your disposal.",
    ],
}


def get_response(response_type: str, **kwargs) -> str:
    templates = RISE_RESPONSES.get(response_type, RISE_RESPONSES["not_found"])
    template = random.choice(templates)
    return template.format(**kwargs)
