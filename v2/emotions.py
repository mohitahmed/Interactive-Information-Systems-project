"""Emotion definitions shared by model training and the bartender."""

# The 7 moods the bartender recognises (KDEF's expressions), in model output order.
EMOTIONS = ["afraid", "angry", "disgusted", "happy", "neutral", "sad", "surprised"]

# KDEF file-name codes -> emotion
KDEF_CODES = {
    "AF": "afraid",
    "AN": "angry",
    "DI": "disgusted",
    "HA": "happy",
    "NE": "neutral",
    "SA": "sad",
    "SU": "surprised",
}

# py-feat's 20 action units, in its output order
AU_COLUMNS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43",
]

# Furhat built-in gesture the bartender makes in reaction to each mood.
GESTURES = {
    "happy": "BigSmile",
    "neutral": "Smile",
    "sad": "ExpressSad",
    "angry": "Thoughtful",
    "afraid": "Nod",
    "surprised": "Surprise",
    "disgusted": "BrowFrown",
}

assert sorted(KDEF_CODES.values()) == EMOTIONS == sorted(GESTURES)
