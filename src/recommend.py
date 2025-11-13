# src/recommend.py
RECOMMENDATIONS = {
    "round": ["rectangular", "square", "wayfarer"],
    "square": ["round", "oval", "aviator"],
    "oval": ["aviator", "cat-eye", "wayfarer"],
    "heart": ["oval", "rimless", "cat-eye"],
    "diamond": ["oval", "rimless", "cat-eye"],
    "oblong": ["round", "aviator", "wayfarer"]
}

def recommend_for_shape(shape):
    return RECOMMENDATIONS.get(shape, ["aviator", "wayfarer"])
