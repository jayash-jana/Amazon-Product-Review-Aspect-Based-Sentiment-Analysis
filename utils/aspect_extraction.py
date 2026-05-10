ASPECT_KEYWORDS = {
    'Battery': ['battery', 'charge', 'power'],
    'Display': ['display', 'screen'],
    'Camera': ['camera', 'photo'],
    'Delivery': ['delivery', 'shipping', 'package'],
    'Performance': ['performance', 'speed', 'processor'],
    'Sound': ['sound', 'audio', 'speaker']
}


def extract_aspects(text):

    aspects_found = []

    text = text.lower()

    for aspect, keywords in ASPECT_KEYWORDS.items():

        for keyword in keywords:

            if keyword in text:
                aspects_found.append(aspect)
                break

    return aspects_found


if __name__ == "__main__":

    sample_text = "Battery drains fast but display is excellent"

    aspects = extract_aspects(sample_text)

    print("Extracted Aspects:")
    print(aspects)
    