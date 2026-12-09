"""Small JSON-shape helpers shared by VLM TOC/destination readers."""


def objects(value):
    """Object-valued members of a model's optional array."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def strings(value):
    """A printed value returned as a string or an array of strings."""
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []
