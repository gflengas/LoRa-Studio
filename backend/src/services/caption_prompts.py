"""Subject formatting and identity-preserving caption prompts for local LoRA training."""
import re


_KEY_VALUE_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*\s*:")
_ETHNICITY_LABELS = {
    "asian": "Asian",
    "black": "Black",
    "hispanic": "Hispanic",
    "white": "white",
    "middleeastern": "Middle Eastern",
}


def _article(phrase):
    return "an" if re.match(r"^[aeiou]", phrase.strip(), re.IGNORECASE) else "a"


def _parse_characteristics(raw):
    text = (raw or "").strip()
    if not text:
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts or not all(_KEY_VALUE_RE.match(part) for part in parts):
        return None
    parsed = {}
    for part in parts:
        key, _, value = part.partition(":")
        val = value.strip()
        if val:
            parsed[key.strip().lower()] = val
    return parsed or None


def format_subject_description(subject_type, characteristics=""):
    """Turn structured characteristics or free text into clean natural-language prose."""
    raw = (characteristics or "").strip()
    parsed = _parse_characteristics(raw)

    if subject_type == "human":
        if parsed is None:
            if not raw:
                return "a person"
            if re.match(r"^(?:a|an|the)\s+", raw, re.IGNORECASE):
                return raw
            return f"a person, {raw}"
        age = parsed.get("age", "").strip()
        ethnicity = _ETHNICITY_LABELS.get(parsed.get("ethnicity", "").lower(), "")
        gender_val = parsed.get("gender", "").lower()
        noun = {"male": "man", "female": "woman"}.get(gender_val, "person")
        adjectives = []
        if age:
            adjectives.append(f"{age}-year-old" if age.isdigit() else age)
        if ethnicity:
            adjectives.append(ethnicity)
        head = " ".join([*adjectives, noun])
        phrase = f"{_article(head)} {head}"
        traits = []
        eye_color = parsed.get("eyecolor", "").strip()
        if eye_color:
            traits.append(f"{eye_color.lower()} eyes")
        body_type = parsed.get("bodytype", "").strip()
        if body_type:
            traits.append(f"{_article(body_type)} {body_type.lower()} build")
        if traits:
            phrase += " with " + " and ".join(traits)
        return phrase

    if subject_type == "pet":
        if parsed is None:
            if not raw:
                return "a pet"
            if re.match(r"^(?:a|an|the)\s+", raw, re.IGNORECASE):
                return raw
            return f"a pet, {raw}"
        species = parsed.get("species", "").strip() or "pet"
        color = parsed.get("color", "").strip()
        trait = parsed.get("distinctivetrait", "").strip()
        head = f"{color.lower()} {species.lower()}" if color else species.lower()
        phrase = f"{_article(head)} {head}"
        if trait:
            phrase += f" with {trait.lower()}"
        return phrase

    if subject_type == "item":
        if parsed is None:
            if not raw:
                return "an object"
            if re.match(r"^(?:a|an|the)\s+", raw, re.IGNORECASE):
                return raw
            return f"{_article(raw)} {raw}"
        purpose = parsed.get("purpose", "").strip()
        if not purpose:
            return "an object"
        return f"{_article(purpose)} {purpose.lower()}"

    raise ValueError("Invalid type. Choose 'human', 'pet', or 'item'.")


def description_prompt(token, subject_type, infos):
    subject = format_subject_description(subject_type, infos)
    anchor = f"{token}, {subject}"
    if subject_type == "human":
        return (
            "Write a concise, objective 2-4 sentence photo caption for LoRA identity training.\n"
            f'Start the caption with: "A photo of {anchor}"\n'
            f"Focus ONLY on variable scene elements so permanent identity stays bound to {token}:\n"
            "1. Framing and camera angle (close-up, medium shot, full body, front view, 3/4 view, profile)\n"
            "2. Expression, gaze direction, and posture or pose\n"
            "3. Clothing, accessories, and objects held\n"
            "4. Lighting, setting, and background\n"
            "Do NOT describe permanent facial structure (face shape, cheekbones, nose, jawline, skin tone, eye shape) or body build beyond the starting phrase.\n"
            "Output only the caption text as a single paragraph."
        )
    if subject_type == "pet":
        return (
            "Write a concise, objective 2-4 sentence photo caption for LoRA subject training.\n"
            f'Start the caption with: "A photo of {anchor}"\n'
            f"Focus ONLY on variable scene elements so the pet's identity stays bound to {token}:\n"
            "1. Framing and camera angle\n"
            "2. Pose, action, and expression or demeanor\n"
            "3. Collar, accessories, or nearby objects\n"
            "4. Lighting, setting, and background\n"
            "Do NOT over-describe permanent breed features, fur color, or markings beyond the starting phrase.\n"
            "Output only the caption text as a single paragraph."
        )
    if subject_type == "item":
        return (
            "Write a concise, objective 2-4 sentence photo caption for LoRA object training.\n"
            f'Start the caption with: "A photo of {anchor}"\n'
            f"Focus ONLY on variable scene elements so the object's identity stays bound to {token}:\n"
            "1. Framing, camera angle, and distance\n"
            "2. Placement, surface, or how it is held or used\n"
            "3. Lighting, reflections, and shadows\n"
            "4. Surrounding environment and background\n"
            "Do NOT over-describe the object's fixed shape, material, or permanent design beyond the starting phrase.\n"
            "Output only the caption text as a single paragraph."
        )
    raise ValueError("Invalid type. Choose 'human', 'pet', or 'item'.")
