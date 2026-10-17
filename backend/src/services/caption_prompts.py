"""Subject description prompts for local dataset captioning."""


def description_prompt(token, subject_type, infos):
    if subject_type == "human":
        prompt = """Provide a brief, objective description of the person in this image, focusing on:
1. Face: shape, distinctive features, expression
2. Body type/build
3. Overall visual style/physique
Describe only clear, observable physical attributes relevant for image generation.
Start the description with: "A photo of {token}, {infos}" """
    elif subject_type == "pet":
        prompt = """Provide a brief, objective description of the pet in this image, focusing on:
1. Species and breed (if identifiable)
2. Size and physical build
3. Distinctive markings, fur texture, or color
4. Expression or demeanor (if observable)
Describe only clear, observable physical attributes relevant for image generation.
Start the description with: "A photo of {token}, {infos}" """
    elif subject_type == "item":
        prompt = """Provide a brief, objective description of the item in this image, focusing on:
1. Shape and size
2. Material and texture
3. Color and any distinctive features
Describe only clear, observable physical attributes relevant for image generation.
Start the description with: "A photo of {token}, a {infos}" """
    else:
        raise ValueError("Invalid type. Choose 'human', 'pet', or 'item'.")
    return prompt.format(token=token, infos=infos)
