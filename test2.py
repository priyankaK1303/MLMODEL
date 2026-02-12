import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------
# Load recipe data
# ------------------------------
with open("recipes.json", "r") as f:
    recipe_data = json.load(f)


# ------------------------------
# Prepare alias list
# ------------------------------
texts = []
recipe_keys = []

for recipe_key, recipe_info in recipe_data.items():
    for alias in recipe_info["aliases"]:
        texts.append(alias.lower())
        recipe_keys.append(recipe_key)


# ------------------------------
# TF-IDF Vectorizer
# ------------------------------
vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 5)
)

vectors = vectorizer.fit_transform(texts)


# ------------------------------
# Prediction using cosine similarity
# ------------------------------
def predict_recipe(user_input, threshold=0.3):
    user_vec = vectorizer.transform([user_input.lower()])
    similarity_scores = cosine_similarity(user_vec, vectors)[0]

    best_index = np.argmax(similarity_scores)
    best_score = similarity_scores[best_index]
    recipe_key = recipe_keys[best_index]

    if best_score < threshold:
        return None, best_score

    return recipe_key, best_score


# ------------------------------
# Variant Retrieval
# ------------------------------
def get_recipe_variant(data, recipe_key, condition):
    if recipe_key not in data:
        return None, None

    variants = data[recipe_key]["variants"]

    if condition in variants:
        return variants[condition], "condition-specific"
    elif "default" in variants:
        return variants["default"], "default"
    else:
        return None, None


# ------------------------------
# Main
# ------------------------------
def main():
    print("\n=== Recipe Recommendation System ===")

    user_input = input("Enter recipe name: ").strip()
    condition = input("Enter condition (diabetes / heart / default): ").strip().lower()

    if len(user_input) < 2:
        print("Please enter a longer recipe name.")
        return

    recipe_key, confidence = predict_recipe(user_input)

    if recipe_key is None:
        print("\nNo confident recipe match found.")
        print(f"Similarity score: {confidence:.2f}")
        return

    variant, variant_type = get_recipe_variant(recipe_data, recipe_key, condition)

    print("\n--- RESULT ---")
    print("Predicted Recipe:", recipe_key)
    print(f"Similarity Score: {confidence:.2f}")
    print(f"Variant Used: {variant_type}")

    if variant:
        print("\nIngredients:")
        for ing in variant["ingredients"]:
            print(f"- {ing['name']} ({ing['qty']})")

        print("\nInstructions:")
        for step in variant["instructions"]:
            print(f"- {step}")
    else:
        print("No recipe available for this condition.")


if __name__ == "__main__":
    main()
