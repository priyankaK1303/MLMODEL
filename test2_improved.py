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
# Extract all available conditions
# ------------------------------
def get_all_available_conditions(data):
    """Extract all unique condition variants from the recipe data."""
    conditions = set()
    for recipe_info in data.values():
        conditions.update(recipe_info["variants"].keys())
    return sorted(conditions)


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
def predict_recipe(user_input, threshold=0.3, top_n=3):
    """
    Predict recipe with support for multiple matches.
    
    Args:
        user_input: User's recipe search query
        threshold: Minimum similarity threshold
        top_n: Number of top matches to return
    
    Returns:
        List of tuples (recipe_key, score) sorted by score
    """
    user_vec = vectorizer.transform([user_input.lower()])
    similarity_scores = cosine_similarity(user_vec, vectors)[0]

    # Get top N indices
    top_indices = np.argsort(similarity_scores)[-top_n:][::-1]
    
    results = []
    for idx in top_indices:
        score = similarity_scores[idx]
        if score >= threshold:
            results.append((recipe_keys[idx], score))
    
    return results


# ------------------------------
# Variant Retrieval
# ------------------------------
def get_recipe_variant(data, recipe_key, condition):
    """Get recipe variant for a specific condition."""
    if recipe_key not in data:
        return None, None

    variants = data[recipe_key]["variants"]

    if condition in variants:
        return variants[condition], "condition-specific"
    elif "default" in variants:
        return variants[condition], "default"
    else:
        return None, None


# ------------------------------
# Display condition menu
# ------------------------------
def display_condition_menu(available_conditions):
    """Display a numbered menu of available conditions."""
    print("\n" + "="*50)
    print("AVAILABLE HEALTH CONDITIONS / DIETARY PREFERENCES")
    print("="*50)
    
    for i, condition in enumerate(available_conditions, 1):
        # Format condition name for better readability
        display_name = condition.replace("_", " ").title()
        print(f"{i:2d}. {display_name}")
    
    print("="*50)


# ------------------------------
# Get user condition choice
# ------------------------------
def get_condition_choice(available_conditions):
    """Get user's condition choice with validation."""
    display_condition_menu(available_conditions)
    
    while True:
        choice = input(f"\nSelect a condition (1-{len(available_conditions)}) or type condition name: ").strip()
        
        # Check if user entered a number
        if choice.isdigit():
            choice_num = int(choice)
            if 1 <= choice_num <= len(available_conditions):
                return available_conditions[choice_num - 1]
            else:
                print(f"❌ Please enter a number between 1 and {len(available_conditions)}")
        else:
            # Check if user typed the condition name
            normalized_input = choice.lower().replace(" ", "_")
            if normalized_input in available_conditions:
                return normalized_input
            else:
                print(f"❌ Invalid condition. Please try again.")


# ------------------------------
# Display recipe matches
# ------------------------------
def display_recipe_matches(matches):
    """Display multiple recipe matches for user selection."""
    print("\n" + "="*50)
    print("RECIPE MATCHES FOUND")
    print("="*50)
    
    for i, (recipe_key, score) in enumerate(matches, 1):
        display_name = recipe_key.replace("_", " ").title()
        print(f"{i}. {display_name} (Confidence: {score:.2%})")
    
    print("="*50)


# ------------------------------
# Get recipe choice
# ------------------------------
def get_recipe_choice(matches):
    """Get user's recipe choice from matches."""
    if len(matches) == 1:
        return matches[0][0]
    
    display_recipe_matches(matches)
    
    while True:
        choice = input(f"\nSelect a recipe (1-{len(matches)}): ").strip()
        
        if choice.isdigit():
            choice_num = int(choice)
            if 1 <= choice_num <= len(matches):
                return matches[choice_num - 1][0]
            else:
                print(f"❌ Please enter a number between 1 and {len(matches)}")
        else:
            print("❌ Please enter a valid number.")


# ------------------------------
# Display recipe details
# ------------------------------
def display_recipe(recipe_key, variant, variant_type, confidence):
    """Display recipe details in a formatted way."""
    print("\n" + "="*60)
    print("🍽️  RECIPE DETAILS")
    print("="*60)
    
    recipe_name = recipe_key.replace("_", " ").title()
    print(f"📌 Recipe: {recipe_name}")
    print(f"🎯 Confidence: {confidence:.2%}")
    print(f"🏷️  Variant: {variant_type.replace('_', ' ').title()}")
    
    if variant:
        print("\n" + "-"*60)
        print("📋 INGREDIENTS:")
        print("-"*60)
        for ing in variant["ingredients"]:
            print(f"  • {ing['name']} — {ing['qty']}")
        
        print("\n" + "-"*60)
        print("👨‍🍳 INSTRUCTIONS:")
        print("-"*60)
        for i, step in enumerate(variant["instructions"], 1):
            if step.startswith("**"):
                print(f"\n{step}")
            else:
                print(f"{step}")
    else:
        print("\n❌ No recipe available for this condition.")
    
    print("="*60)


# ------------------------------
# Main
# ------------------------------
def main():
    print("\n" + "🍳"*25)
    print("   RECIPE RECOMMENDATION SYSTEM")
    print("🍳"*25)
    
    # Get all available conditions
    available_conditions = get_all_available_conditions(recipe_data)
    
    # Get recipe name from user
    print("\n📝 Step 1: Enter Recipe Name")
    print("-"*50)
    user_input = input("Enter recipe name: ").strip()
    
    if len(user_input) < 2:
        print("❌ Please enter a longer recipe name.")
        return
    
    # Predict recipe
    matches = predict_recipe(user_input, threshold=0.3, top_n=5)
    
    if not matches:
        print("\n❌ No confident recipe match found.")
        print("💡 Try using different keywords or check spelling.")
        return
    
    # Automatically select the highest-scoring recipe
    recipe_key = matches[0][0]  # First match has highest score
    confidence = matches[0][1]
    
    # Show what was matched
    recipe_name = recipe_key.replace("_", " ").title()
    print(f"\n✅ Matched Recipe: {recipe_name} (Confidence: {confidence:.2%})")
    
    # Get user's condition choice
    print("\n📝 Step 2: Select Health Condition / Dietary Preference")
    print("-"*50)
    condition = get_condition_choice(available_conditions)
    
    # Get recipe variant
    variant, variant_type = get_recipe_variant(recipe_data, recipe_key, condition)
    
    # Display results
    display_recipe(recipe_key, variant, variant_type, confidence)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
