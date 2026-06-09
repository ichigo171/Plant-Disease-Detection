"""
Plant Disease Detection — Disease Information Database
======================================================
Maps each class to disease description, symptoms, and treatment.
Keys match EXACT folder names from the Dataset directory.
"""

DISEASE_INFO = {
    "Apple___Apple_scab": {
        "disease": "Apple Scab",
        "crop": "Apple",
        "severity": "Moderate",
        "description": "A fungal disease caused by Venturia inaequalis that affects apple leaves and fruit.",
        "symptoms": [
            "Olive-green or brown spots on leaves",
            "Velvety or scabby lesions on fruit",
            "Premature leaf drop",
            "Distorted or cracked fruit"
        ],
        "treatment": [
            "Apply fungicides (captan, myclobutanil) during spring",
            "Remove and destroy fallen infected leaves",
            "Prune trees to improve air circulation",
            "Plant resistant apple varieties (Liberty, Enterprise)"
        ],
        "prevention": "Ensure good air circulation, avoid overhead watering, and apply preventive fungicides in early spring."
    },
    "Apple___Black_rot": {
        "disease": "Black Rot",
        "crop": "Apple",
        "severity": "High",
        "description": "A fungal disease caused by Botryosphaeria obtusa affecting fruit, leaves, and bark.",
        "symptoms": [
            "Brown, expanding lesions on leaves with purple margins",
            "Black, rotting areas on fruit (frogeye leaf spot)",
            "Cankers on branches and trunk",
            "Mummified fruit hanging on tree"
        ],
        "treatment": [
            "Prune and remove all dead wood and cankers",
            "Remove mummified fruit from trees",
            "Apply fungicides (captan, thiophanate-methyl)",
            "Maintain tree vigor through proper nutrition"
        ],
        "prevention": "Practice good sanitation, remove all sources of inoculum, and maintain overall tree health."
    },
    "Apple___Cedar_apple_rust": {
        "disease": "Cedar Apple Rust",
        "crop": "Apple",
        "severity": "Moderate",
        "description": "A fungal disease caused by Gymnosporangium juniperi-virginianae requiring both cedar and apple hosts.",
        "symptoms": [
            "Bright yellow-orange spots on upper leaf surface",
            "Small tube-like structures on leaf undersides",
            "Spots on fruit near the calyx end",
            "Premature leaf and fruit drop"
        ],
        "treatment": [
            "Apply fungicides (myclobutanil, triadimefon) at pink bud stage",
            "Remove nearby cedar/juniper trees (within 2 miles)",
            "Remove galls from cedars in early spring",
            "Plant rust-resistant varieties (Freedom, Liberty)"
        ],
        "prevention": "Separate apple and cedar plantings, use resistant varieties, and apply protective fungicides."
    },
    "Apple___healthy": {
        "disease": "Healthy",
        "crop": "Apple",
        "severity": "None",
        "description": "The apple plant is in healthy condition with no visible signs of disease.",
        "symptoms": ["No disease symptoms present", "Healthy green foliage", "Normal growth pattern"],
        "treatment": ["No treatment needed", "Continue regular maintenance", "Monitor for early signs of disease"],
        "prevention": "Maintain proper watering, nutrition, and regular inspection schedule."
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "disease": "Cercospora / Gray Leaf Spot",
        "crop": "Corn (Maize)",
        "severity": "Moderate to High",
        "description": "A fungal disease caused by Cercospora zeae-maydis, common in humid conditions.",
        "symptoms": [
            "Rectangular, gray to tan lesions on leaves",
            "Lesions run parallel to leaf veins",
            "Lower leaves affected first",
            "Significant yield loss in severe cases"
        ],
        "treatment": [
            "Apply foliar fungicides (strobilurin, triazole)",
            "Rotate crops (avoid continuous corn)",
            "Use resistant hybrids",
            "Tillage to bury infected crop residue"
        ],
        "prevention": "Crop rotation, use of resistant varieties, and timely fungicide application."
    },
    "Corn_(maize)___Common_rust_": {
        "disease": "Common Rust",
        "crop": "Corn (Maize)",
        "severity": "Low to Moderate",
        "description": "Caused by the fungus Puccinia sorghi, producing characteristic rust-colored pustules.",
        "symptoms": [
            "Small, circular to elongated reddish-brown pustules",
            "Pustules on both leaf surfaces",
            "Chlorotic halos around pustules",
            "Premature leaf death in severe cases"
        ],
        "treatment": [
            "Apply foliar fungicides if detected early",
            "Plant resistant hybrids",
            "Usually does not require treatment in temperate climates",
            "Scout fields regularly for early detection"
        ],
        "prevention": "Plant resistant hybrids and monitor fields during favorable weather conditions."
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "disease": "Northern Leaf Blight",
        "crop": "Corn (Maize)",
        "severity": "Moderate to High",
        "description": "Caused by the fungus Exserohilum turcicum, producing large cigar-shaped lesions.",
        "symptoms": [
            "Long, elliptical gray-green to tan lesions (1-6 inches)",
            "Lesions may coalesce and kill entire leaves",
            "Lower leaves affected first",
            "Can cause significant yield loss"
        ],
        "treatment": [
            "Apply fungicides at tasseling if warranted",
            "Use resistant hybrids with Ht genes",
            "Rotate crops and manage residue",
            "Scout fields beginning at V8 growth stage"
        ],
        "prevention": "Crop rotation, resistant varieties, and timely scouting for early detection."
    },
    "Corn_(maize)___healthy": {
        "disease": "Healthy",
        "crop": "Corn (Maize)",
        "severity": "None",
        "description": "The corn plant is in healthy condition with no visible signs of disease.",
        "symptoms": ["No disease symptoms", "Healthy green leaves", "Normal growth"],
        "treatment": ["No treatment needed", "Continue regular care"],
        "prevention": "Maintain proper irrigation, nutrition, and pest management."
    },
    "Pepper__bell___Bacterial_spot": {
        "disease": "Bacterial Spot",
        "crop": "Pepper (Bell)",
        "severity": "Moderate to High",
        "description": "Caused by Xanthomonas species, a common bacterial disease of peppers.",
        "symptoms": [
            "Small, water-soaked spots on leaves",
            "Spots turn brown with yellow halos",
            "Raised, scab-like lesions on fruit",
            "Premature leaf drop and sunscald"
        ],
        "treatment": [
            "Apply copper-based bactericides preventively",
            "Remove and destroy infected plants",
            "Avoid overhead irrigation",
            "Use pathogen-free seeds and transplants"
        ],
        "prevention": "Use certified disease-free seed, practice crop rotation, and avoid working in wet fields."
    },
    "Pepper__bell___healthy": {
        "disease": "Healthy",
        "crop": "Pepper (Bell)",
        "severity": "None",
        "description": "The bell pepper plant is healthy with no signs of disease.",
        "symptoms": ["No disease symptoms", "Vibrant green foliage", "Normal fruit development"],
        "treatment": ["No treatment needed", "Maintain regular care schedule"],
        "prevention": "Proper spacing, balanced nutrition, and regular monitoring."
    },
    "Potato___Early_blight": {
        "disease": "Early Blight",
        "crop": "Potato",
        "severity": "Moderate",
        "description": "Caused by Alternaria solani, one of the most common potato diseases worldwide.",
        "symptoms": [
            "Dark brown spots with concentric rings (target-like)",
            "Yellowing of leaves around spots",
            "Lower and older leaves affected first",
            "Dark, sunken lesions on tubers"
        ],
        "treatment": [
            "Apply fungicides (chlorothalonil, mancozeb) preventively",
            "Remove and destroy infected plant material",
            "Maintain adequate plant nutrition (especially nitrogen)",
            "Irrigate in the morning to allow leaf drying"
        ],
        "prevention": "Crop rotation (3+ years), proper spacing, and avoiding overhead irrigation."
    },
    "Potato___Late_blight": {
        "disease": "Late Blight",
        "crop": "Potato",
        "severity": "Critical",
        "description": "Caused by Phytophthora infestans - the disease responsible for the Irish Potato Famine.",
        "symptoms": [
            "Water-soaked, dark green to brown lesions on leaves",
            "White fuzzy growth on leaf undersides (in humid conditions)",
            "Rapid wilting and death of foliage",
            "Firm, brown rot in tubers"
        ],
        "treatment": [
            "Apply fungicides (metalaxyl, cymoxanil) immediately",
            "Destroy all infected plant material",
            "Harvest tubers in dry conditions",
            "Do NOT compost infected material"
        ],
        "prevention": "Use certified disease-free seed potatoes, scout regularly, and apply preventive fungicides."
    },
    "Potato___healthy": {
        "disease": "Healthy",
        "crop": "Potato",
        "severity": "None",
        "description": "The potato plant is in healthy condition.",
        "symptoms": ["No disease symptoms", "Healthy green foliage", "Normal tuber development"],
        "treatment": ["No treatment needed", "Continue standard care"],
        "prevention": "Proper hilling, balanced fertilization, and regular scouting."
    },
    "Tomato_Bacterial_spot": {
        "disease": "Bacterial Spot",
        "crop": "Tomato",
        "severity": "Moderate to High",
        "description": "Caused by multiple Xanthomonas species affecting leaves, stems, and fruit.",
        "symptoms": [
            "Small, dark, water-soaked spots on leaves",
            "Spots become angular with yellow halos",
            "Raised, scabby lesions on green fruit",
            "Defoliation in severe cases"
        ],
        "treatment": [
            "Apply copper-based sprays early in the season",
            "Remove infected plants and debris",
            "Use disease-free transplants",
            "Practice crop rotation (2-3 years)"
        ],
        "prevention": "Use pathogen-free seed, avoid overhead watering, and maintain good field hygiene."
    },
    "Tomato_Early_blight": {
        "disease": "Early Blight",
        "crop": "Tomato",
        "severity": "Moderate",
        "description": "Caused by Alternaria solani, producing characteristic target-spot lesions.",
        "symptoms": [
            "Dark brown concentric ring spots (bullseye pattern)",
            "Lower leaves affected first, progressing upward",
            "Yellowing and wilting of affected leaves",
            "Dark, leathery spots on fruit stem end"
        ],
        "treatment": [
            "Apply fungicides (chlorothalonil, copper) preventively",
            "Remove lower leaves touching the soil",
            "Mulch around plants to prevent soil splash",
            "Stake or cage plants for air circulation"
        ],
        "prevention": "Crop rotation, proper plant spacing, and avoid wetting foliage during irrigation."
    },
    "Tomato_Late_blight": {
        "disease": "Late Blight",
        "crop": "Tomato",
        "severity": "Critical",
        "description": "Caused by Phytophthora infestans, can destroy entire crops within days.",
        "symptoms": [
            "Large, water-soaked, irregularly shaped brown spots",
            "White mold growth on leaf undersides",
            "Greasy-looking dark lesions on stems",
            "Firm, brown rot on fruit"
        ],
        "treatment": [
            "Apply fungicides immediately upon detection",
            "Remove and destroy ALL infected plants",
            "Do not compost infected material",
            "Apply preventive fungicides in cool, wet weather"
        ],
        "prevention": "Monitor weather forecasts, avoid overhead irrigation, and use resistant varieties."
    },
    "Tomato_Leaf_Mold": {
        "disease": "Leaf Mold",
        "crop": "Tomato",
        "severity": "Moderate",
        "description": "Caused by Passalora fulva, primarily a greenhouse disease.",
        "symptoms": [
            "Pale green to yellow spots on upper leaf surface",
            "Olive-green to gray velvety growth on leaf undersides",
            "Affected leaves curl and wither",
            "Rarely affects fruit but can cause blossom drop"
        ],
        "treatment": [
            "Improve greenhouse ventilation",
            "Reduce humidity below 85%",
            "Apply fungicides if necessary",
            "Remove and destroy infected leaves"
        ],
        "prevention": "Maintain good air circulation, avoid high humidity, and use resistant varieties."
    },
    "Tomato_Septoria_leaf_spot": {
        "disease": "Septoria Leaf Spot",
        "crop": "Tomato",
        "severity": "Moderate",
        "description": "Caused by Septoria lycopersici, one of the most common tomato foliar diseases.",
        "symptoms": [
            "Small, circular spots with dark borders and gray centers",
            "Tiny dark specks (pycnidia) in spot centers",
            "Begins on lower leaves and moves upward",
            "Severe defoliation if untreated"
        ],
        "treatment": [
            "Apply fungicides (chlorothalonil, copper) at first sign",
            "Remove infected lower leaves",
            "Mulch to prevent soil splash",
            "Avoid working with wet plants"
        ],
        "prevention": "Crop rotation, adequate spacing, and avoiding overhead watering."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "disease": "Spider Mites (Two-spotted)",
        "crop": "Tomato",
        "severity": "Moderate",
        "description": "Infestation by Tetranychus urticae, tiny arachnids that feed on leaf tissue.",
        "symptoms": [
            "Tiny yellow or white stippling on leaves",
            "Fine webbing on leaf undersides",
            "Bronzing and drying of leaves",
            "Reduced fruit size and quality"
        ],
        "treatment": [
            "Spray with insecticidal soap or neem oil",
            "Release predatory mites (Phytoseiulus persimilis)",
            "Avoid broad-spectrum insecticides (they kill natural enemies)",
            "Increase humidity around plants"
        ],
        "prevention": "Regular monitoring, maintaining plant health, and encouraging natural predators."
    },
    "Tomato__Target_Spot": {
        "disease": "Target Spot",
        "crop": "Tomato",
        "severity": "Moderate",
        "description": "Caused by Corynespora cassiicola, producing concentric ring patterns on leaves.",
        "symptoms": [
            "Brown spots with concentric rings on leaves",
            "Spots may have yellow halos",
            "Can affect stems and fruit",
            "Premature defoliation"
        ],
        "treatment": [
            "Apply fungicides (chlorothalonil, mancozeb)",
            "Remove and destroy infected debris",
            "Improve air circulation around plants",
            "Rotate with non-solanaceous crops"
        ],
        "prevention": "Crop rotation, proper spacing, and good field sanitation."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "disease": "Yellow Leaf Curl Virus (TYLCV)",
        "crop": "Tomato",
        "severity": "Critical",
        "description": "A devastating viral disease transmitted by whiteflies (Bemisia tabaci).",
        "symptoms": [
            "Severe upward curling and cupping of leaves",
            "Yellowing of leaf margins",
            "Stunted plant growth",
            "Dramatically reduced fruit production"
        ],
        "treatment": [
            "Remove and destroy infected plants immediately",
            "Control whitefly populations (insecticides, sticky traps)",
            "Use reflective mulches to repel whiteflies",
            "No cure exists - focus on prevention"
        ],
        "prevention": "Use TYLCV-resistant varieties, control whiteflies, and use insect-proof netting."
    },
    "Tomato__Tomato_mosaic_virus": {
        "disease": "Tomato Mosaic Virus (ToMV)",
        "crop": "Tomato",
        "severity": "High",
        "description": "A highly contagious viral disease that can spread through contact and contaminated tools.",
        "symptoms": [
            "Mottled light and dark green pattern on leaves",
            "Leaf curling and distortion",
            "Stunted growth",
            "Reduced, malformed fruit with uneven ripening"
        ],
        "treatment": [
            "Remove and destroy infected plants",
            "Disinfect all tools with 10% bleach solution",
            "Wash hands thoroughly before handling plants",
            "No chemical treatment available"
        ],
        "prevention": "Use virus-free seed, disinfect tools, wash hands, and avoid tobacco products near plants."
    },
    "Tomato_healthy": {
        "disease": "Healthy",
        "crop": "Tomato",
        "severity": "None",
        "description": "The tomato plant is in excellent health with no signs of disease or pest damage.",
        "symptoms": ["No disease symptoms", "Deep green, vigorous foliage", "Normal fruit development"],
        "treatment": ["No treatment needed", "Continue regular maintenance"],
        "prevention": "Consistent watering, balanced fertilization, proper staking, and regular scouting."
    },
}


def get_disease_info(class_name: str) -> dict:
    """Get disease information for a predicted class."""
    return DISEASE_INFO.get(class_name, {
        "disease": class_name.replace("___", " - ").replace("_", " "),
        "crop": "Unknown",
        "severity": "Unknown",
        "description": "No information available for this class.",
        "symptoms": [],
        "treatment": [],
        "prevention": "Consult a local agricultural extension service."
    })


def get_severity_color(severity: str) -> str:
    """Return a CSS color for the severity level."""
    colors = {
        "None": "#2ecc71",
        "Low": "#27ae60",
        "Low to Moderate": "#f1c40f",
        "Moderate": "#f39c12",
        "Moderate to High": "#e67e22",
        "High": "#e74c3c",
        "Critical": "#c0392b",
    }
    return colors.get(severity, "#95a5a6")


if __name__ == "__main__":
    import config
    print(f"Disease database: {len(DISEASE_INFO)} entries\n")
    # Verify all class names match
    missing = [c for c in config.CLASS_NAMES if c not in DISEASE_INFO]
    extra = [c for c in DISEASE_INFO if c not in config.CLASS_NAMES]
    if missing:
        print(f"MISSING from disease_info: {missing}")
    if extra:
        print(f"EXTRA in disease_info: {extra}")
    if not missing and not extra:
        print("All 23 class names match perfectly!")
    for name, info in DISEASE_INFO.items():
        sev = info["severity"]
        print(f"  [{sev:^18s}] {info['crop']:>15s} - {info['disease']}")
