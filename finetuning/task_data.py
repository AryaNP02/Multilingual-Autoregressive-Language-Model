import os
import random
from tqdm import tqdm

TEMPLATES = {
    "fraction_to_decimal": {
        "en": [
            "Convert the fraction {num}/{den} to a decimal.",
            "What is the decimal value of {num}/{den}?",
            "Express {num}/{den} as a decimal.",
            "Turn {num}/{den} into a decimal number.",
            "Write {num}/{den} in decimal form.",
            "What is {num}/{den} in decimal notation?",
            "Find the decimal equivalent of the fraction {num}/{den}.",
            "What does {num}/{den} look like as a decimal?",
            "Calculate the decimal for {num}/{den}.",
            "Show the decimal version of {num}/{den}.",
            "I need to change {num}/{den} into its decimal form."
        ],
        "hi": [
            "भिन्न {num}/{den} को दशमलव में बदलें।",
            "{num}/{den} का दशमलव रूप क्या है?",
            "{num}/{den} को दशमलव रूप में लिखें।",
            "{num}/{den} को दशमलव संख्या में बदलें।",
            "{num}/{den} का दशमलव मान बताइए।",
            "कृपया {num}/{den} को दशमलव में परिवर्तित करें।",
            "{num}/{den} का दशमलव समतुल्य क्या है?",
            "{num}/{den} को दशमलव में व्यक्त करें।",
            "{num}/{den} को दशमलव अंकन में दर्शाएं।",
            "यह भिन्न {num}/{den} है, इसका दशमलव क्या होगा?",
            "{num}/{den} का दशमलव स्वरूप प्रदान करें।"
        ],
        "bho": [
            "भिन्न {num}/{den} के दशमलव बताईं।",
            "{num}/{den} के दशमलव रूप बताईं।",
            "{num}/{den} के दशमलव लिखीं।",
            "{num}/{den} क दशमलव मान बताईं।",
            "भिन्न {num}/{den} के दशमलव रूप में लिखीं।"
        ],
    },
    "exponent": {
        "en": [
            "What is {base} to the power of {exp}?",
            "Calculate {base} raised to {exp}.",
            "Find the value of {base}^{exp}.",
            "What number do you get if you raise {base} to {exp}?",
            "Evaluate {base} power {exp}.",
            "Solve for {base} to the power of {exp}.",
            "What does {base}^{exp} equal?",
            "Find {base} with an exponent of {exp}.",
            "Determine the value of {base} taken to the power of {exp}.",
            "Compute the result of {base} to the {exp}th power.",
            "I need to find out what {base} raised to the power of {exp} is."
        ],
        "hi": [
            "{base} की घात {exp} क्या है?",
            "{base} को {exp} घात तक बढ़ाने पर क्या मिलेगा?",
            "{base}^{exp} का मान निकालें।",
            "{base} की शक्ति {exp} का मान क्या है?",
            "{base} को {exp} घात तक उठाने पर मान बताइए।",
            "आधार {base} है और घातांक {exp} है, परिणाम क्या है?",
            "{exp} के घातांक के साथ {base} का पता लगाएं।",
            "{base} को {exp} घात तक ले जाने पर मान निर्धारित करें।",
            "{base}^{exp} किसके बराबर है?",
            "मुझे यह जानना है कि {base} की घात {exp} क्या है।",
            "{base} की घात {exp} का हल निकालें।"
        ],
        "bho": [
            "{base} के घात {exp} कऽ मान बताईं।",
            "{base} क {exp} घात निकालल जाय।",
            "{base}^{exp} कऽ मान बताईं।",
            "{base} के {exp} घात कऽ हिसाब लगाईं।",
            "{base} के घात {exp} से का होई?",
        ],
    },
}

def generate_fraction_data(lang, n_samples=10000):
    data = []
    for _ in tqdm(range(n_samples), desc=f"Fractions→Decimals [{lang}]"):
        den = random.randint(1, 50)
        num = random.randint(1, 50)
        frac = num / den
        template = random.choice(TEMPLATES["fraction_to_decimal"][lang])
        q = template.format(num=num, den=den)
        a = str(round(frac, 4))
        data.append((q, a))
    return data

def generate_exponent_data(lang, n_samples=10000):
    data = []
    for _ in tqdm(range(n_samples), desc=f"Exponents [{lang}]"):
        base = random.randint(1, 50)
        exp = random.randint(1, 50)
        result = base ** exp
        template = random.choice(TEMPLATES["exponent"][lang])
        q = template.format(base=base, exp=exp)
        a = str(result)
        data.append((q, a))
    return data

def save_dataset(data, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for q, a in data:
            f.write(q + "\t" + a + "\n")

for lang in ["en", "hi", "bho"]:
    n_samples = 12000
    if lang == "bho":
        n_samples = 6000

    frac_data = generate_fraction_data(lang, n_samples)
    exp_data = generate_exponent_data(lang, n_samples)    

    save_dataset(frac_data, f"tasks/FT97_{lang}.txt")
    save_dataset(exp_data, f"tasks/FT100_{lang}.txt")
