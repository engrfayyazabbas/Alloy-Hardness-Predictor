import os
import re
import pandas as pd
import requests

def download_data(url, output_path):
    """Downloads raw dataset and saves it locally."""
    print(f"Downloading dataset from {url}...")
    response = requests.get(url)
    response.raise_for_status()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(response.text)
    print(f"Raw data saved to {output_path}")

def parse_composition(comp_str, elements):
    """Parses chemical composition formula into individual element percentages."""
    # Fix the typo where 'H' was written instead of 'Hf'
    # The dataset contains "H10Mo10Nb40Re15V25", which should be "Hf10Mo10Nb40Re15V25"
    if comp_str.startswith("H10"):
        comp_str = comp_str.replace("H10", "Hf10", 1)
        
    pattern = re.compile(r'([A-Z][a-z]?)([0-9]*\.?[0-9]*)')
    matches = pattern.findall(comp_str)
    
    comp_dict = {el: 0.0 for el in elements}
    
    for elem, pct in matches:
        if not elem:
            continue
        if elem not in comp_dict:
            # If we encounter an unexpected element, we'll log it
            print(f"Warning: Unexpected element '{elem}' in composition '{comp_str}'")
            continue
        # If no number is specified, default to 1.0 (though this is rare in this dataset)
        val = float(pct) if pct != '' else 1.0
        comp_dict[elem] = val
        
    return pd.Series(comp_dict)

def preprocess_dataset(raw_path, cleaned_path):
    """Cleans, parses, and normalizes the alloy composition and hardness data."""
    print("Loading raw dataset...")
    df = pd.read_csv(raw_path)
    
    # 1. Drop rows with missing Vickers Hardness values
    print(f"Initial rows: {len(df)}")
    df = df.dropna(subset=['V_Hardness_response'])
    print(f"Rows after dropping missing hardness: {len(df)}")
    
    # 2. Drop the 'TZM' row since it's a name, not a formula
    df = df[df['Composition'] != 'TZM']
    print(f"Rows after dropping 'TZM': {len(df)}")
    
    # 3. Define the list of expected elements for Refractory High Entropy Alloys
    elements = ['Al', 'Cr', 'Hf', 'Mo', 'Nb', 'Re', 'Ta', 'Ti', 'V', 'W', 'Zr']
    
    # 4. Parse compositions into separate element columns
    print("Parsing compositions...")
    parsed_compositions = df['Composition'].apply(lambda x: parse_composition(x, elements))
    
    # Concatenate the parsed elements with the original dataset
    df = pd.concat([df, parsed_compositions], axis=1)
    
    # 5. Normalize composition columns so they sum to exactly 100%
    print("Normalizing element percentages to sum to 100%...")
    element_sums = df[elements].sum(axis=1)
    
    # If the sum of parsed elements is 0, we shouldn't divide by 0
    zero_sums = df[element_sums == 0]
    if len(zero_sums) > 0:
        print(f"Warning: {len(zero_sums)} rows have a composition sum of 0. Dropping these rows.")
        df = df[element_sums > 0]
        element_sums = df[elements].sum(axis=1)
        
    for el in elements:
        df[el] = (df[el] / element_sums) * 100.0
        
    # Verify normalization
    normalized_sums = df[elements].sum(axis=1)
    assert ((normalized_sums - 100.0).abs() < 1e-5).all(), "Normalization verification failed! Some rows do not sum to 100%."
    print("Normalization verified successfully.")
    
    # 6. Rename columns for clarity
    df = df.rename(columns={
        'V_Hardness_response': 'Hardness_HV',
        'V_Hardness_Error_response': 'Hardness_Error'
    })
    
    # 7. Select and reorder columns
    final_cols = ['Composition'] + elements + ['Hardness_HV', 'Hardness_Error']
    df = df[final_cols]
    
    # Save the cleaned data
    os.makedirs(os.path.dirname(cleaned_path), exist_ok=True)
    df.to_csv(cleaned_path, index=False)
    print(f"Cleaned dataset successfully saved to {cleaned_path}")
    print(f"Final dataset dimensions: {df.shape}")
    print(df.head())

if __name__ == "__main__":
    DATA_URL = "https://raw.githubusercontent.com/sofiasheikh05/MLFramework/main/Experimental_Data.csv"
    RAW_PATH = os.path.join("data", "raw_alloy_hardness.csv")
    CLEANED_PATH = os.path.join("data", "cleaned_alloy_hardness.csv")
    
    download_data(DATA_URL, RAW_PATH)
    preprocess_dataset(RAW_PATH, CLEANED_PATH)
