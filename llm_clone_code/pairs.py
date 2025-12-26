import os
import itertools
import pandas as pd
import random
from pathlib import Path
from collections import defaultdict

# --- AYARLAR ---
ROOT_DIR = r"C:\path\GPTCloneBench\standalone"
TARGET_LANG = "py" 
MAX_PAIRS = 500 # Limit

def read_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except:
        return None

def create_corrected_dataset(root_dir, lang):
    true_clones_dir = Path(root_dir) / "true_semantic_clones" / lang
    false_clones_dir = Path(root_dir) / "false_semantic_clones" / lang
    
    dataset = []
    
    # --- 1. POZİTİF ÖRNEKLER (TRUE CLONES) ---
    print(f"Pozitif örnekler için dosyalar taranıyor...")
    
    # Dosya ismine göre içerikleri gruplayalım
    # Örn: 'problem1.py' -> [kod_mt3, kod_t4, kod_prompt2...]
    file_groups = defaultdict(list)
    
    for subdir, dirs, files in os.walk(true_clones_dir):
        for file in files:
            if file.endswith(f".{lang}"):
                content = read_file(os.path.join(subdir, file))
                if content:
                    # Dosya ismini anahtar olarak kullanıyoruz
                    file_groups[file].append(content)
    
    print(f"Toplam {len(file_groups)} farklı problem (dosya ismi) bulundu.")
    
    # Grupları eşleştirelim
    for filename, codes in file_groups.items():
        # Eğer aynı isimde birden fazla dosya varsa (farklı klasörlerden gelmişlerse)
        if len(codes) > 1:
            # Kombinasyonlarını al (MT3 vs T4, Prompt1 vs Prompt2 vb.)
            pairs = list(itertools.combinations(codes, 2))
            for c1, c2 in pairs:
                dataset.append({
                    "code_1": c1,
                    "code_2": c2,
                    "ground_truth": 1, 
                    "source": f"True_{filename}" # Hangi problem olduğunu takip edelim
                })

    print(f"Oluşturulan Pozitif Çift Sayısı: {len(dataset)}")

    # --- 2. NEGATIF ÖRNEKLER (FALSE CLONES) ---
    # Yanlış klasöründen rastgele kodlar çekip eşleştirelim
    print(f"Negatif örnekler hazırlanıyor...")
    
    false_files_content = []
    for subdir, dirs, files in os.walk(false_clones_dir):
        for file in files:
            if file.endswith(f".{lang}"):
                content = read_file(os.path.join(subdir, file))
                if content:
                    false_files_content.append(content)
    
    # Negatifleri üret
    current_pos_count = len(dataset)
    if current_pos_count > 0 and len(false_files_content) > 0:
        true_code_pool = [d["code_1"] for d in dataset]
        
        # Pozitif sayısı kadar negatif üretelim (Dengeli Set)
        for _ in range(current_pos_count):
            c1 = random.choice(true_code_pool)
            c2 = random.choice(false_files_content)
            dataset.append({
                "code_1": c1,
                "code_2": c2,
                "ground_truth": 0,
                "source": "Random_False_Pair"
            })

    # DataFrame Oluştur
    df = pd.DataFrame(dataset)
    
    # Karıştır ve Limitle
    if len(df) > MAX_PAIRS:
        df = df.sample(MAX_PAIRS).reset_index(drop=True)
    else:
        df = df.sample(frac=1).reset_index(drop=True)
        
    return df

# --- ÇALIŞTIR ---
if os.path.exists(ROOT_DIR):
    df_new = create_corrected_dataset(ROOT_DIR, TARGET_LANG)
    
    # Üzerine yazalım
    df_new.to_csv("hazir_veri_seti.csv", index=False)
    print("\n✅ Düzeltilmiş veri seti oluşturuldu!")
    print(df_new.head())
else:
    print("Klasör bulunamadı.")