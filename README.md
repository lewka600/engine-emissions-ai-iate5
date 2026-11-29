# Išmetamųjų teršalų prognozavimas pagal variklio parametrus

**AI metodų semestro projektas | Grupė: I-ATE-5**

## Autoriai ir atsakomybių pasidalijimas

| Studentas | Grupė | Atsakomybė | Ataskaitos skyriai |
| :--- | :--- | :--- | :--- |
| **Martynas Mirončikas** | I-ATE-5 | Duomenų generavimas, valymas, fizikinė kalibracija | IV, V |
| **Oleksii Berchenko** | I-ATE-5 | Modelių kūrimas (Baseline vs. HGB), hiperparametrai, XAI | V, VI, VII |
| **Matas Dikšaitis** | I-ATE-5 | Eksperimentai, Euro 6d klasifikacija, grafikų vizualizacija | VII, Paveikslai |
| **Gustas Dzevaltauskas** | I-ATE-5 | Streamlit demonstracinė sąsaja (UI), testavimas, GitHub | V, X, Demo |
| **Radvila Blažaitis** | I-ATE-5 | Problemos analizė, UX apklausos, etika/sauga, literatūra | I, II, III, VIII, IX |

## Paleidimo instrukcija (lokaliai, 100 % offline)

1. Įdiekite priklausomybes (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```

2. Paleiskite visą duomenų ir mokymo grandinę:
   ```bash
   python code/generate_data.py
   python code/train_and_evaluate.py
   python code/make_figures.py
   ```

3. Paleiskite interaktyvią gyvos demonstracijos sąsają (UI):
   ```bash
   streamlit run app.py
   ```
