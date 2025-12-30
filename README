# Beyond Static Personas: Situational Personality Steering for Large Language Models

Context-aware, dynamic personality neuron editing . The method discovers that personality expression is highly context-dependent and adapts neuron editing per topic using cosine similarity and softmax fusion.

## Highlights

- Topic-aware neuron dictionaries per Big Five trait
- Cosine similarity to match question context with topic dictionaries
- Softmax-weighted fusion (temperature-controlled) and selective suppression
- End-to-end workflow: neuron search → processing → BFI evaluation (SPBench) → GPT-4 scoring

## Method at a Glance

```
Question → Activation direction → Cosine match to topic dictionaries
         → Softmax fusion → Activate/suppress neurons → Persona-aligned answer
```

## Repository Structure

```
IRIS/
├── README.md
├── requirements.txt
│
├── src/
│   ├── search_neurons.py        # Step 1: neuron activation search
│   ├── process_neurons.py       # Step 2: build topic neuron dictionaries
│   ├── evaluate_bfi.py          # Step 3: BFI (SPBench) evaluation
│   └── score_gpt4.py            # Step 4: GPT-4 scoring
│
├── scripts/
│   ├── run_search_neurons.sh    # run Step 1
│   ├── run_process_neurons.sh   # run Step 2
│   ├── run_evaluate_bfi.sh      # run Step 3
│   └── run_score_gpt4.sh        # run Step 4
│
├── data/
│   ├── description.json         # personality descriptions
│   ├── SPBench/                 
│   └── topic_search/            # topic questions per trait
│       ├── Openness/
│       ├── Conscientiousness/
│       ├── Extraversion/
│       ├── Agreeableness/
│       └── Neuroticism/
│
└── model_weights/
    └── llama3/                  
```

## Quickstart

### Environment

```bash
pip install -r requirements.txt
```

### End-to-End Pipeline

0) Prepare data and model
   - Download LLaMA3 to `model_weights/llama3/`

1) Neuron search
```bash
bash scripts/run_search_neurons.sh
```
Outputs: `outputs/neuron_search/activations/*.pt`

2) Build topic neuron dictionaries
```bash
bash scripts/run_process_neurons.sh
```
Outputs: `outputs/neuron_dicts/`

3) BFI evaluation (SPBench)
```bash
bash scripts/run_evaluate_bfi.sh
```
Outputs: `outputs/bfi_evaluation/`

4) GPT-4 scoring
```bash
bash scripts/run_score_gpt4.sh
```
Outputs: `outputs/gpt4_scores/`

## Key Hyperparameters

| Parameter | Range       | Description                                   | Typical |
|-----------|-------------|-----------------------------------------------|---------|
| `gamma`   | 0.5 - 2.0   | Neuron editing strength                       | 1.2-1.5 |
| `temperature` | 0.001-0.1 | Softmax temperature (topic selection sharpness) | 0.002   |
| `suppression_threshold` | 0.05-0.2 | Suppress negative neurons below threshold    | 0.1     |

Notes:
- Higher `gamma` → stronger personality but possible fluency drop.
- Lower `temperature` → focuses on top topic; higher → blends more topics.
- Higher `suppression_threshold` → only suppress highly relevant negative neurons.

## Datasets

- SPBench : `data/SPBench/` with one `.jsonl` per trait .
- Topic search: `data/topic_search/trait/*.json`, one question per line; organized by trait.
- Personality descriptions: `data/description.json` .

## Outputs

- Neuron search: `outputs/neuron_search/activations/*.pt`
- Neuron dictionaries: `outputs/neuron_dicts/trait/*_dict.json`
- BFI answers: `outputs/bfi_evaluation/Trait/Trait_{gamma}.json` and `Trait_reversed_{gamma}.json`
- GPT-4 scores: `outputs/gpt4_scores/gamma_X/{personality,fluency}/*.json`

## Citation

```bibtex
@article{yourname2025contextaware,
  title={Beyond Static Personas: Situational Personality Steering for Large Language Models},
  author={Your Name and Collaborators},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

## License

MIT License. See [LICENSE](LICENSE).

## Contact

- Email: your.email@example.com
- Issues: GitHub Issues
