# EFParser: Unsupervised Log Parsing based on small-scale LLM

# Workflow of EFParser
![Workflow of EFParser](overview_workflow.png)
EFParser consists of three main modules - dual cache parsing, correction module and reference log exemplar selection. The project structure follows this modular design.
# Project Structure
```
EFParser-Log-Parser
  ├── dataset
  │   ├── Apache
  |       ├── Apache_full.log_structured.csv
  │       └── Apache_full.log_templates.csv
  ├── EFParser
  │   ├── caching_module
  │   │   ├── parsing_cache.py
  │   │   ├── cache_tree.py
  │   │   └── cache_bucket.py
  │   ├── correction_module
  │   │   ├── correction_module.py
  │   │   ├── format_correction_helper.py
  │   │   ├── overgeneral_correction_helper.py
  │   │   └── overspecific_correction_helper.py
  │   ├── query_model
  │   │   ├── model.py
  │   │   └── example_generate.py
  │   ├── utils
  │   │   └── post_process.py
  │   ├── config.py
  │   ├── utils.py
  │   └── EFParser.py
  │
  ├── evaluation
  │   ├── EFParser_eval.py
  │   ├── evaluator.py
  │   ├── evaluator_fta.py
  │   ├── evaluator_ga.py
  │   ├── evaluator_pa.py
  │   ├── logger.py
  │   └── settings.py    
  ├── efficient_parsing.sh
  ├── requirements.txt
  └── README.md
```

# Quick Start
### 1. Environment Setup
```bash
conda create -n efparser python=3.12.7
conda activate efparser

pip install -r requirements.txt
```

### 2. Add openai API key and base url
Add your own openai key, base url and model specification to './EFParser/config.py'

### 3. Run with specific dataset - here use Apache dataset as example
```commandline
bash efficient_parsing.sh Apache
```

# Run with More Datasets
### 1. Download the whole Loghub-2.0 datasets
Please go to the [link](https://zenodo.org/records/8275861) to download other datasets in Loghub-2.0 and move them to
'./dataset'.
### 2. Run with all datasets
```commandline
bash efficient_parsing.sh all
```

