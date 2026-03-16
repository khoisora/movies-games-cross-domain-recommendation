# ML Data Module Architecture

## Overview
The `ml/data` module contains 6 Python files that work together to process Amazon Movies and Games data for recommendation systems.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           ML DATA MODULE ARCHITECTURE                          │
└─────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  amazon_real.py │    │ amazon_local.py │    │amazon_dataset.py│
│                 │    │                 │    │                 │
│ • Downloads     │    │ • Loads local   │    │ • Unified data  │
│   real Amazon   │    │   data files    │    │   loading       │
│   datasets      │    │ • Filters &     │    │ • 2023 format   │
│ • Saves to      │    │   processes     │    │ • Flexible      │
│   amazon_real/  │    │ • Saves to      │    │   parsing       │
│                 │    │   two_domain_real│    │                 │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RAW DATA SOURCES                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│ • Amazon URLs (Movies & TV, Video Games)                                    │
│ • Local files: movies_reviews.jsonl.gz, games_reviews.jsonl.gz             │
│ • Local files: movies_meta.jsonl.gz, games_meta.jsonl.gz                   │
│ • Amazon 2023 JSONL format files                                            │
└─────────────────────────────────────────────────────────────────────────────┘
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      PROCESSED DATA OUTPUT                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│ • interactions.jsonl (user-item interactions)                               │
│ • items.jsonl (item metadata)                                               │
│ • Standardized columns: user_external_id, item_external_id, rating, etc.   │
└─────────────────────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ data_splitter.py│    │  item_dedup.py  │    │   dataset.py    │
│                 │    │                 │    │                 │
│ • Train/Val/Test│    │ • Remove        │    │ • PyTorch       │
│   splits        │    │   duplicates    │    │   Dataset       │
│ • Temporal,     │    │ • Format        │    │   classes       │
│   Random, LLO   │    │   normalization │    │ • Negative      │
│                 │    │ • Platform      │    │   sampling      │
└─────────┬───────┘    │   variants      │    │                 │
          │            └─────────┬───────┘    └─────────────────┘
          │                      │
          ▼                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      TRAINING READY DATA                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│ • Split datasets for model training                                         │
│ • Deduplicated items (DVD/Blu-ray → Movie, PS4/Xbox → Game)                  │
│ • PyTorch DataLoaders ready for ML models                                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow Pipeline

### 1. Data Ingestion Layer
```
amazon_real.py ──┐
                 ├──► RAW AMAZON DATA ──► PROCESSED DATASETS
amazon_local.py ─┘        │                           │
                           │                           ▼
amazon_dataset.py ────────►│                   ┌─────────────────┐
                           │                   │ interactions.jsonl│
                           ▼                   │ items.jsonl      │
                    LOCAL FILES              └─────────────────┘
```

### 2. Data Processing Layer
```
PROCESSED DATASETS ──► item_dedup.py ──► DEDUPED DATA ──► data_splitter.py
       │                     │                    │               │
       │                     ▼                    ▼               ▼
       │              ┌─────────────┐      ┌─────────────┐ ┌─────────────┐
       │              │Canonical    │      │Train Set    │ │Val Set      │
       │              │Items        │      │             │ │             │
       │              │(DVD→Movie)  │      │             │ │             │
       │              │(PS4→Game)   │      │             │ │             │
       │              └─────────────┘      └─────────────┘ └─────────────┘
```

### 3. Training Layer
```
SPLIT DATA ──► dataset.py ──► PYTORCH DATASETS ──► ML MODELS
     │               │                    │               │
     │               │                    ▼               ▼
     │               │            ┌─────────────┐ ┌─────────────┐
     │               │            │Interaction  │ │Embedding    │
     │               │            │Dataset      │ │Dataset      │
     │               │            │             │ │             │
     │               │            │Negative     │ │Precomputed  │
     │               │            │Sampling     │ │Embeddings   │
     │               │            └─────────────┘ └─────────────┘
```

## File Responsibilities

### 📥 Data Ingestion
- **`amazon_real.py`**: Downloads real Amazon datasets from URLs
- **`amazon_local.py`**: Processes existing local data files  
- **`amazon_dataset.py`**: Unified loading for Amazon 2023 format

### 🔄 Data Processing  
- **`item_dedup.py`**: Removes duplicate items (DVD/Blu-ray, platform variants)
- **`data_splitter.py`**: Creates train/val/test splits

### 🤖 ML Training
- **`dataset.py`**: PyTorch Dataset classes for model training

## Data Transformation Flow

```
RAW AMAZON DATA
├── Movies & TV Reviews
├── Video Games Reviews  
├── Movies Metadata
└── Games Metadata
        │
        ▼
STANDARDIZED FORMAT
├── user_external_id
├── item_external_id
├── rating (1-5)
├── timestamp
├── domain (movies/games)
├── title, description, categories
        │
        ▼
DEDUPLICATION
├── "Movie Title [DVD]" → "Movie Title"
├── "Game Title [PS4]" → "Game Title"  
├── Keep variant with most ratings
        │
        ▼
SPLITTING
├── Train Set (80%)
├── Validation Set (10%)
└── Test Set (10%)
        │
        ▼
TRAINING READY
├── PyTorch Tensors
├── Negative Sampling
├── Batching Ready
└── Model Input Format
```

## Usage Patterns

### For Fresh Data:
```
amazon_real.py → item_dedup.py → data_splitter.py → dataset.py
```

### For Existing Local Data:
```
amazon_local.py → item_dedup.py → data_splitter.py → dataset.py  
```

### For Amazon 2023 Format:
```
amazon_dataset.py → item_dedup.py → data_splitter.py → dataset.py
```

## Key Features

- **Domain Focus**: Only Movies & Games (no books)
- **Real Data Only**: No synthetic data generation
- **Cross-Domain**: Supports both movies and games in unified format
- **Deduplication**: Handles format/platform variants
- **ML Ready**: Direct integration with PyTorch training pipelines
- **Flexible**: Multiple data sources and splitting strategies
