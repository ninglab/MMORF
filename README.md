# MMORF

This is the official implementation of MMORF: A Multi-agent Framework for Designing Multi-
objective Retrosynthesis Planning Systems!

## Setup

### Manual Installation

1. Clone this repository and change directories to the project root.
```
git clone https://github.com/ninglab/MMORF.git
cd MMORF
```

2. Download and unpack necessary data/model files from this HuggingFace Bucket: `frazierbaker/mmorf-largefiles`.  You may use this URL: [https://huggingface.co/buckets/frazierbaker/mmorf-largefiles/resolve/mmorf_largefiles.zip](https://huggingface.co/buckets/frazierbaker/mmorf-largefiles/resolve/mmorf_largefiles.zip).

Unzip `mmorf_largefiles.zip` from the project root.  Every file is stored with its
final path, so no copying is needed:
```
unzip mmorf_largefiles.zip
```

This places the model and data files in the following locations:
```
mmorf/saved_model/policy_model.ckpt
mmorf/saved_model/template_rules.dat
mmorf/saved_model/value_pc.pt
mmorf/prepare_data/origin_dict.csv
mmorf/prepare_data/purch_cost.json
data/aizynthfinder/...
```

3. Install Python 3.11.1, then run the following commands from the project root:
```
pip install -e .
cd mmorf && pip install -e rdchiral && cd ..
```

4. Setup environment variables in `.env`.  To use Claude, you will need to specify an Anthropic API Key.
To use Qwen30B or Mistral Nemo 12B, you will need an OpenAI-compatible vLLM server running separately with the desired model,
and you must specify the hostname, port, and API key in the `.env` file.
You may also set a custom dataset here by changing the `DATASET_PREFIX`.  Refer to [Dataset](#dataset) for more information on creating a custom dataset.

```
ANTHROPIC_API_KEY=sk-ant-api00000000000000000
VLLM_API_KEY=...
VLLM_PORT=...
VLLM_URL=...
DATASET_PREFIX=main
```

*For more information on running a vLLM server, please see their [documentation](https://docs.vllm.ai/en/latest/).*

## Docker Installation

Alternatively, you may opt to download pre-built Docker image.  In this case, you do not need to manually install MMORF.  Instead, you can follow the instructions below:

1. Setup environment variables in `.env`.  To use Claude, you will need to specify an Anthropic API Key.
To use Qwen30B or Mistral Nemo 12B, you will need an OpenAI-compatible vLLM server running separately with the desired model,
and you must specify the hostname, port, and API key in the `.env` file.
You may also set a custom dataset here by changing the `DATASET_PREFIX`.  Refer to [Dataset](#dataset) for more information on creating a custom dataset.

```
ANTHROPIC_API_KEY=sk-ant-api00000000000000000
VLLM_API_KEY=...
VLLM_PORT=...
VLLM_URL=...
DATASET_PREFIX=main
```

*For more information on running a vLLM server, please see their [documentation](https://docs.vllm.ai/en/latest/).*


2. Run the Docker container with `.env` mounted as a volume.
```
docker run -it -v .env:/app/.env frazierbaker/mmorf
```
This will provide you with a command-line interface to explore MMORF systems.


## Running MMORF Representative Systems<a name="running"></a>

*Please note, this assumes a GPU device available on your system at cuda:0.
If you have a different configuration, please change the `--device` parameter `test_rfas.sh` and `test_masil.sh` to match your hardware.*

### Running MASIL

To run MASIL on one of the tasks in our dataset, use the following command:

```
bash scripts/test_masil.sh {BaseLLM} {OneIndex}
```

Where `{BaseLLM}` is one of the following: `Claude`, `Qwen30B` or `Mistral` and `{OneIndex}` is the line number corresponding to the product in `data/main_products.txt` and the instructions in `data/main_tasks.txt`.

To run the entire benchmark, simply repeat this call for all possible indices:
```
for idx in $(seq 1 "$(wc -l < data/main_tasks.txt)"); do
    bash scripts/test_masil.sh {BaseLLM} $idx
done
```

Output will be stored in a new directory, `MASIL_ALL_{BaseLLM}`.


### Running RFAS

To run RFAS on one of the tasks in our dataset, use the following command:

```
bash scripts/test_rfas.sh {BaseLLM} {OneIndex}
```

Where `{BaseLLM}` is one of the following: `Claude`, `Qwen30B` or `Mistral` and `{OneIndex}` is the line number corresponding to the product in `data/main_products.txt` and the instructions in `data/main_tasks.txt`.

To run the entire benchmark, simply repeat this call for all possible indices:
```
for idx in $(seq 1 "$(wc -l < data/main_tasks.txt)"); do
    bash scripts/test_rfas.sh {BaseLLM} $idx
done
```

Output will be stored in a new directory, `RFAS_ALL_{BaseLLM}`.

## Dataset<a name="dataset"></a>

The manuscript's primary **Main210** dataset is stored in:

- `main_products.txt` and `main_tasks.txt`: 210 aligned product/task pairs, comprising 105 HCMO tasks followed by 105 SCMO tasks.
- `main_product_source.csv`: the source of each Main210 product. Sources are assigned in priority order as LARC, USPTO (only if not also in LARC), then BBBP.

The manuscript's secondary **Sure50** (SureChEMBL) dataset is stored in:

- `surechembl_products.txt` and `surechembl_tasks.txt`: 50 aligned product/task pairs, comprising 25 HCMO tasks followed by 25 SCMO tasks.

The lines within each product/task pair are associated by line number. To test custom data, add `data/{prefix}_products.txt` and `data/{prefix}_tasks.txt`, then set `DATASET_PREFIX={prefix}` in `.env`.

## Score one route

`scripts/score.py` writes a JSON object containing a route review and any
requested constraint violations. Provide `--route` as a JSON array of reaction
SMILES or the path to a JSON file containing that array. `--carcinogen`,
`--pyrophoric`, and repeatable `--forbid SMILES` enable the corresponding
checks.

```bash
python -m scripts.score \
  --product 'CCO' \
  --route '["CC=O>>CCO"]' \
  --carcinogen --pyrophoric --forbid 'Cl'
```
