import hashlib
import json
import os
import re
import time

import pandas as pd

# =============================================================================
# Start / end points (same as before)
# =============================================================================
raw_file_location = "data/ContractOpp_data/raw_data/ContractOpportunitiesFullCSV_28Nov.csv"
output_file_location = "data/ContractOpp_data/filtered_and_summarized_data/filtered_data_28Nov.csv"

# =============================================================================
# Settings you will probably want to tweak
# =============================================================================

# Notice types worth reading. Award notices, justifications, surplus sales, etc. are dropped.
KEEP_TYPES = [
    'Solicitation',
    'Combined Synopsis/Solicitation',
    'Presolicitation',
    'Sources Sought',
    'Special Notice',   # BAAs and open calls sometimes show up here
]

# Set-asides to exclude. Add 8(a), HUBZone, SDVOSB, etc. here if they don't apply to you.
EXCLUDED_SET_ASIDES = ['Total Small Business Set-Aside (FAR 19.5)']

# Only keep R&D classification codes (they start with 'A')
CLASSIFICATION_PREFIX = 'A'

# "I don't want parts or construction" - matched against the title and the start of the description
NOISE_PATTERN = (
    r'\b(?:NSN|national stock number|part number|spare parts?|replacement parts?|'
    r'construction|renovation|janitorial|brand name|repair of|roofing|hvac)\b'
)

# SAM has no "funding available" field, so this is a proxy flag, not a filter
FUNDING_PATTERN = (
    r'\b(?:BAA|broad agency announcement|SBIR|STTR|other transaction|OTA|'
    r'prototype|white paper|research and development)\b'
)

# Rank by similarity to a description of the work you want (needs: conda install -c conda-forge sentence-transformers)
USE_RELEVANCE_RANKING = True
PROFILE = (
    "Research and development of novel technical solutions to hard engineering problems: "
    "sensing, autonomy, AI and machine learning, signal processing, prototypes and demonstrations."
)  # <-- edit this to describe what you actually like working on

# Keep only the top N rows (after ranking) in the output file. None = keep everything.
MAX_OUTPUT_ROWS = 300

# Descriptions shorter than this (in words) are used as-is instead of being summarized
SHORT_DESCRIPTION_WORDS = 60

# How to produce the summary column:
#   "extractive" = pick the 2-3 sentences of each notice that best describe what the government
#                  needs. Takes seconds on any laptop, and every word comes straight from the notice.
#   "llm"        = write a fresh summary with a local language model. Better prose, but very slow
#                  without a GPU. The settings below this block only apply in this mode.
SUMMARY_MODE = "extractive"
EXTRACT_QUERY = "The government needs a technical solution, capability, or research effort to solve this problem."
EXTRACT_SENTENCES = 3        # sentences kept per notice
EXTRACT_MAX_CHARS = 450      # hard cap on summary length
EXTRACT_SOURCE_CHARS = 5000  # only the first N characters of a notice are scanned (the end is mostly boilerplate)

# --- "llm" mode only ---
# Local, free summarization models (downloaded once from Hugging Face, then run offline).
# The script picks one automatically depending on whether a GPU is available.
SUMMARY_MODEL_CPU = "Qwen/Qwen2.5-0.5B-Instruct"   # fast on CPU, weaker summaries
SUMMARY_MODEL_GPU = "Qwen/Qwen2.5-1.5B-Instruct"   # or "Qwen/Qwen2.5-7B-Instruct" on a big GPU
# If CPU summaries are too weak and you can wait longer, set SUMMARY_MODEL_CPU to the 1.5B model.

SUMMARIZE_TOP_N = 100        # only the top N ranked rows get an AI summary; the rest show a text
                             # snippet instead. None = summarize everything
MAX_DESC_CHARS = 1800        # how much of each description the model reads (CPU time scales with this)
SUMMARY_MAX_NEW_TOKENS = 80
# Summaries are saved here after every batch and reused on later runs
SUMMARY_CACHE_FILE = "data/ContractOpp_data/filtered_and_summarized_data/summary_cache.json"
SUMMARY_INSTRUCTIONS = (
    "You are helping an R&D engineer scan government contract opportunities. "
    "Read the notice and reply with 2-3 plain sentences covering: "
    "(1) the technical problem or capability the government wants, "
    "(2) the kind of award or work if stated (BAA, SBIR, prototype, study, etc.), and "
    "(3) any funding amount mentioned. "
    "Do not invent details. If something is not stated, leave it out."
)

# =============================================================================
# Load
# =============================================================================
columns_to_keep = [
    'NoticeId', 'Title', 'Sol#', 'Department/Ind.Agency', 'CGAC',
    'Sub-Tier', 'FPDS Code', 'Office', 'AAC Code', 'PostedDate', 'Type',
    'BaseType', 'ArchiveType', 'SetASideCode', 'SetASide',
    'ResponseDeadLine', 'NaicsCode', 'ClassificationCode',
    'Active', 'Link', 'Description',
]


def log(label, df):
    print(f"{label:<48}{len(df):>9,} rows")


raw_data = pd.read_csv(raw_file_location, encoding='Windows-1252')
missing = [c for c in columns_to_keep if c not in raw_data.columns]
if missing:
    raise KeyError(f"These columns are not in the raw CSV: {missing}")

df = raw_data[columns_to_keep].copy()
df['Title'] = df['Title'].fillna('').astype(str)
df['Description'] = df['Description'].fillna('').astype(str)
log("Loaded", df)

# =============================================================================
# Filtering
# =============================================================================

# 1. Currently active notices
df = df[df['Active'] == 'Yes']
log("Active == Yes", df)

# 2. Notice types worth reading
df = df[df['Type'].isin(KEEP_TYPES)]
log("Type in KEEP_TYPES", df)

# 3. Response deadline still in the future. A blank deadline is kept, since BAAs and
#    open calls often have none (and NaT > now would silently drop them).
now = pd.Timestamp.now(tz='UTC')
df['_deadline'] = pd.to_datetime(df['ResponseDeadLine'], utc=True, format='mixed', errors='coerce')
df = df[(df['_deadline'] > now) | df['_deadline'].isna()]
log("Deadline in future (or blank)", df)

# 4. Excluded set-asides (rows with no set-aside are kept)
df = df[~df['SetASide'].isin(EXCLUDED_SET_ASIDES)]
log("Set-aside filter", df)

# 5. R&D classification codes
df = df[df['ClassificationCode'].str.startswith(CLASSIFICATION_PREFIX, na=False)]
log(f"ClassificationCode starts with '{CLASSIFICATION_PREFIX}'", df)

# 6. Clean descriptions. In the SAM export the Description is often just a URL to the
#    notice text, and there's nothing to summarize in that case.
def clean_description(desc):
    desc = re.sub(r'\s+', ' ', desc).strip()
    if desc.lower().startswith('http') and ' ' not in desc:
        return ''
    return desc


df['_desc'] = df['Description'].map(clean_description)
print(f"   ({(df['_desc'] == '').sum():,} of these have no usable description text, only a link)")

# 7. Drop parts / construction style notices
noise_text = df['Title'] + ' ' + df['_desc'].str[:500]
df = df[~noise_text.str.contains(NOISE_PATTERN, case=False, regex=True)]
log("Parts / construction removed", df)

# 8. De-duplicate on solicitation number, keeping the most recently posted version.
#    Rows with no Sol# are left alone rather than collapsed into one.
df['_posted'] = pd.to_datetime(df['PostedDate'], utc=True, format='mixed', errors='coerce')
df = df.sort_values('_posted', ascending=False)
has_sol = df['Sol#'].notna()
df = pd.concat([df[has_sol].drop_duplicates(subset='Sol#', keep='first'), df[~has_sol]])
log("De-duplicated on Sol#", df)

# 9. Funding / award-type flag (a signal, not a filter)
df['_text'] = df['Title'] + '. ' + df['_desc'].str[:1500]
df['funding_signal'] = df['_text'].str.contains(FUNDING_PATTERN, case=False, regex=True)

# =============================================================================
# Ranking
# =============================================================================
if USE_RELEVANCE_RANKING and len(df) > 0:
    from sentence_transformers import SentenceTransformer, util

    print("Ranking by relevance...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    doc_embeddings = embedder.encode(df['_text'].tolist(), batch_size=64, show_progress_bar=True)
    profile_embedding = embedder.encode(PROFILE)
    df['relevance'] = util.cos_sim(profile_embedding, doc_embeddings)[0].numpy().round(4)
    df = df.sort_values('relevance', ascending=False)
else:
    df = df.sort_values('_posted', ascending=False)

if MAX_OUTPUT_ROWS is not None:
    df = df.head(MAX_OUTPUT_ROWS)
df = df.reset_index(drop=True)
log("Kept for summarizing / output", df)

# =============================================================================
# Summarizing (only on the rows that survived everything above)
# =============================================================================
def make_snippet(desc, n=300):
    """Plain-text fallback for rows that don't get an AI summary."""
    return desc if len(desc) <= n else desc[:n].rsplit(' ', 1)[0] + '...'


def cache_key(model_name, title, desc):
    return hashlib.md5(f"{model_name}|{title}|{desc[:MAX_DESC_CHARS]}".encode('utf-8')).hexdigest()


def extractive_summaries(descriptions, results):
    """Fill in `results` for long descriptions by picking the sentences that best answer
    'what does the government need'. No text generation, so it takes seconds, and nothing
    can be made up because every word comes straight from the notice."""
    from sentence_transformers import SentenceTransformer, util

    sentences, owner = [], []   # every candidate sentence, and which row it belongs to
    for i, desc in enumerate(descriptions):
        if len(desc.split()) < SHORT_DESCRIPTION_WORDS:
            continue
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', desc[:EXTRACT_SOURCE_CHARS]):
            words = s.split()
            if len(words) >= 6:
                sentences.append(' '.join(words[:60]))
                owner.append(i)
    if not sentences:
        return results

    print(f"Scoring {len(sentences):,} sentences...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    scores = util.cos_sim(
        embedder.encode(EXTRACT_QUERY),
        embedder.encode(sentences, batch_size=64, show_progress_bar=True),
    )[0].numpy()

    by_row = {}
    for pos, (row, score) in enumerate(zip(owner, scores)):
        by_row.setdefault(row, []).append((pos, score))

    for row, items in by_row.items():
        best = sorted(items, key=lambda x: x[1], reverse=True)[:EXTRACT_SENTENCES]
        best = sorted(best, key=lambda x: x[0])      # back into reading order
        text = ' '.join(sentences[pos] for pos, _ in best)
        results[row] = make_snippet(text, EXTRACT_MAX_CHARS)
    return results


def summarize_descriptions(titles, descriptions):
    # Every row starts with a plain-text fallback; the model replaces it where it runs.
    results = []
    for desc in descriptions:
        if not desc:
            results.append("No description text in the data. See link.")
        elif len(desc.split()) < SHORT_DESCRIPTION_WORDS:
            results.append(desc)
        else:
            results.append(make_snippet(desc))

    if SUMMARY_MODE == "extractive":
        return extractive_summaries(descriptions, results)

    # Only the top-ranked rows (already sorted best-first) get the model
    top_n = len(descriptions) if SUMMARIZE_TOP_N is None else min(SUMMARIZE_TOP_N, len(descriptions))
    candidates = [i for i in range(top_n) if len(descriptions[i].split()) >= SHORT_DESCRIPTION_WORDS]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_gpu = torch.cuda.is_available()
    model_name = SUMMARY_MODEL_GPU if use_gpu else SUMMARY_MODEL_CPU

    # Reuse summaries from earlier runs. The cache is saved after every batch,
    # so stopping the script with Ctrl+C never loses finished work.
    cache = {}
    if os.path.exists(SUMMARY_CACHE_FILE):
        try:
            with open(SUMMARY_CACHE_FILE, 'r', encoding='utf-8') as f:
                cache = json.load(f)
        except (json.JSONDecodeError, OSError):
            cache = {}

    to_summarize = []
    for i in candidates:
        key = cache_key(model_name, titles[i], descriptions[i])
        if key in cache:
            results[i] = cache[key]
        else:
            to_summarize.append(i)
    print(f"{len(candidates)} rows eligible for an AI summary: "
          f"{len(candidates) - len(to_summarize)} cached, {len(to_summarize)} new")

    if not to_summarize:
        return results

    print(f"Loading {model_name} on {'GPU' if use_gpu else 'CPU'} (first run downloads it)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = 'left'   # required for batched generation with decoder-only models
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if use_gpu else torch.float32,
    )
    model.to('cuda' if use_gpu else 'cpu').eval()
    print(f"Model ready in {time.time() - t0:.0f}s")

    def build_prompt(title, desc):
        messages = [
            {"role": "system", "content": SUMMARY_INSTRUCTIONS},
            {"role": "user", "content": f"Title: {title}\n\nNotice text:\n{desc[:MAX_DESC_CHARS]}"},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Sort by length so each batch has similar-sized prompts (less padding, faster)
    order = sorted(to_summarize, key=lambda i: len(descriptions[i]))
    batch_size = 8 if use_gpu else 4
    run_start = time.time()

    for start in range(0, len(order), batch_size):
        batch_idx = order[start:start + batch_size]
        prompts = [build_prompt(titles[i], descriptions[i]) for i in batch_idx]
        inputs = tokenizer(prompts, return_tensors='pt', padding=True).to(model.device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=SUMMARY_MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )

        new_tokens = generated[:, inputs['input_ids'].shape[1]:]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for i, text in zip(batch_idx, texts):
            text = text.strip()
            if text:
                results[i] = text
                cache[cache_key(model_name, titles[i], descriptions[i])] = text

        with open(SUMMARY_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cache, f)

        done = start + len(batch_idx)
        elapsed = time.time() - run_start
        print(f"Summarized {done}/{len(order)} ({elapsed:.0f}s elapsed, rough ETA "
              f"{elapsed / done * (len(order) - done) / 60:.1f} min; longest notices come last)")
    return results


df['ai_summary_description'] = summarize_descriptions(df['Title'].tolist(), df['_desc'].tolist())

# =============================================================================
# Write output
# =============================================================================
output_columns = columns_to_keep + ['funding_signal']
if 'relevance' in df.columns:
    output_columns.append('relevance')
output_columns.append('ai_summary_description')

df[output_columns].to_csv(output_file_location, index=False, encoding='utf-8')
print(f"Done. Wrote {len(df):,} rows to {output_file_location}")
