import json
import os
import numpy as np
import torch
import getopt
import sys
import csv
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, precision_recall_fscore_support
)
from transformers import (
    AutoModelForTokenClassification, AutoTokenizer, ModernBertForTokenClassification, BertForTokenClassification, Trainer, TrainingArguments, EvalPrediction, XLNetTokenizer, XLNetForTokenClassification
)

from ray import tune
from ray.tune.schedulers import ASHAScheduler
#from ray.tune.integration.torch import TuneReportCallback
from ray.tune import CLIReporter
from ray.tune.search.hyperopt import HyperOptSearch

argv = sys.argv[1:]

try:
    opts, args = getopt.getopt(argv, "hi:o:t:n:m:c:e:w:d:a:b:z:pv:", ["help", "infile=", "outfile=", "premodel=", "negtype=", "modeldir=", "threads=", "epochs=", "warmup=", "decay=", "alpha=", "bertversion=", "hypertune", "device=", "batchsize="])
except getopt.GetoptError:
    getout()

# Set file names for train and test data
data_file = "gs_20240529.jsonl"
results_dir = "results"
model_dir = "model"
premodel = ""
negtype = "spans"
threads = 6
epochs = 20
warmup = 500
decay = 0.01
learningrate = 2e-5
hypertune = 0
batchsize = 4
arch = "modern"
device= "gpu"

for opt, arg in opts:
    if opt in ("-h", "--help"):
      usage()
      sys.exit()
    if opt in ("-i", "--infile"):
      data_file = arg
    if opt in ("-o", "--outfile"):
      results_dir = arg
    if opt in ("-t", "--premodel"):
      premodel = arg
    if opt in ("-n", "--negtype"):
      negtype = arg
    if opt in ("-m", "--modeldir"):
      model_dir = arg
    if opt in ("-c", "--threads"):
      threads = int(arg)
    if opt in ("-e", "--epochs"):
      epochs = int(arg)
    if opt in ("-w", "--warmup"):
      warmup = int(arg)
    if opt in ("-d", "--decay"):
      decay = float(arg)
    if opt in ("-z", "--batchsize"):
      batchsize = int(arg)
    if opt in ("-a", "--alpha"):
      learningrate = float(arg)
    if opt in ("-b", "--bertversion"):
      arch = arg
    if opt in ("-p", "--hypertune"):
      hypertune = 1
    if opt in ("-v", "--device"):
      device = arg
    
if argv is None:
    argv = sys.argv
    
def getout():
  usage()
  sys.exit(2)

def usage():
    print("metadiscourse_classification_detection.py -i <data file> -o <results dir> -t <model: base or large> (train flag) -n <negative example type: tokens, spans, balancedspans> -m <modeldir> (train flag) -c <threads> -e <epochs> -w <warmup steps> -d <weight decay> -a <learning rate> -z <batch size> -b <bert or spanbert or modern> -p (hyperparameter tuning flag) -h")

if premodel == "base":
    if arch == "modern":
        spanbert_version = "answerdotai/ModernBERT-base"
    elif arch == "spanbert":
        spanbert_version = "SpanBERT/spanbert-base-cased"
    elif arch == "bert":
        spanbert_version = "google-bert/bert-base-cased"
    elif arch == "roberta":
        spanbert_version = "FacebookAI/roberta-base"
    elif arch == "electra":
        spanbert_version = "google/electra-small-discriminator"
    elif arch == "xlnet":
        spanbert_version = "xlnet/xlnet-base-cased"
    elif arch == "ernie":
        spanbert_version = "nghuyong/ernie-2.0-base-en"
    else:
        spanbert_version = ""
elif premodel == "large":
    if arch == "modern":
        spanbert_version = "answerdotai/ModernBERT-large"
    elif arch == "spanbert":
        spanbert_version = "SpanBERT/spanbert-large-cased"
    elif arch == "bert":
        spanbert_version = "google-bert/bert-large-cased"
    elif arch == "roberta":
        spanbert_version = "FacebookAI/roberta-large"
    elif arch == "electra":
        spanbert_version = "google/electra-large-discriminator"
    elif arch == "xlnet":
        spanbert_version = "xlnet/xlnet-large-cased"
    elif arch == "ernie":
        spanbert_version = "nghuyong/ernie-2.0-large-en"
    else:
        spanbert_version = ""
else:
    spanbert_version = ""
    
magic_number = 362
ugly_count = 0

log_file = open('debug_log.txt', 'w')


reversed_map = {
  0: '-',
  1: 'AAR',
  2: 'BST',
  3: 'CMT',
  4: 'CLF',
  5: 'EDP',
  6: 'ENM',
  7: 'EPA',
  8: 'ERR',
  9: 'EXP',
  10: 'HDG',
  11: 'IMS',
  12: 'MCD',
  13: 'MIS',
  14: 'MNC',
  15: 'MNM',
  16: 'MNT',
  17: 'ORS',
  18: 'PED',
  19: 'PRV',
  20: 'RFL',
  21: 'RPR',
  22: 'RVW',
  23: 'SAL',
  24: 'UCT'
}

strings_list = ["-", "AAR", "BST", "CMT", "CLF", "EDP", "ENM", "EPA", "ERR", "EXP", "HDG", "IMS", "MCD", "MIS", "MNC", "MNM", "MNT", "ORS", "PED", "PRV", "RFL", "RPR", "RVW", "SAL", "UCT"] #23
strings_list_without = ["-", "AAR", "BST", "CMT", "CLF", "EDP", "ENM", "EPA", "EXP", "HDG", "IMS", "MCD", "MNC", "MNM", "MNT", "ORS", "PED", "PRV", "RFL", "RPR", "RVW", "SAL"] #20

biggest_labels = ["ORS", "BST", "HDG", "EPA", "ENM", "EXP"] #6
smallest_labels = ['PED', 'MCD', 'UCT', 'MNT', 'SAL', 'MIS', 'CLF', 'RVW', 'PRV', 'MNC', 'MNM', 'IMS', 'RFL', 'AAR', 'EDP', 'RPR'] #16
small_100_labels = ['SAL', 'MIS', 'CLF', 'RVW', 'PRV', 'MNC', 'MNM', 'IMS', 'RFL', 'AAR', 'EDP', 'RPR'] #12


def log(text):
    print(text, file=log_file)


def load_data(file_path):
    with open(file_path, 'r') as file:
        data = [json.loads(line) for line in file]

    texts = []
    labels = []

    empty = []
    for entry in data:
        #Track what tokens are covered by spans
        token_ids = set(range(len(entry["tokens"])))
        covered_token_ids = set()
    
        if 'spans' in entry:
        
            for span in entry["spans"]:
                covered_token_ids.update(range(span["token_start"], span["token_end"] + 1))
            uncovered_token_ids = token_ids - covered_token_ids
        
            entry_labels = entry['spans']  # Assuming spans are dictionaries with 'start', 'end', and 'label'

            # Filter out spans with the labels 'RPR' and 'EDP'
            labeled_spans = [span for span in entry_labels if span['label'] in strings_list_without]
            
        else:
            uncovered_token_ids = token_ids #if there are no spans, all tokens are uncovered
            labeled_spans = []
        
        # Label everything else with '-'
        unlabeled_tokens = [entry["tokens"][i] for i in sorted(uncovered_token_ids)]
        
        num_labeled_spans = len(labeled_spans)
        
        if negtype == "balancedspans":
            negsamples = makebalancedspans(unlabeled_tokens, 0.2, 10, num_labeled_spans)
            #print(len(negsamples))
            #print("qq")
            #print(len(labeled_spans))
        
        elif negtype == "spans":
            negsamples = makespans(unlabeled_tokens, 0.2, 10)
            #print(len(negsamples))
            #print("qq")
            #print(len(labeled_spans))
        
        else:
        #Otherwise make every token a span
            negsamples = maketokenspans(unlabeled_tokens)
            #print(len(negsamples))
            #print("qq")
            #print(len(labeled_spans))
            
        labeled_spans.extend(negsamples)

        #if filtered_labels:  # Only keep the entry if there are remaining labels after filtering
        texts.append(entry['text'])
        labels.append(labeled_spans)
    #    else:
    #        empty.append(entry['meta']['filename'])
        
    #print("Files with no labeled spans: ")
    #for filename in empty:
    #    print(filename)

    return texts, labels
    
def maketokenspans(unlabeled_tokens):
    negsamples = []
    for token in unlabeled_tokens:
        token["token_start"] = token["id"]
        token["token_end"] = token["id"]
        token["label"] = '-'
        negsamples.append(token)
    return negsamples
    
def makespans(unlabeled_tokens, p, l_max):
    n = len(unlabeled_tokens)
    negsamples = []
    i=0

    while i < n:
        # Generate span length from a geometric distribution with max l_max
        span_length = min(np.random.geometric(p), l_max)
        
        # Ensure the span length does not exceed the remaining tokens
        span_length = min(span_length, n - i)
        
        # Group tokens into a span of `span_length`
        span_tokens = unlabeled_tokens[i:i + span_length]
        
        # Label span
        span = {}
        span["start"] = span_tokens[0]["start"]
        span["end"] = span_tokens[-1]["end"]
        span["token_start"] = span_tokens[0]["id"]
        span["token_end"] = span_tokens[-1]["id"]
        span["label"] = '-' #assign label for unlabeled tokens
        
        negsamples.append(span)
        i += span_length  # Move to the next set of tokens

    return negsamples
    
def makebalancedspans(unlabeled_tokens, p, l_max, num_labeled_spans):
    n = len(unlabeled_tokens)
    negsamples = []
    
    # Keep track of the indices that have been used to avoid overlaps
    used_indices = set()

    while len(negsamples) < num_labeled_spans:
    
        # Pick a random starting point that hasn't been used yet
        available_indices = [i for i in range(n) if i not in used_indices]
        if not available_indices:
            break  # If no available starting points remain, exit the loop
            
        i = np.random.choice(available_indices)
            
        # Generate span length from a geometric distribution with max l_max
        span_length = min(np.random.geometric(p), l_max)
        
        # Ensure the span length does not exceed the remaining tokens
        span_length = min(span_length, n - i)
        
        # Group tokens into a span of `span_length`
        span_tokens = unlabeled_tokens[i:i + span_length]

        # Mark these indices as used
        used_indices.update(range(i, i + span_length))
        
        # Label span
        span = {}
        span["start"] = span_tokens[0]["start"]
        span["end"] = span_tokens[-1]["end"]
        span["token_start"] = span_tokens[0]["id"]
        span["token_end"] = span_tokens[-1]["id"]
        span["label"] = '-' #assign label for unlabeled tokens
        
        negsamples.append(span)

    return negsamples
    

def align_labels_with_tokens(encodings, text_labels, label_map, texts):
    aligned_labels = []

    # Iterate over each document's encodings and corresponding labels
    for doc_encoding, doc_labels, doc_text in zip(encodings.encodings, text_labels, texts):
        # Initialize an array filled with 0 for each token in the document (none class)
        doc_aligned_labels = np.full(magic_number, 0, dtype=int)

        # Process each span in the document's labels
        for span in doc_labels:
            # Convert character-level span indices to token-level indices
            # Here token is char position, not word position, correct?
            start_token_idx = doc_encoding.char_to_token(span['start'])
            end_token_idx = doc_encoding.char_to_token(span['end'] - 1)

            # If valid token indices are found, assign the label to all tokens in the span
            # if start_token_idx is not None and end_token_idx is not None:
            if end_token_idx is not None:
                doc_aligned_labels[start_token_idx:end_token_idx + 1] = label_map[span['label']]

        aligned_labels.append(doc_aligned_labels.tolist())

    return aligned_labels

class CustomDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def create_dataset(texts, labels):
    encodings = tokenizer(texts, truncation=True, padding='max_length', max_length=magic_number, return_tensors="pt")
    return CustomDataset(encodings, labels)

def compute_metrics(p: EvalPrediction):
    preds = np.argmax(p.predictions, axis=2)

    # Flatten predictions and true labels
    preds_flat = preds.flatten()
    labels_flat = p.label_ids.flatten()

    # Filter out '-' values 
    valid_mask = (labels_flat != -100) & (labels_flat != 0)
    preds_flat = preds_flat[valid_mask]
    labels_flat = labels_flat[valid_mask]

    # Calculate metrics
    accuracy = accuracy_score(labels_flat, preds_flat)
    precision, recall, f1, _ = precision_recall_fscore_support(labels_flat, preds_flat, average='weighted')

    res = np.array(labels_flat)
    unique_res = np.unique(res)
    ur = unique_res.tolist()
    ur = [reversed_map[i] for i in ur]
    if not os.path.exists(results_dir):
       # Create a new directory for the results
       os.makedirs(results_dir)
    with open(results_dir + "/eval.txt", "w", encoding="utf-8") as o:

        global ugly_count
        ugly_count += 1

        labels_flat_np = np.array(labels_flat)
        unique_values = np.unique(labels_flat_np)
        o.write("UNIQUE " + str(len(unique_values)) + '\n')

        label_names = strings_list_without

        o.write(classification_report(labels_flat, preds_flat, target_names=label_names, digits=4))


    conf_mat = confusion_matrix(labels_flat, preds_flat)
    plt.figure(figsize=(10, 7))
    sns.heatmap(conf_mat, annot=True, fmt='g', xticklabels=label_names, yticklabels=label_names, cmap='Blues')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')

    # Save the figure
    plt.savefig(results_dir+f'/confusion_matrix_epoch_{ugly_count}.png')
    plt.close()
    
    tune.report({'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1})

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


texts, span_labels = load_data(data_file)

md_dict = {key: {} for key in strings_list}
md_count = 0

for conversation_labels in span_labels:
    for md in conversation_labels:
        span = texts[md_count][md['start']:md['end']]
        # print(span)
        # input("Press Enter to continue...")

        if span in md_dict[md['label']].keys():
            md_dict[md['label']][span] += 1
        else:
            md_dict[md['label']][span] = 1

    md_count += 1

for md in md_dict.keys():
    print(md, ":", len(md_dict[md].keys()))

flat_labels = set([span['label'] for sublist in span_labels for span in sublist])
label_encoder = LabelEncoder()
label_encoder.fit(list(flat_labels))
label_map = {label: index for index, label in enumerate(label_encoder.classes_)}

print(label_map)

if spanbert_version:
    tokenizer = AutoTokenizer.from_pretrained(spanbert_version)
else:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
encodings = tokenizer(texts, truncation=True, padding='max_length', max_length=magic_number, return_tensors="pt")

aligned_labels = align_labels_with_tokens(encodings, span_labels, label_map, texts)


# random state van 24 bij alle classes, 2 bij kleinste 16
train_texts, remaining_texts, train_labels, remaining_labels = train_test_split(
    texts, aligned_labels, test_size=0.3, random_state=24) #random_state=24
val_texts, test_texts, val_labels, test_labels = train_test_split(
    remaining_texts, remaining_labels, test_size=0.5, random_state=42) #random_state=42

# Check if all categories present
uniques_val = []
for text in val_labels:
    for token in text:
        if token not in uniques_val and token != -100 and token != 0:
            uniques_val.append(token)
a = len(uniques_val)
print("Uniques val", uniques_val, len(uniques_val))

uniques_test = []
for text in test_labels:
    for token in text:
        if token not in uniques_test and token != -100 and token != 0:
            uniques_test.append(token)
b = len(uniques_test)
print("Uniques test", uniques_test, len(uniques_test))

#uniques = []
#for text in train_labels:
#    for token in text:
#        if token not in uniques and token != -100:
#            uniques.append(token)
#c = len(uniques)
#print("Uniques train", uniques, len(uniques))

# GET random_state where both sets have all labels
x = 1
while a != 21 or b != 21: # or c != 22:
    train_texts, remaining_texts, train_labels, remaining_labels = train_test_split(
        texts, aligned_labels, test_size=0.3, random_state=x) #, random_state=x
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        remaining_texts, remaining_labels, test_size=0.5, random_state=x+1) #, random_state=x

    uniques_val = []
    for text in val_labels:
        for token in text:
            if token not in uniques_val and token != -100 and token != 0:
                uniques_val.append(token)
    a = len(uniques_val)
    print(a, "a")

    uniques_test = []
    for text in test_labels:
        for token in text:
            if token not in uniques_test and token != -100 and token != 0:
                uniques_test.append(token)
    b = len(uniques_test)
    print(b, "b")
    
#    uniques_train = []
#    for text in train_labels:
#        for token in text:
#            if token not in uniques_train and token != -100:
#                uniques_train.append(token)
#    c = len(uniques_train)
#    print(c, "c")
    print(x)

    x += 1
    
print("Uniques val", uniques_val, len(uniques_val))
print("Uniques test", uniques_test, len(uniques_test))
#print("Uniques train", uniques_train, len(uniques_train))

train_dataset = create_dataset(train_texts, train_labels)
val_dataset = create_dataset(val_texts, val_labels)
test_dataset = create_dataset(test_texts, test_labels)

def train_model_tune(config):
    if device == "gpu":
        tune.utils.wait_for_gpu()
    model = AutoModelForTokenClassification.from_pretrained(spanbert_version, num_labels=len(label_map))
    training_args = TrainingArguments(
        output_dir="results",
        num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=16,
        warmup_steps=config['warmup'],
        weight_decay=config['decay'],
        learning_rate=config['learning_rate'],
        logging_dir='./logs',
        evaluation_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        report_to="none"
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    
def train_model(config):
    model = AutoModelForTokenClassification.from_pretrained(spanbert_version, num_labels=len(label_map))

    training_args = TrainingArguments(
        output_dir="results",
        num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=16,
        warmup_steps=config['warmup'],
        weight_decay=config['decay'],
        learning_rate=config['learning_rate'],
        logging_dir='./logs',
        evaluation_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        report_to="none",
        dataloader_drop_last=True
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    return model, trainer
    
if premodel:
    if hypertune:
        tune_scheduler = ASHAScheduler(metric="f1", mode="max", max_t=20, grace_period=4, reduction_factor=2)
        reporter = CLIReporter(metric_columns=["f1", "precision", "recall", "accuracy", "training_iteration"],
        parameter_columns={
            "weight_decay": "decay",
            "learning_rate": "learning_rate",
            "per_device_train_batch_size": "batch_size/gpu",
            "num_train_epochs": "epochs",
            "warmup": "warmup",
        })
        if device == "gpu":
            resources = {"cpu": 2, "gpu": 1}
            #if arch=="modern":
            #    resources = {"cpu": 16, "gpu": 1}
            #else:
            #    resources = {"cpu": 16, "gpu": 4}
        else:
            resources = {"cpu": 120, "gpu": 0}
            
        #epochs = tune.randint(2, 5)
        #if arch == "spanbert":
        epochs = tune.randint(5, 21)

        analysis = tune.run(
            train_model_tune,
            config={
                "epochs": epochs,
                "batch_size": tune.randint(4, 32),
                "learning_rate": tune.loguniform(1e-5, 5e-5),
                "warmup": tune.lograndint(100, 1000),
                "decay": tune.uniform(0.001, 0.1),
            },
            num_samples=60,
            scheduler=tune_scheduler,
            progress_reporter=reporter,
            resources_per_trial=resources,
            search_alg = HyperOptSearch(metric="f1", mode="max", n_initial_points=20),
            max_failures=4
        )

        best_config = analysis.get_best_config(metric="f1", mode="max")
        print("Best Hyperparameters Found for " + arch + " " + premodel + " :", best_config)
        
        model, trainer = train_model(best_config)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

    else:
        config={
            "epochs": epochs,
            "batch_size": batchsize,
            "learning_rate": learningrate,
            "warmup": warmup,
            "decay": decay,
        }
        model, trainer = train_model(config)
        
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

else:
    #Otherwise, load a model for evaluation
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    
# Set up the Trainer for evaluation
    training_args = TrainingArguments(
        output_dir=results_dir,
        per_device_eval_batch_size=16,
        logging_dir='./logs',
        evaluation_strategy="no",  # No training or epoch evaluation, just inference
        dataloader_drop_last=True
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

trainer.evaluate(eval_dataset=test_dataset)

# Prediction examples
predictions_output = trainer.predict(test_dataset)

logits = predictions_output.predictions
pred_labels = predictions_output.label_ids
metrics = predictions_output.metrics

predicted_classes = np.argmax(logits, axis=-1)

# Get the input IDs from the test dataset (these are the tokenized inputs)
input_ids = [test_dataset[idx]['input_ids'] for idx in range(len(test_dataset))]

# Decode the input IDs back into tokens
tokens = [tokenizer.convert_ids_to_tokens(ids) for ids in input_ids]

output_file = results_dir + "/predictions.csv"

# Open the file in write mode
with open(output_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    
    # Write header
    writer.writerow(["Index", "Token", "Prediction", "True Label", "Correct"])
    
    # Write each token, its prediction, true label, and correctness
    for i, (token_seq, pred_seq, true_seq) in enumerate(zip(tokens, predicted_classes, pred_labels)):
        # For each sentence or text, iterate over its tokens and align with predictions and true labels
        for token, pred, true_label in zip(token_seq, pred_seq, true_seq):
            # Map numeric predictions and true labels to their category names
            pred_label = reversed_map[pred]
            true_label_name = reversed_map[true_label]
            # Check if prediction matches the true label
            correctness = "Correct" if pred == true_label else "Incorrect"
            writer.writerow([i, token, pred_label, true_label_name, correctness])
        # Add a blank line between sequences for better readability (optional)
        writer.writerow([])

print(f"Aligned token predictions with correctness saved to {output_file}")
