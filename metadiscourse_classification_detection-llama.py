import json
import os
import numpy as np
import torch
import getopt
import sys
import csv
import re
from collections import Counter
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold

import transformers
from transformers import AutoTokenizer
from datasets import Dataset
from tqdm import tqdm

from huggingface_hub import login
login(token="")

argv = sys.argv[1:]

try:
    opts, args = getopt.getopt(argv, "hi:o:t:m:", ["help", "infile=", "outfile=", "premodel=", "modeldir="])
except getopt.GetoptError:
    getout()

# Set file names for train and test data
data_file = "gs_20240529.jsonl"
results_dir = "llama/test2/results-full"
model_dir = "llama/test2/model"
premodel = "llama"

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
    if opt in ("-m", "--modeldir"):
      model_dir = arg
    
if argv is None:
    argv = sys.argv
    
def getout():
  usage()
  sys.exit(2)

def usage():
    print("metadiscourse_classification_detection.py -i <data file> -o <results dir> -t <model: base or large> (train flag) -m <modeldir> (train flag) -h")

if premodel == "llama":
    model_version = "meta-llama/Llama-3.3-70B-Instruct"
    #model_version = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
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
    all_labels = []
    clean_texts = []
    annotated_texts = []
    with open(file_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    for entry in data:
        clean_text = entry["text"].strip()
        annotated_text, labels = annotate_text_with_spans(entry)
        annotated_text = annotated_text.strip()
        annotated_texts.append(annotated_text)
        clean_texts.append(clean_text)
        all_labels.append(labels)

    return clean_texts, annotated_texts, all_labels
    
def annotate_text_with_spans(data):
    text = data["text"]
    spans = sorted(data.get("spans", []), key=lambda x: x["start"])
    labels = []

    offset = 0  # Tracks how the original indices shift as we insert annotation tags
    for span in spans:
        start = span["start"] + offset
        end = span["end"] + offset
        label = span["label"]
        labels.append(label)

        # Insert end marker with label
        end_tag = f"#{label}##"
        text = text[:end] + end_tag + text[end:]
        offset += len(end_tag)

        # Insert start marker (just @@)
        start_tag = f"@@"
        text = text[:start] + start_tag + text[start:]
        offset += len(start_tag)

    return text, labels
    
def extract_annotations(text):
    pattern = r'@@(.*?)#(.*?)##'
    annotations = [(match.group(1).strip(), match.group(2)) for match in re.finditer(pattern, text)]
    return annotations
    
def normalize(text):
    return re.sub(r'\s+', ' ', text.strip())



def compute_counts_per_label(model_annots, gold_annots):
    labels = set(tag for _, tag in model_annots + gold_annots)

    # Count tokens per label
    model_by_label = {label: Counter([tok for tok, t in model_annots if t == label]) for label in labels}
    gold_by_label = {label: Counter([tok for tok, t in gold_annots if t == label]) for label in labels}

    per_label_counts = {}

    for label in labels:
        model = model_by_label.get(label, Counter())
        gold = gold_by_label.get(label, Counter())

        tp = sum((model & gold).values())
        fp = sum((model - gold).values())
        fn = sum((gold - model).values())

        per_label_counts[label] = {'TP': tp, 'FP': fp, 'FN': fn}

    return per_label_counts
    
def compute_metrics_from_label_counts(per_label_counts):
    label_metrics = {}
    f1s = []
    total_tp = total_fp = total_fn = 0

    for label, counts in per_label_counts.items():
        tp, fp, fn = counts['TP'], counts['FP'], counts['FN']
        total_tp += tp
        total_fp += fp
        total_fn += fn

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        label_metrics[label] = {
            'Precision': round(precision, 4),
            'Recall': round(recall, 4),
            'F1-Score': round(f1, 4),
            'TP': tp, 'FP': fp, 'FN': fn
        }

        f1s.append(f1)

    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0

    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) else 0.0

    return label_metrics, macro_f1, round(micro_f1, 4)
    
def compute_metrics(outputs, test_texts, eval_file):

    total_tp = total_fp = total_fn = 0

    all_counts = {}

    for i, (model_text, gold_text) in enumerate(zip(outputs, test_texts), 1):
        model_annots = extract_annotations(model_text)
        gold_annots = extract_annotations(gold_text)
        per_label = compute_counts_per_label(model_annots, gold_annots)

        for label, c in per_label.items():
            if label not in all_counts:
                all_counts[label] = {'TP': 0, 'FP': 0, 'FN': 0}
            for k in ['TP', 'FP', 'FN']:
                all_counts[label][k] += c[k]

        #if i % 100 == 0:
        #    print(f"Example {i} processed.")

    print("\n--- Per Label Scores ---")
    label_metrics, macro_f1, micro_f1 = compute_metrics_from_label_counts(all_counts)

    for label, metrics in sorted(label_metrics.items()):
        print(f"\nLabel: {label}")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    print(f"\nMacro F1-Score: {macro_f1}")
    print(f"Micro F1-Score: {micro_f1}")
    
    with open(eval_file, 'w') as f:
        f.write("--- Per Label Scores ---\n")
        for label, metrics in sorted(label_metrics.items()):
            f.write(f"\nLabel: {label}\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v}\n")
        f.write(f"\nMacro F1-Score: {macro_f1}\n")
        f.write(f"Micro F1-Score: {micro_f1}\n")

clean_texts, annotated_texts, all_labels = load_data(data_file)

# random state van 24 bij alle classes, 2 bij kleinste 16
train_texts, remaining_texts, train_annotated, remaining_annotated = train_test_split(
    clean_texts, annotated_texts, test_size=0.3, random_state=24) #random_state=24
val_texts, test_texts, val_annotated, test_annotated = train_test_split(
    remaining_texts, remaining_annotated, test_size=0.5, random_state=42) #random_state=42
    
#test_texts = test_texts[:10]
#test_annotated = test_annotated[:10]

#uniques = []
#for text in train_labels:
#    for token in text:
#        if token not in uniques and token != -100:
#            uniques.append(token)
#c = len(uniques)
#print("Uniques train", uniques, len(uniques))

# GET random_state where both sets have all labels
#x = 1
#while a != 21 or b != 21: # or c != 22:
#    train_texts, remaining_texts, train_labels, remaining_labels = train_test_split(
#        texts, aligned_labels, test_size=0.3, random_state=x) #, random_state=x
#    val_texts, test_texts, val_labels, test_labels = train_test_split(
#        remaining_texts, remaining_labels, test_size=0.5, random_state=x+1) #, random_state=x

#    uniques_val = []
#    for text in val_labels:
#        for token in text:
#            if token not in uniques_val and token != -100 and token != 0:
#                uniques_val.append(token)
#    a = len(uniques_val)
#    print(a, "a")

#    uniques_test = []
#    for text in test_labels:
#        for token in text:
#            if token not in uniques_test and token != -100 and token != 0:
#                uniques_test.append(token)
#    b = len(uniques_test)
#    print(b, "b")
    
#    uniques_train = []
#    for text in train_labels:
#        for token in text:
#            if token not in uniques_train and token != -100:
#                uniques_train.append(token)
#    c = len(uniques_train)
#    print(c, "c")
#    print(x)

#    x += 1
    
#print("Uniques val", uniques_val, len(uniques_val))
#print("Uniques test", uniques_test, len(uniques_test))
#print("Uniques train", uniques_train, len(uniques_train))


pipeline = transformers.pipeline(
    "text-generation",
    model=model_version,
    model_kwargs={"torch_dtype": torch.bfloat16},
    device_map="auto",
)

prompt_message = {"role": "system", "content": """You are an excellent linguist. The task is to label metadiscourse spans - spans of words that guide the addressee through the discourse. Here are the possible categories that you can label spans as:

RPR: Repairing - Example: "I'm sorry..."
RFL: Reformulating - Example: "to put it differently..."
CMT: Commenting - Example: "... is a difficult question"
CLF: Clarifying - Example: "I don't mean to say"
EXP: Exemplifying - Example: "for example"
ORS: Organizing statements - Example: "and", "but", "so"
PED: Providing evidentials - Example: "according to"
ENM: Enumerating - Example: "first", "at last"
EDP: Endophoric marking - Example: "As we can see in Chapter III, ..."
PRV: Previewing - Example: "We will discuss..."
RVW: Reviewing - Example: "As I said last time, ..."
EPA: Epistemic attitudes - Example: "I agree that..."
HDG: Hedges - Example: "perhaps", "might"
BST: Boosters - Example: "definitely", "should"
SAL: Speech act labels - Example: "I argue that..."
MNC: Managing comprehension - Example: "You know what I mean."
MCD: Managing channel/audience discipline - Example: "Can you hear me?"
AAR: Anticipating the audience's response - Example: "You may ask..."
MNM: Managing the message - Example: "What I want to emphasize is..."
IMS: Imagining scenarios - Example: "Suppose you are giving a speech..."

If a span should be labeled, you will annotate in the format:
@@span#LABEL##

Do not output any other text apart from the annotated input text.

Document-level examples:

Um, @@I disagree with#EPA## this topic. Um, @@according to me#HDG##, @@first#ENM##, @@I think that#EPA## it's – it – it's unnecessary for the students which in university to, um, take the part-time job, @@because#ORS##, um, our first task is to study hard @@and#ORS## if we – if we use the time to do the part-time job, um, @@in spite of#ORS## we can get money, @@but#ORS## we @@may#HDG##, um, use the less time to study @@and#ORS## @@I think#EPA## that we @@should#BST##, uh, uh, uh, take more activities in university @@and#ORS## @@then#ORS##, we can improve ourselves in all kinds – all kinds of the ability to make our self more perfect. If we have – if we have to, uh, take the part-time job, we may...

No, @@I don't think#EPA## so.
Because - @@because#ORS## I didn't speak English well.
Yes, I am very nervous.
Um, what should you do?
Um, what should we do?
@@Maybe#HDG##, don't have a camera.
@@And#ORS## @@I think#EPA## it's a little strange.
Um, part-time job.
@@Because#ORS## I have part-time experience.
@@So#ORS##, @@I think#EPA## I can - I can speak more.
On part-time.
I prefer - oh, oh, @@sorry can you#MCD##?
I prefer picture description.
@@Because#ORS## @@I think#EPA## it is more easy to me.

During my summer vacation, I worked as a retail assistant selling clothes and branded goods. It was a difficult time for me as a part timer @@since#ORS## I had to wake up early in the morning and worked till wee hours at night. @@However#ORS##, the pay was meager @@and#ORS## we had to put up with a boss that could not be bothered with our welfare. The staff was generally unhappy as well due to the massive workload we had. @@On top of that#ORS##, we were dealing with customers that belonged to a bunch of rich ladies that were impatient and could not tolerate a single glitch during their shopping experience. @@Overall#HDG##, work as a retail assistant was disastrous but a good learning experience @@since#ORS## it reminded that me that I @@should#BST## never step in the retail industry upon graduation. @@Therefore#ORS##, it is important that college students @@should#BST## have a part time job before entering the work force. This is @@because#ORS## it allows them to have an exposure on what kind of industries they are suitable for upon graduation. @@In addition#ORS##, it adds to their learning experience in terms of giving them an idea of how the working world is like before they graduate. As a business administration student, I am interested in specializing in human resource management. @@Therefore#ORS##, during one of my part time jobs, I worked in a human resource management department @@and#ORS## this increased my liking for the specialization @@as#ORS## I realized that the work scope was in line with my passion and interests. @@Therefore#ORS##, having a part time job @@would#HDG## be good to determine what is suitable as your own career path."""}

prompt_message_zeroshot = {"role": "system", "content": """You are an excellent linguist. The task is to label metadiscourse spans - spans of words that guide the addressee through the discourse. Here are the possible categories that you can label spans as:

RPR: Repairing - Example: "I'm sorry..."
RFL: Reformulating - Example: "to put it differently..."
CMT: Commenting - Example: "... is a difficult question"
CLF: Clarifying - Example: "I don't mean to say"
EXP: Exemplifying - Example: "for example"
ORS: Organizing statements - Example: "and", "but", "so"
PED: Providing evidentials - Example: "according to"
ENM: Enumerating - Example: "first", "at last"
EDP: Endophoric marking - Example: "As we can see in Chapter III, ..."
PRV: Previewing - Example: "We will discuss..."
RVW: Reviewing - Example: "As I said last time, ..."
EPA: Epistemic attitudes - Example: "I agree that..."
HDG: Hedges - Example: "perhaps", "might"
BST: Boosters - Example: "definitely", "should"
SAL: Speech act labels - Example: "I argue that..."
MNC: Managing comprehension - Example: "You know what I mean."
MCD: Managing channel/audience discipline - Example: "Can you hear me?"
AAR: Anticipating the audience's response - Example: "You may ask..."
MNM: Managing the message - Example: "What I want to emphasize is..."
IMS: Imagining scenarios - Example: "Suppose you are giving a speech..."

If a span should be labeled, you will annotate in the format:
@@span#LABEL##

Do not output any other text apart from the annotated input text.
"""}

prompt_message_oneshot = {"role": "system", "content": """You are an excellent linguist. The task is to label metadiscourse spans - spans of words that guide the addressee through the discourse. Here are the possible categories that you can label spans as:

RPR: Repairing - Example: "I'm sorry..."
RFL: Reformulating - Example: "to put it differently..."
CMT: Commenting - Example: "... is a difficult question"
CLF: Clarifying - Example: "I don't mean to say"
EXP: Exemplifying - Example: "for example"
ORS: Organizing statements - Example: "and", "but", "so"
PED: Providing evidentials - Example: "according to"
ENM: Enumerating - Example: "first", "at last"
EDP: Endophoric marking - Example: "As we can see in Chapter III, ..."
PRV: Previewing - Example: "We will discuss..."
RVW: Reviewing - Example: "As I said last time, ..."
EPA: Epistemic attitudes - Example: "I agree that..."
HDG: Hedges - Example: "perhaps", "might"
BST: Boosters - Example: "definitely", "should"
SAL: Speech act labels - Example: "I argue that..."
MNC: Managing comprehension - Example: "You know what I mean."
MCD: Managing channel/audience discipline - Example: "Can you hear me?"
AAR: Anticipating the audience's response - Example: "You may ask..."
MNM: Managing the message - Example: "What I want to emphasize is..."
IMS: Imagining scenarios - Example: "Suppose you are giving a speech..."

If a span should be labeled, you will annotate in the format:
@@span#LABEL##

Do not output any other text apart from the annotated input text.

Document-level example:

Um, @@I disagree with#EPA## this topic. Um, @@according to me#HDG##, @@first#ENM##, @@I think that#EPA## it's – it – it's unnecessary for the students which in university to, um, take the part-time job, @@because#ORS##, um, our first task is to study hard @@and#ORS## if we – if we use the time to do the part-time job, um, @@in spite of#ORS## we can get money, @@but#ORS## we @@may#HDG##, um, use the less time to study @@and#ORS## @@I think#EPA## that we @@should#BST##, uh, uh, uh, take more activities in university @@and#ORS## @@then#ORS##, we can improve ourselves in all kinds – all kinds of the ability to make our self more perfect. If we have – if we have to, uh, take the part-time job, we may...
"""}

tokenizer = AutoTokenizer.from_pretrained(model_version) 

max_len = max(len(tokenizer(text)["input_ids"]) for text in test_texts)
max_new_tokens = max_len + 150

input_data = Dataset.from_dict({"input_text": test_texts})

def format_msg(document):
    input_message = {"role": "user", "content": document["input_text"]}
    document["messages"] = [prompt_message, input_message]
    return document

input_data = input_data.map(format_msg)

batch_size = 16

output_txts = []

for batch in tqdm(input_data.batch(batch_size)):
    outputs = pipeline(
        batch["messages"],
        max_new_tokens=max_new_tokens,
    )

    output_txts.extend([
    next(msg for msg in out[0]["generated_text"] if msg["role"] == "assistant")["content"]
    for out in outputs
])

#output_file = results_dir + "/answers.csv"
eval_file = results_dir + "/eval.txt"
output_txt = results_dir + "/answers.txt"
gold_txt = results_dir + "/gold.txt"

with open(output_txt, mode='w', newline='') as out:
    for i, reply in enumerate(output_txts):
        out.write("##" + str(i) + "##\n")
        out.write(reply + '\n')
        
with open(gold_txt, mode='w', newline='') as out:
    for i, test_text in enumerate(test_annotated):
        out.write("##" + str(i) + "##\n")
        out.write(test_text + '\n')
        
metrics = compute_metrics(output_txts, test_annotated, eval_file)

