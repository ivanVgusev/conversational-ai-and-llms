#!/usr/bin/env python
# coding: utf-8

# In[1]:


# https://huggingface.co/blog/dvgodoy/fine-tuning-llm-hugging-face


# In[2]:


import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


# In[ ]:


RANDOM_SEED = 42

DATASET_LIMIT = 20000
NUM_TRAIN_EPOCHS = 10


# In[3]:


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float32
)
repo_id = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    repo_id, device_map="cuda:0", quantization_config=bnb_config
)


# In[4]:


print(model.get_memory_footprint()/1e6)


# In[5]:


model


# In[6]:


model = prepare_model_for_kbit_training(model)

config = LoraConfig(
    r=8,
    lora_alpha=16,
    bias="none",
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
    target_modules=[
        'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'
    ],
)

model = get_peft_model(model, config)


# In[7]:


model


# In[ ]:


dataset = load_dataset("Mitchins/gruk-sft")

dataset = (
    dataset["train"]
    .shuffle(seed=RANDOM_SEED)
    .select(range(DATASET_LIMIT))
    .train_test_split(test_size=0.2, seed=RANDOM_SEED)
)

dataset["test"].save_to_disk("./test")


# In[9]:


dataset


# In[10]:


def format_dataset(examples):
    if isinstance(examples["prompt"], list):
        output_texts = []
        for i in range(len(examples["prompt"])):
            converted_sample = [
                {"role": "user", "content": examples["prompt"][i]},
                {"role": "assistant", "content": examples["completion"][i]},
            ]
            output_texts.append(converted_sample)
        return {'messages': output_texts}
    else:
        converted_sample = [
            {"role": "user", "content": examples["prompt"]},
            {"role": "assistant", "content": examples["completion"]},
        ]
        return {'messages': converted_sample}


# In[11]:


dataset = dataset.rename_column("instruction", "prompt")
dataset = dataset.rename_column("response", "completion")
dataset = dataset.map(format_dataset)

dataset = dataset.remove_columns(
    ['prompt', 'completion', 'type', 'source', 'bucket', 'dataset_split', 'patch_v', 'prompt_v', 'patch_role', 'source_stage']
)

train_dataset = dataset["train"]
test_dataset = dataset["test"]


# In[12]:


messages = train_dataset[0]["messages"]


# In[13]:


tokenizer = AutoTokenizer.from_pretrained(repo_id)
tokenizer.pad_token = tokenizer.unk_token
tokenizer.pad_token_id = tokenizer.unk_token_id


# In[14]:


tokenizer.chat_template = tokenizer.chat_template.replace(
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "You are Gruk, a caveman. Answer questions in simple caveman English."
)


# In[15]:


print(tokenizer.apply_chat_template(messages, tokenize=False))


# In[ ]:


sft_config = SFTConfig(
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    gradient_accumulation_steps=1,
    per_device_train_batch_size=16,
    auto_find_batch_size=True,

    max_length=256,
    packing=True,
    num_train_epochs=NUM_TRAIN_EPOCHS,

    logging_dir='./logs',
    output_dir='./gruk_qwen/more_data_more_epochs',
    report_to='none',

    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    save_only_model=False,

    bf16=torch.cuda.is_bf16_supported(including_emulation=False)
)


# In[ ]:


trainer = SFTTrainer(
    model=model.base_model.model, # type: ignore
    peft_config=config,
    processing_class=tokenizer,
    args=sft_config,
    train_dataset=train_dataset,
)


# In[ ]:


trainer.train(resume_from_checkpoint=False)

trainer.save_model()
