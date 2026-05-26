import torch
from types import MethodType
from transformers.generation.utils import GenerationMixin
import inspect
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from judgement_with_scores.qwen_image_processor import Qwen2VLImageProcessorTorch
from transformers import LogitsProcessor

class RawLogitsCollector(LogitsProcessor):
    def __init__(self):
        self.collected_logits = []

    def __call__(self, input_ids, scores):
        self.collected_logits.append(scores) 
        return scores  

def filter_tokens(user_prompt):
    tokens = user_prompt.split()
    stop_words = ["and", "an", "the", "a"] # set(stopwords.words('english')).union({"and", "an", "the"})
    valid_tokens = [token for token in tokens if token.lower() not in stop_words]
    return valid_tokens

def prepare_Qwen_conversation_template(prompt, processor):

    conversation = [
        {
            "role": "system",
            "content": "You are an assistant tasked with evaluating the semantic consistency between a textual description and an image."
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"""
    Given the following text, independently assess the presence and accuracy of each word's semantic representation within the provided image. For each word, assign a score (from 0 to 9) strictly based on the following criteria:

    - A high score (close to 9) indicates the object or concept clearly exists in the image, is correctly characterized, and realistically depicted.
    - A low score (close to 0) must be given if the concept does NOT clearly exist, is inaccurately represented, or depicted unrealistically. Importantly, evaluate each word independently; do NOT let the presence or absence of other concepts influence your scoring.

    Text: {prompt}

    Respond strictly in the following JSON format:
    [
        {{example_word_1: 4}},
        {{example_word_2: 9}}
        ...
    ]

    Do NOT include any explanations, additional text, or deviations from the requested format.
    """},
            ],
        }
    ]


    conversation = processor.apply_chat_template(conversation, add_generation_prompt=True)
    return conversation


def get_responses_with_Qwen_independently(image, conversation, processor, model, torch_dtype,
                                        output_pure_generated_text=False,
                                        split_source=None):

    if torch_dtype is torch.bfloat16:
        image = image.float().half()

    inputs = processor(
        images=image,
        text=conversation,
        return_tensors="pt",
        padding=True,
        truncation=True,
        do_rescale=False,
    ).to(model.device, dtype=torch_dtype)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=128
    )

    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0]

    if output_pure_generated_text:
        return generated_text
    else:
        if split_source == "json":
            scores = eval(generated_text)
            return scores



@torch.no_grad()
def get_token_level_logits(image, prompt, processor, model, torch_dtype, max_new_tokens=50):

    valid_tokens_list = filter_tokens(prompt)

    conversation = prepare_Qwen_conversation_template(prompt, processor)

    if image.dtype is torch.bfloat16:
        image = image.float().half()
        # print("[Type change] bfloat16 -> float16", image.dtype)
    elif image.dtype is torch.float32:
        # print("[Type not change] keep float32", image.dtype)
        pass


    inputs = processor(
        images=image,
        text=conversation,
        return_tensors="pt",
        padding=True,
        truncation=True,
        do_rescale=False,
    ).to(model.device, dtype=torch_dtype)

    my_image_processor = Qwen2VLImageProcessorTorch(do_rescale=False)
    imagefeature_output = my_image_processor(
                        image,
                        return_tensors="pt"
                    )
    
    processed_image = imagefeature_output["pixel_values"].to(model.device, dtype=torch_dtype) 
    grid_thw = imagefeature_output["grid_thw"] # .to(model.device, dtype=torch_dtype) 

    inputs["image_grid_thw"] = grid_thw
    inputs["pixel_values"] = processed_image

    undecorated_generate = inspect.unwrap(GenerationMixin.generate)

    def grad_enabled_generate(self, *args, **kwargs):
        with torch.enable_grad():
            return undecorated_generate(self, *args, **kwargs)

    model.generate = MethodType(grad_enabled_generate, model)

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    
    collector = RawLogitsCollector()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens, # 50 originally
        output_scores=True, 
        return_dict_in_generate=True,
        logits_processor=[collector],
    )

    output_ids = outputs.sequences


    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0]

    token_score_mixed_json = eval(generated_text)

    # achieve each individual word's map
    single_token2score_map = {}
    overlap_token_counts_list = []
    for item in token_score_mixed_json:
        for phrase, value in item.items():
            overlap_token_counts_list.append(len(phrase.split()))
            for word in phrase.split():
                single_token2score_map[word] = value

    all_judged_tokens_list = list(single_token2score_map.keys())

    all_logits = collector.collected_logits

    next_valid_score_indicator = False
    extracted_logits = torch.zeros((len(all_judged_tokens_list), 10), dtype=torch_dtype).to(model.device)
    start_indice = 0
    for logits in all_logits:
        predicted_token_id = torch.argmax(logits).item()
        
        if next_valid_score_indicator:
            extracted_logit = logits[0, 15:25]
            begin_indice_in_logits = sum(overlap_token_counts_list[:start_indice]) if start_indice != 0 else start_indice
            extracted_logits[begin_indice_in_logits:begin_indice_in_logits + overlap_token_counts_list[start_indice], 
                             :] = extracted_logit.to(torch_dtype)
            start_indice = start_indice + 1

        next_valid_score_indicator = True if predicted_token_id == 220 else False


    return extracted_logits, single_token2score_map
