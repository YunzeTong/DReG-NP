import torch
from torchvision import transforms
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, AutoTokenizer
from PIL import Image

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils.tool_utils import resize_image


def whole_prompt_evaluation_template(prompt, processor):

    conversation = [
        {
            "role": "system",
            "content": "You are an assistant tasked with evaluating the alignment between a description and an image."
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": (
                    "Evaluate how well the image matches the following description. "
                    "Consider the presence, accuracy, and layout of key objects and relationships. "
                    "Respond with a single integer from 0 to 99, where:\n"
                    "99 = Perfect alignment\n"
                    "0 = Completely unrelated\n\n"
                    f"Description: {prompt}"
                )},
            ],
        }
    ]


    conversation = processor.apply_chat_template(conversation, add_generation_prompt=True)
    return conversation


def get_responses_with_Qwen_independently(image, conversation, processor, model, torch_dtype):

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
        max_new_tokens=50,
        temperature=0.0,
        do_sample=False,
        top_p=1.0,
        top_k=0
    )

    # print("output ids:", output_ids.shape)
    # generated_full_text = processor.batch_decode(
    #     output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    # )[0]
    # print(generated_full_text)

    # print("input_ids:", inputs.input_ids.shape)

    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0]

    # print("generated_ids:", generated_ids[0].shape)

    return generated_text


class QwenEvaluator:
    def __init__(self, device, torch_dtype):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch_dtype
        ).to(device) 
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.torch_dtype = torch_dtype

    def evaluate(self, prompt, image_path, image_size=256):
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image).to("cuda")

        image = resize_image(image, image_size).to(self.torch_dtype)

        conversation = whole_prompt_evaluation_template(prompt, self.processor)

        generated_text = get_responses_with_Qwen_independently(image, conversation, self.processor, self.model, self.torch_dtype)

        return int(generated_text)
    
    def another_evaluate(self, prompt, image, image_size=256):
        image = image.squeeze(0)
        image = resize_image(image, image_size)
        image_ = image.to(dtype=self.torch_dtype)
        conversation = whole_prompt_evaluation_template(prompt, self.processor)
        generated_text = get_responses_with_Qwen_independently(image_, conversation, self.processor, self.model, self.torch_dtype)
        return int(generated_text)


