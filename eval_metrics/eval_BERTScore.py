import torch
from torchvision import transforms
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoModel
from PIL import Image
import os
import sys
from pathlib import Path
import torch.nn.functional as F

sys.path.append(str(Path(__file__).parent.parent))





class BERTScoreEvaluator:
    def __init__(self, device, torch_dtype, path2description, max_new_tokens=100):
        self.qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch_dtype
        ).to(device) # .to(args.validate_model_device)
        self.qwen_processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        self.qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

        self.BERT_tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-xlarge")
        self.BERT_model = AutoModel.from_pretrained("microsoft/deberta-xlarge").to(device)
        


        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        self.torch_dtype = torch_dtype
        self.device = device

        self.path2description = path2description
        if not os.path.exists(path2description):
            os.makedirs(path2description, exist_ok=True)

        self.max_new_tokens = max_new_tokens

    def generate_description(self, image, postfix):

        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                    },
                    {"type": "text", "text": "Please directly describe this image in no more than 50 words, avoiding any irrelevant hints."},
                ],
            } # Please direcly describe this image without irrelevant hints.
        ]

        # Preprocess the inputs
        text_prompt = self.qwen_processor.apply_chat_template(conversation, add_generation_prompt=True)

        inputs = self.qwen_processor(
            text=[text_prompt], images=[image], padding=True, return_tensors="pt"
        )
        inputs = inputs.to(self.device)

        with torch.no_grad():
            output_ids = self.qwen_model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        output_text_list = self.qwen_processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )

        with open(f"{self.path2description}/{postfix}.txt", "w", encoding="utf-8") as f:
            f.write(output_text_list[0] + "\n")

        return output_text_list[0]
    
    @torch.no_grad()
    def evaluate(self, prompt, image_path, image_size=256):
        """
        image: PIL.Image, 有convert("RGB")
        """
        image = Image.open(image_path).convert("RGB")
        
        # image = self.transform(image).to("cuda")
        # image = resize_image(image, image_size).to(self.torch_dtype)

        image = image.resize((image_size, image_size))

        postfix = image_path.split("/")[-1][:-4]

        if os.path.exists(f"{self.path2description}/{postfix}.txt"):
            with open(f"{self.path2description}/{postfix}.txt", "r", encoding="utf-8") as f:
                description = f.readline()
        else:
            description = self.generate_description(image, postfix)

        reference_tokens = self.BERT_tokenizer(prompt, return_tensors="pt").to(self.device)
        reference_embedding = self.BERT_model(**reference_tokens).last_hidden_state
        reference_embedding = F.normalize(reference_embedding, p=2, dim=-1)


        description_tokens = self.BERT_tokenizer(description, return_tensors="pt").to(self.device)
        description_embedding = self.BERT_model(**description_tokens).last_hidden_state
        description_embedding = F.normalize(description_embedding, p=2, dim=-1)

        similarity_matrix = torch.matmul(reference_embedding, description_embedding.transpose(1, 2))

        recall_per_token = similarity_matrix.max(dim=2).values
        recall = recall_per_token.mean().item()

        return recall