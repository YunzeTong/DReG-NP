import ImageReward as RM

class ImageRewardEvaluator:
    def __init__(self, device="cuda"):
        self.model = RM.load("ImageReward-v1.0", device=device)



    def evaluate(self, prompt, image_path):
        """
        Evaluate image quality using ImageReward model.
        The image input can be either a path or Image object.
        """

        score = self.model.score(prompt, image_path)
        return score

