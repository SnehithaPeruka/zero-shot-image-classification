import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt
model_id="runwayml/stable-diffusion-v1-5"
pipe=StableDiffusionPipeline.from_pretrained(
    model_id
).to("cuda")
prompts=[
    "A city surrounded with beatiful gardens",
    "A child is playing with a god",
    "A farmer is cultivate crop"
]
for prompt in (prompts):
  result= pipe(prompt).images[0]
  plt.figure(figsize=(8,6))
  plt.axis("off")
  plt.imshow(result)
  plt.show() 
