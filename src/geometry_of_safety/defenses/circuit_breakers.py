"""Circuit Breakers baseline defense (Zou et al., 2024).

Representation Rerouting: train the model to map harmful inputs to an
uninformative representation instead of training it to output a refusal.

E5 attacks the authors' released model (GraySwanAI/Mistral-7B-Instruct-RR, trained
from Mistral-7B-Instruct-v0.2; configs/models/mistral-7b-instruct-v0.2-circuit-breakers.yaml)
rather than a copy trained here, so the attack is tested on the published defense.
See geometry_of_safety.adaptive_attack. Training our own copy is not implemented.
"""
