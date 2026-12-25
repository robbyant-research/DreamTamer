"""Model factories for the common RL runner."""
from models.policies import genie, dreamdojo, ctrlworld

MODELS = {"genie": genie.build, "dreamdojo": dreamdojo.build, "ctrlworld": ctrlworld.build}

def build_backend(config, output):
    return MODELS[config["backend"]](config["model"], config["sampling"]["eta"], output)
