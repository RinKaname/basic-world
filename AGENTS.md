# AGENTS.md — RinKaname/basic-world

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Architecture & Project Notes

- The training configuration in 'train.py' uses a sequence length (T) of 16 to ensure the model has enough contextual memory to learn cause-and-effect logic chains from the dataset.
- The custom AmadeusRNN model is configured to stop generation automatically upon predicting the '[EOS]' token (ID 2) or '[PAD]' token (ID 0).
- The basic-world simulation uses a custom tokenization approach where every single unique word is mapped directly to exactly one token, with the period '.' explicitly mapped to an '[EOS]' token (ID 2). The core vocabulary dataset is maintained in 'text/world_word.txt'.
- The training dataset 'text/world_word.txt' is augmented using 'text/add_logic.py', which injects cause-and-effect logic sequences (e.g., 'He Is Thirsty. He Walk River. He Drink Water.') so the model learns proper survival consequences.
- When the SLM triggers a safety fallback due to hallucinated or un-parsable text, the original raw output must be logged alongside the fallback action for debugging purposes.
- The project includes a text-based survival life-sim prototype in 'text/game.py', which handles action parsing for the constrained vocabulary, zone-based exploration, survival mechanics (including gathering, crafting, and cooking), and supports both Player Co-op and Agent-only modes. AI agents dynamically use the trained AmadeusRNN model to predict their actions based on their current state.
- The user prefers saving models in .safetensors format rather than .pth.
- The project uses PyTorch for the custom AmadeusRNN language model, structured modularly across 'tokenizer.py', 'model.py', and 'train.py'.
- The user has an RTX 3060M GPU with 6GB VRAM; code involving GPU usage should dynamically check for CUDA availability (device-agnostic).
- The 'basic-world' repository is a conceptual project exploring a simulated environment where AI agents communicate in a highly constrained 'Basic English' vocabulary using very small language models.
- Once a plan is created and approved, execute autonomously without asking for further confirmation or additional questions unless absolutely necessary.
