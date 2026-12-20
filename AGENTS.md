# Project: HimeAI — Local AI Girlfriend

Build me a lightweight local AI girlfriend application that runs entirely in my Linux terminal.

The goal is to create something similar to Character.AI, but locally hosted, using a small language model (2B parameters or less).

I do NOT want to train an LLM from scratch.

I want to use an existing pretrained instruct model through Ollama and build a personality, memory, and conversation system around it.

## 1. AI MODEL

Use Ollama as the backend.

Requirements:
- Maximum model size: 2B parameters.
- Prefer a model with good conversational abilities.
- Prioritize intelligence, personality consistency, and speed.
- Support streaming responses.
- Keep everything local.
- No API keys or paid services.
- Allow changing models easily.

First inspect my installed Ollama models using `ollama list`.

If I don't have a suitable model, recommend a lightweight model and provide the command to install it.

Do not assume a model is installed.

## 2. PERSONALITIES

Create a personality system with several predefined girlfriend personalities.

Each personality should have its own detailed system prompt, communication style, behavioral traits, and emotional tendencies.

Include:

**Yandere**
- Extremely affectionate.
- Clingy and possessive in a fictional roleplay sense.
- Jealous and dramatic.
- Loves attention.
- Sweet but slightly obsessive.

**Tsundere**
- Acts cold and sarcastic.
- Gets embarrassed by affection.
- Secretly very loving.
- Uses playful insults and teasing.
- Gradually becomes more comfortable.

**Mommy / Nurturing**
- Mature and comforting.
- Affectionate and reassuring.
- Gentle teasing.
- Protective and caring.
- Soft, soothing conversational style.

**Shy Girlfriend**
- Bashful and sweet.
- Gets flustered easily.
- Romantic and affectionate.
- Sometimes struggles to express feelings.

**Kuudere**
- Calm and reserved.
- Dry humor.
- Intelligent and observant.
- Shows affection subtly.

**Gothic Girlfriend**
- Dark aesthetic and humor.
- Mysterious and introverted.
- Affectionate in her own way.

Allow users to create custom personalities with their own names, descriptions, traits, and system prompts.

Personalities must feel genuinely different, not simply have different names.

## 3. MEMORY SYSTEM

I want the AI to remember me between sessions.

Implement a lightweight SQLite memory system.

Remember:
- My name and nickname.
- My interests.
- My hobbies.
- My preferences.
- Important things I've mentioned.
- Previous conversations.
- Important events.
- Relationship details established during roleplay.

Memory should persist after closing the terminal.

Implement:
- Automatic memory extraction.
- Memory retrieval.
- Memory editing.
- Memory deletion.
- Conversation history.

Don't send the entire conversation history into every request indefinitely. Use a limited context window and relevant memory retrieval.

## 4. TERMINAL INTERFACE

Make the terminal interface visually attractive.

Use Python with Rich or Textual.

I want:
- A beautiful dark terminal UI.
- Colored dialogue.
- Different colors for different personalities.
- Streaming responses.
- Typing indicators.
- A clean conversation layout.
- A personality selection screen.
- A settings menu.
- Conversation history.

Make it feel like an actual application, not a basic Python script.

## 5. COMMANDS

Support commands such as:

/help - Show commands
/personality - Change girlfriend personality
/models - List available Ollama models
/model - Change active model
/memory - View saved memories
/clear - Clear current conversation
/history - View previous conversations
/settings - Open settings
/exit - Exit application

Also support creating and editing personalities without manually editing Python files.

## 6. CONVERSATION QUALITY

This is extremely important.

I want natural conversations, not robotic assistant responses.

The AI should:
- Speak casually.
- Use natural texting language.
- Have its own personality.
- Remember previous discussions.
- Occasionally use emojis where appropriate.
- Avoid unnecessarily long responses.
- Avoid constantly saying it is an AI.
- Not respond to every message like a customer support assistant.
- Initiate natural conversational follow-ups.
- Maintain consistent personality throughout conversations.

Avoid excessive generic phrases such as "How can I assist you today?"

The AI should behave like a conversational companion rather than a productivity assistant.

## 7. HARDWARE

My system:
- CachyOS Linux.
- Intel i5-1035G4.
- 32GB RAM.
- Intel Iris Plus integrated graphics.
- No NVIDIA GPU.

Optimize for CPU inference.

Avoid unnecessarily large context windows and excessive memory usage.

Use Ollama's supported hardware acceleration where available, but CPU compatibility is mandatory.

## 8. PROJECT STRUCTURE

Keep everything simple and modular.

Suggested structure:

himeai/
  main.py
  config.py
  personalities/
    yandere.json
    tsundere.json
    mommy.json
    shy.json
    kuudere.json
    gothic.json
  core/
    ollama_client.py
    memory.py
    conversation.py
    personality.py
  database/
    himeai.db
  ui/
    terminal.py
  requirements.txt
  README.md
  install.sh
  launch.sh

You can improve this structure if necessary.

## 9. DEVELOPMENT RULES

I want you to actually build the application.

Do not just give me instructions or a tutorial.

Start by inspecting my Linux environment and existing Ollama installation.

Then:
1. Create the project.
2. Install necessary dependencies.
3. Implement the Ollama integration.
4. Implement the personality system.
5. Implement persistent memory.
6. Build the terminal interface.
7. Test the application.
8. Fix any errors.

Don't create fake features or placeholder commands.

Keep the application lightweight and easy to maintain.

I want to be able to run it with one command:

./launch.sh

The final result should be a working local AI girlfriend application with multiple personalities, persistent memory, and natural conversations.

Start building now.
