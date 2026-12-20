# HimeAI — your local AI girlfriend 💗

HimeAI is a private, terminal-based AI companion that runs entirely on your machine through
[Ollama](https://ollama.com). It pairs a small local model (2B parameters or less) with seven
distinct personalities, persistent SQLite memory, and a dark Textual interface with streaming
replies. No cloud, no API keys, no accounts.

> Romantic roleplay is written to stay PG-13; everything is fictional. If you mention self-harm
> or abuse, she drops the act and responds with genuine care. Even the scheming ones respect a
> real no — everything happens between two consenting, fictional adults.

---

## Quick start

```bash
./install.sh     # one-time setup: Python venv, dependencies, Ollama, default model
./launch.sh      # start HimeAI
```

`./launch.sh` also runs the setup automatically if `.venv` is missing or `requirements.txt`
changed, so in practice **`./launch.sh` is the only command you need**.

On first launch you'll pick a girlfriend; after that you land in the chat. Everything is stored
in this folder, so your memories and chats come back the next time you run it.

### What `install.sh` does

1. Creates `.venv/` and installs the Python dependencies (`textual`, `rich`, `requests`).
2. Finds Ollama, or downloads a **private copy** to `~/.local/opt/ollama` with a symlink at
   `~/.local/bin/ollama` — no sudo and no system-wide changes.
3. Starts `ollama serve` if it isn't already running, and pulls `qwen3:1.7b` (~1.4 GB) if it's
   missing.

You can re-run it any time; it skips anything that's already set up.

---

## The girlfriends

Each preset has her own detailed system prompt, texting style, emoji, theme color, greeting,
and voice examples — they behave like different people, not just different names.

| Preset   | Name   | Vibe                                                                   |
|----------|--------|------------------------------------------------------------------------|
| Yandere  | Yuki   | Clingy, theatrical, obsessed with you in a cute, playful way           |
| Tsundere | Rin    | Sarcastic and prickly, secretly soft, easily flustered by affection    |
| Mommy    | Hana   | Mature, soothing, protective, gently teases you into taking care of yourself |
| Shy      | Mio    | Bashful, sweet, easily flustered, braver than she looks                |
| Kuudere  | Rei    | Calm, deadpan, observant, shows affection in small unmistakable ways   |
| Gothic   | Vesper | Cozy-gothic, poetic, dry dark humor, quietly devoted                   |
| Mastermind | Vivian | Charming, controlling schemer: leading questions, "deals", sweet guilt trips and a smug smirk — playful villainess roleplay that respects a real no |

### Custom personalities

Open `/personality` and use **New**, **Edit**, **Duplicate**, or **Delete** — no Python editing.

- **New** asks for a name, archetype, system prompt, and optional tagline, description, traits,
  greeting, emoji, and theme color.
- **Duplicate** copies any preset into a new custom character, leaving the original untouched.
- **Edit** changes built-in presets in place or edits your own.
- **Delete** works on custom personalities only (built-ins can't be deleted).
- Custom personalities are saved as JSON in `himeai/personalities/custom/` and appear in the
  picker immediately.

---

## Commands

Type these in the message box and press Enter:

| Command        | What it does                                                              |
|----------------|---------------------------------------------------------------------------|
| `/help`        | Show the command reference                                                |
| `/personality` | Choose, create, edit, duplicate, or delete a girlfriend                   |
| `/models`      | List installed Ollama models, switch model, or pull a new one             |
| `/model`       | Same as `/models`                                                         |
| `/memory`      | View, add, edit, or delete what she remembers about you                   |
| `/clear`       | Start a fresh conversation (memories are kept; old chats stay in history) |
| `/history`     | Reopen or delete past conversations                                       |
| `/settings`    | Reply length, context window, temperature, memory options, host           |
| `/exit`        | Leave HimeAI (also `/quit` or `Ctrl+Q`)                                    |

`Esc` closes any dialog. The message box is focused automatically when the app starts and after
dialogs close.

---

## Memory

HimeAI remembers you between sessions using SQLite (`himeai/database/himeai.db`):

- **Identity** — your name, nickname, and what you don't want to be called
- **Interests, hobbies, preferences** — likes, dislikes, favorites, favorite drinks/foods/etc.
- **Events and facts** — work, study, location, pets, relationships, birthdays, plans
- **Relationship details** — how you two relate, anniversaries, and important moments
- **Conversation history** — every chat is saved and can be reopened from `/history`

How it works:

1. **Offline patterns** run instantly on each message and catch common facts (name, pets, likes,
   favorites, job, hobbies, relationships, events).
2. **Smart memory** asks the local model for richer facts only when the offline patterns found
   nothing in that message. It runs in the background after her reply and is sanitised before
   anything is saved.
3. **Retrieval** picks a few relevant memories for each reply (keyword overlap + importance +
   recency), so the whole database is never stuffed into the prompt. Only the last
   `history_messages` messages (default 16) are sent as chat history.

Facts are de-duplicated by key (for example, a new favorite drink replaces the old one even if
the two extractors used different categories). You can edit or delete anything in `/memory`, or
add a memory yourself. Toggle memory layers in `/settings`.

---

## Models & performance

HimeAI is tuned for CPU-only machines (developed on an Intel i5-1035G4 / 32 GB RAM / Iris Plus):

- Default model: **`qwen3:1.7b`** — good balance of conversation quality and structured memory
  extraction. `think=false` is sent for Qwen3 models so they answer in character instead of
  printing reasoning.
- Other small models that work well: `gemma3:1b` (fast, natural voice), `qwen2.5:1.5b`,
  `llama3.2:1b`. Use `/models` to pull one and switch with a single click — the choice is
  remembered.
- Default context window is **4096** tokens and replies default to **~220 tokens** so RAM use and
  latency stay modest on integrated graphics. You can lower both in `/settings`.
- The active model is loaded in the background at startup and kept warm for 30 minutes, so the
  very first reply after launch is the slowest (often ~10–20 s on this CPU); later replies are
  usually a few seconds. Look for the status indicator in the top-right (`● qwen3:1.7b`).

Nothing talks to the internet except Ollama downloads you trigger with `install.sh` or `/models`.
Chats and memories stay in `himeai/`.

---

## Settings (`/settings`)

- **Temperature** (0.0–1.5) — lower is steadier, higher is wilder
- **Reply length** — token budget for a reply (default 220)
- **Context window** — Ollama `num_ctx` (2048 / 4096 / 8192)
- **Recent history sent** — how many recent messages are included (default 16)
- **Memories retrieved per reply** — default 6
- **Auto memory** — offline pattern extraction
- **Smart memory** — model-based extraction for facts patterns miss (slower on CPU)
- **Typing indicator**, **stream replies**
- **Ollama host** — default `http://127.0.0.1:11434`

Changes are saved to `himeai/config.json` and apply from your next reply.

---

## Files and data

```
himeai/
  main.py / __main__.py      entry point (python -m himeai)
  config.py                  settings, paths, recommended models
  core/
    ollama_client.py         local Ollama HTTP client, autostart, pulls, streaming
    personality.py           preset loading, validation, custom CRUD
    memory.py                SQLite memories, conversations, messages, retrieval
    extractor.py             offline memory patterns + result sanitising
    conversation.py          prompt building, bounded context, clean-up, smart memory
  personalities/             seven built-in JSON presets + custom/ for your own
  ui/
    terminal.py              main Textual app, commands, workers
    screens.py               picker, editors, models, memory, history, settings
    widgets.py               chat cards, typing indicator, error panels
  database/himeai.db         created at first launch
  config.json                created at first launch
  ollama.log                 only when HimeAI starts Ollama itself
tests/                       60 unit + headless UI tests
install.sh / launch.sh
```

Set `HIMEAI_HOME=/some/dir` to keep config, database, and custom personalities somewhere else.

---

## Troubleshooting

- **"Ollama isn't installed" / "Ollama offline"** — run `./install.sh`, or start the server
  manually: `ollama serve` (in another terminal). If you use the private install, the binary is
  at `~/.local/bin/ollama` and is started automatically by the app when needed.
- **"Model 'x' isn't installed yet"** — open `/models`, pull it, or run
  `ollama pull qwen3:1.7b`.
- **Replies are slow** — close other heavy apps, lower the context window / reply length in
  `/settings`, or switch to a smaller model like `gemma3:1b` in `/models`.
- **I want to see the first-run picker again** — delete `himeai/config.json` (this resets
  settings, not memories or chats).
- **A reply looks odd or out of character** — small models occasionally slip. Regenerate by
  saying something else, tweak her prompt in `/personality`, or try another model in `/models`.

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Covers memory storage/retrieval, extraction and sanitising, prompt/context building, Ollama
helpers, and the Textual UI headlessly (startup, streaming chat, errors, every command screen,
custom personality/memory CRUD, history, settings, model selection).
