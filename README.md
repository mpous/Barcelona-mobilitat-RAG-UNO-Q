# RAG on the edge: a Barcelona mobility expert inside the Arduino UNO Q

Day 4 practice of the Smart Cities master's degree (part 2, *IoT device technologies*).

A small language model knows grammar and general culture, but it does not know what Barcelona's Ordinance on pedestrian and vehicle traffic says. In this practice we give it a library: before answering, the system looks up the relevant articles of the ordinance and puts them in the prompt. The model answers **citing the article**, with no internet connection, and no question ever leaves the board.

**This guide starts from zero.** You don't need to have used a language model or Linux before: you only need to open a terminal and copy commands. Everything is in this file, in order. Follow it from top to bottom.

> **Adapted** from the lessons [*Generative AI at the Edge*](https://github.com/Mjrovai/ARDUINO-UNO-Q/tree/main/2-Gen_AI) and [*RAG at the Edge*](https://github.com/Mjrovai/ARDUINO-UNO-Q/tree/main/RAG_Edge) by **Marcelo Rovai** (UNIFEI, GPL-3.0 licence). The original lesson uses the WHO dengue guidelines; here we use Barcelona's mobility rules. The scripts keep the structure and the licence of the original (see `LICENSE`). The performance figures quoted are Rovai's, measured on the 4 GB UNO Q.

> **This is not legal advice.** The ordinance is used as a realistic corpus to learn information retrieval. The answers tell you which article to read; they do not replace the official text.

> **About the language.** The ordinance is in Catalan, so the example questions, the model's prompts and its answers are in Catalan too. The embedding model is multilingual: you can also ask in Spanish or English.

---

## Contents

1. [What we will build](#1-what-we-will-build)
2. [What you need](#2-what-you-need)
3. [The pieces, and why each one is there](#3-the-pieces-and-why-each-one-is-there)
4. [Step-by-step installation](#4-step-by-step-installation) (steps 0 to 9)
5. [Part 1: a minimal RAG](#5-part-1-a-minimal-rag) (steps 10 to 12)
6. [Part 2: the real ordinance](#6-part-2-the-real-ordinance) (steps 13 to 16)
7. [Part 3: measure](#7-part-3-measure) (steps 17 to 19)
8. [Part 4: the cascade with Day 2](#8-part-4-the-cascade-with-day-2) (steps 20 to 22)
9. [Extra: agentic RAG](#9-extra-agentic-rag) (step 23)
10. [If something goes wrong](#10-if-something-goes-wrong)
11. [Food for thought](#11-food-for-thought)
12. [For the teacher](#12-for-the-teacher)
13. [Files in this repository](#13-files-in-this-repository)
14. [Status and credits](#14-status-and-credits)
15. [Glossary](#glossary)

---

## 1. What we will build

```
                    (once)                                     (for every question)
ordinance PDF -> text -> articles -> chunks ->            question -> embedding -> the 2 most
                                      |                                             similar chunks
                              embedding of each                                          |
                              chunk -> SQLite  <------------- search -------------------+
                                                                                         v
                                                          SLM + chunks -> answer with [1] [2]
```

And, to finish, the **cascade with Day 2**: the camera and the VLM detect an e-scooter blocking a ramp, the RAG finds the article on scooter parking, the model writes an incident report as JSON, and the report is published over MQTT to the city's namespace.

## 2. What you need

| What | Details |
|---|---|
| Board | **Arduino UNO Q, 4 GB**, already set up once with Arduino App Lab (it has a name, a password and Wi-Fi) |
| Computer | Any, on the same network as the board, with a terminal (Terminal on macOS, PowerShell on Windows) |
| Network | Internet on the board for the installation (about 1.2 GB of downloads). Not needed afterwards |
| Disk | About **3 GB free** on the board |
| Time | **30–40 minutes** of installation (mostly waiting), plus the practice |

> **How to read the commands in this guide.** Every grey block is meant to be copied and pasted into the terminal. Text after `#` is a comment: you don't need to copy it. Where you see `<board-name>`, type your board's name, without the `<` `>` symbols.

## 3. The pieces, and why each one is there

This is what the board will hold at the end of the installation:

```
Debian (the UNO Q's Linux)
 └─ ~/llama.cpp ........... the engine
     ├─ llama-server :8081  Qwen3.5-0.8B Q8_0 ........ writes the answers      (~800 MB)
     └─ llama-server :8082  EmbeddingGemma-300M Q8_0 . turns text into vectors (~330 MB)
 └─ ~/rag ................. this repository
     ├─ scripts/ .......... Python (only requests and the standard library)
     ├─ docs/ ............. the ordinance as PDF and as text
     └─ scripts/mobilitat.db  the index: one SQLite file with chunks and vectors
```

| Piece | Why we need it | Explained in |
|---|---|---|
| `llama.cpp` | Runs AI models on the board's CPU, with no GPU and no internet | Step 3 |
| A small language model (Qwen3.5-0.8B) | Writes the answers in natural language | Step 4 |
| GGUF files and quantization | Make a model small enough to fit in 4 GB | Step 4 |
| `llama-server` | Lets our Python scripts talk to a model over HTTP | Steps 4 and 6 |
| An embedding model (EmbeddingGemma-300M) | Turns text into numbers that capture meaning, so we can search by meaning | Step 5 |
| RAG | Gives the model the right paragraphs of the ordinance before it answers | Step 12 |
| Cleaning and chunking | Turn a messy PDF into searchable pieces | Steps 13 and 14 |
| SQLite | Stores the index in one file, with no database server | Step 14 |
| Keyword search (BM25) and hybrid search | Find exact numbers and names that meaning-based search blurs | Step 16 |
| Evaluation and a threshold | Measure the search, and say "not covered" instead of inventing | Steps 17 and 18 |
| Short prompts | Reading the prompt is the slow part on this board | Step 19 |
| JSON schema (grammar) | Makes the model's output valid JSON every time, for other programs | Step 20 |
| Tools (agentic RAG) | Let the model decide when to search | Step 23 |

Each step below starts with a short **Why** box: what the technology is and why we use it. The [glossary](#glossary) at the end sums up every term in one line.

---

## 4. Step-by-step installation

Every step has the same format: **why** (when there is a new technology), **what we do**, the **commands**, and **what you should see**. If you don't see what you should, go to [section 10](#10-if-something-goes-wrong) before moving on.

> **Shortcut.** If you already know the process, after step 2 you can run `./setup_board.sh`, which does steps 1, 3, 4, 5 and 8 on its own (30–40 minutes), and jump straight to step 6. The first time, though, it's worth going step by step.

### Step 0. Connect to the board

**What we do:** open a terminal session inside the board's Linux, over SSH.

In your computer's terminal:

```bash
ssh arduino@<board-name>.local
```

The name and password are the ones you chose when setting the board up with App Lab. The first time, it asks whether you trust the board: type `yes`.

**What you should see:** the prompt changes to something like `arduino@<board-name>:~$`. From now on, **every command runs on the board**, not on your computer.

### Step 1. Check that the board is ready

**What we do:** look at the architecture, the memory, the disk and the *swap* (emergency memory on disk).

```bash
uname -m          # architecture
free -h           # memory
df -h ~           # free space in your folder
swapon --show     # swap
```

**What you should see:**

- `uname -m` → `aarch64`
- `free -h` → about **3.6 Gi** in total on the `Mem:` line. If you see about 1.8, it's the 2 GB board: the two models won't fit.
- `df -h ~` → **3 G or more** in the `Avail` column.
- `swapon --show` → one line with about 1.8 G.

If `swapon --show` prints nothing (older images), create 2 GB of swap; it keeps the build in step 3 from dying for lack of memory:

```bash
sudo fallocate -l 2G /home/swapfile
sudo chmod 600 /home/swapfile
sudo mkswap /home/swapfile
sudo swapon /home/swapfile
echo '/home/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### Step 2. Install the tools and download this repository

**What we do:** install the system packages and copy this repository to the board's `~/rag` folder.

```bash
sudo apt update
sudo apt install -y build-essential cmake git pkg-config libcurl4-openssl-dev \
                    poppler-utils mosquitto-clients
git clone <URL of this repository> ~/rag
```

| Package | What for |
|---|---|
| `build-essential`, `cmake`, `git`, `pkg-config` | Building `llama.cpp` (step 3) |
| `libcurl4-openssl-dev` | Lets `llama.cpp` download models |
| `poppler-utils` | `pdftotext`, to read the ordinance PDF |
| `mosquitto-clients` | Sending and receiving MQTT messages (Part 4) |

**No `pip install` needed.** The board already ships Python 3 with `requests`, and `sqlite3` is part of Python.

**What you should see:** `apt` finishes with no line starting with `E:`, and `ls ~/rag/scripts` lists the scripts (`ask_mobilitat.py`, `build_index.py`...).

### Step 3. Build the engine, `llama.cpp`

> **Why `llama.cpp`?** A model is just a very large file of numbers; something has to load it and do the arithmetic. Cloud services use GPUs for that. The UNO Q has no GPU we can use for this, only four ARM Cortex-A53 CPU cores. **`llama.cpp`** is an open-source engine, written in C++, designed to run language models efficiently on ordinary CPUs, from laptops to boards like this one. It is the engine behind many local AI tools. We build it from source on the board, rather than downloading a generic version, so the compiler can use the processor's vector instructions (NEON), which make the arithmetic several times faster.

**What we do:** download the `llama.cpp` source code and build it on the board itself, so it uses the special instructions of its processor.

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DLLAMA_CURL=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j4
```

- `--depth 1`: only the current version, without the history (~100 MB instead of ~550 MB).
- `GGML_NATIVE=ON`: optimizes for the board's CPU.
- `-j4`: uses the 4 cores. **It takes 20–25 minutes.** It's normal for it to look stuck for a while.

When it finishes, check it:

```bash
~/llama.cpp/build/bin/llama-server --version
```

**What you should see:** a line with `version:` and a number. If the board freezes during the build, restart it and run the last command again with `-j2` instead of `-j4` (slower, but it uses less memory).

### Step 4. Download and test the language model (SLM)

> **Why a small language model?** A **language model** is a program that, given some text, predicts the text that comes next, one piece at a time. Ask it a question and it "answers" by repeatedly predicting the most likely next piece. Models do not read letters or words but **tokens**, pieces of text of a few characters ("patinet elèctric" is 4 or 5 tokens); speed is measured in tokens per second.
>
> What a model knows is stored in its **parameters**, the numbers it learned during training. The models behind cloud chatbots have hundreds of billions and need data-centre GPUs. A **small language model (SLM)** has far fewer. Ours, **Qwen3.5-0.8B**, has 0.8 billion: few enough to run on the board, enough to write fluent text in many languages. Running it locally means no internet, no fee per question, and no question leaving the device.
>
> Its limits are the reason for this whole practice: it only knows what it saw during training (Barcelona's ordinance is tiny, specialised and recent), and it never says "I don't know" on its own. It produces the most *likely* text, and a likely-sounding rule is not the real rule. This is called a **hallucination**.
>
> **Why a GGUF file, and why "Q8_0"?** Models come as a single **GGUF** file: the parameters plus the tokenizer, ready for `llama.cpp`. **Quantization** stores each parameter with fewer bits. In **Q8_0**, 8 bits: 0.8 billion parameters × 1 byte ≈ 800 MB, half the size of the original 16-bit model. A 4-bit version (Q4) would be smaller still, but a model this small has little to spare: Rovai saw clearly weaker answers.
>
> **Why `llama-server`?** It loads one model into memory once and serves it over HTTP on a port, with the same API shape as OpenAI's. Any program (`curl`, Python, a browser) can then ask it questions, and the model doesn't have to be reloaded for each one.

**What we do:** download Qwen3.5-0.8B (about 800 MB), start it and ask it a question.

```bash
mkdir -p ~/models && cd ~/models
wget -c https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF/resolve/main/Qwen_Qwen3.5-0.8B-Q8_0.gguf
```

`-c` means that if the download is cut off, you can run the same command again and it will resume where it stopped.

Now start it in the foreground, to see what it does:

```bash
~/llama.cpp/build/bin/llama-server \
  --model ~/models/Qwen_Qwen3.5-0.8B-Q8_0.gguf \
  --port 8081 --threads 4 --ctx-size 1024 \
  --reasoning off --reasoning-budget 0 \
  --alias qwen3.5-0.8b
```

- `--reasoning off`: Qwen3.5 can "think aloud" before answering. On the board that would be minutes of text we don't need.
- `--alias`: the name the scripts use to ask for the model, whatever the file is called.

Wait for the line `server is listening on http://127.0.0.1:8081`. **Don't close this terminal.** Open a **second** one on your computer, connect again (`ssh arduino@<board-name>.local`) and ask it (the question means "Can I ride a scooter on the sidewalk in Barcelona?"):

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-0.8b",
       "messages":[{"role":"user","content":"Puc anar amb patinet per la vorera a Barcelona?"}],
       "max_tokens":80}' \
  | python3 -c "import sys, json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

**What you should see:** after a few seconds, an answer in text. Read it: it sounds convincing, but it **cites no rule** and may be made up: a hallucination. This is the problem RAG will solve.

Stop the server: in the first terminal, press `Ctrl+C`.

### Step 5. Download and test the embedding model

> **Why an embedding model?** To give the language model the right paragraphs, we first have to *find* them, and searching for exact words is not enough: a citizen asks "Where can I leave my scooter?" and the ordinance says "estacionament de vehicles de mobilitat personal". We need to search by **meaning**.
>
> An **embedding** is a list of numbers (a **vector**) that represents the meaning of a text. An **embedding model** is trained so that texts with similar meanings get similar vectors, even when they share no words:
>
> ```
> "Scooters cannot ride on the sidewalk"        -> [ 0.021, -0.113, 0.087, ... ]  (768 numbers)
> "E-scooters must use the road or bike lane"   -> [ 0.019, -0.098, 0.091, ... ]  close
> "The UNO Q has a quad-core processor"         -> [-0.064,  0.042, -0.015, ... ] far
> ```
>
> Think of each vector as a point in a space with 768 dimensions: sentences about the same topic land close together. An embedding model does not write text or answer questions; it only produces vectors. That's why it runs on its own server, separate from the SLM.
>
> **Why EmbeddingGemma-300M?** The ordinance is in Catalan, and the model in the original lesson (`bge-small-en`) only understands English. EmbeddingGemma is **multilingual**: a question in Catalan, Spanish or English can find a passage in Catalan. In Rovai's measurements it was the best multilingual retriever (15 of 17 questions with the right passage in first position). The price: it is about four times slower than `bge-small`.

**What we do:** download EmbeddingGemma-300M (about 330 MB) and check that it turns sentences into vectors.

```bash
cd ~/rag/scripts
./get_models.sh
```

The script asks Hugging Face which files the `ggml-org/embeddinggemma-300M-GGUF` repository has, downloads the Q8_0 one and saves it as `~/models/embed/embeddinggemma-300M-Q8_0.gguf`. (It also checks the model from step 4, but doesn't download it again.)

Start it (first terminal):

```bash
~/llama.cpp/build/bin/llama-server \
  --model ~/models/embed/embeddinggemma-300M-Q8_0.gguf \
  --embedding --port 8082 --threads 4 \
  --ctx-size 2048 --batch-size 2048 --ubatch-size 2048 \
  --alias embeddinggemma
```

- `--embedding`: this server doesn't chat; it only makes vectors.
- `--ubatch-size 2048`: an embedding model reads the whole chunk at once, so it must fit entirely in one batch.

In the second terminal:

```bash
curl -s http://127.0.0.1:8082/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["Els patinets no poden anar per la vorera."]}' \
  | python3 -c "import sys, json; d = json.load(sys.stdin); print(len(d['data'][0]['embedding']), d['data'][0]['embedding'][:3])"
```

**What you should see:** `768` and three numbers, for example `768 [0.02, -0.11, 0.08]`. The sentence ("Scooters cannot ride on the sidewalk") has become 768 numbers.

Stop the server with `Ctrl+C`.

### Step 6. Start both servers at once

> **Why two servers?** One `llama-server` process holds one model, and RAG needs two at the same time: the embedding model to search and the SLM to answer. So we run two processes, on two ports. Together they use about 1.5 GB of the board's 4 GB, which leaves room for the operating system and our scripts.

**What we do:** RAG needs both models at the same time: one to search and one to answer. `start_rag_servers.sh` starts them in the background, with the same settings as steps 4 and 5, and writes their logs to `~/rag/logs`.

```bash
cd ~/rag/scripts
./start_rag_servers.sh
free -m
```

**What you should see:** `port 8081 ready` and `port 8082 ready` within a few seconds. In `free -m`, the `available` column should stay **above 1,500**.

| Port | Model | Role | Approximate memory |
|---|---|---|---|
| 8081 | Qwen3.5-0.8B Q8_0 | Writes the answers | ~1.0 GB |
| 8082 | EmbeddingGemma-300M Q8_0 | Turns text into vectors | ~0.45 GB |

To stop them when you're done: `./stop_rag_servers.sh`.

> If the Day 2 app (the App Lab VLM) is running, stop it first: there isn't enough memory for everything at once.

### Step 7. What "installing the RAG" means

Nothing to run in this step: just understand it. RAG is not a program you install. It is the scripts in this repository plus an **index** you will build in Part 2.

| Piece | Where | Made by |
|---|---|---|
| The two models, served over HTTP | ports 8081 and 8082 | `start_rag_servers.sh` (step 6) |
| The ordinance as text | `~/rag/docs/*.txt` | `get_docs.sh` (step 8) |
| The index: chunks, vectors and keyword search | `~/rag/scripts/mobilitat.db` | `build_index.py` (step 14) |
| The logic: search, put in the prompt, answer and cite | `ask_mobilitat.py` and the rest | Already in the repository |

### Step 8. Download the ordinance

**What we do:** download the ordinance PDF and turn it into text.

```bash
cd ~/rag/scripts
./get_docs.sh
```

It downloads to `~/rag/docs`:

1. **The 2025 amendment to the Ordinance on pedestrian and vehicle traffic** (the Ajuntament's transparency portal). It includes the new rules on personal mobility vehicles (VMP, such as e-scooters): speed, age, helmet, sidewalks, parking and fines.
2. **Optional:** the 2021 consolidated version. It is the complete text, but older than the 2025 changes.

**What you should see:** one line per PDF, such as `ocvv_2025.pdf -> ocvv_2025.txt (NNNN words)`.

If a download fails, open the link inside `get_docs.sh` in your computer's browser, save the PDF and copy it to the board. From your computer (not from the board):

```bash
scp ocvv_2025.pdf arduino@<board-name>.local:~/rag/docs/
```

and then, on the board: `cd ~/rag/docs && pdftotext ocvv_2025.pdf ocvv_2025.txt`.

### Step 9. Check everything

**What we do:** one script checks every piece.

```bash
cd ~/rag/scripts
./start_rag_servers.sh      # if they are not running
./check_setup.sh
```

**What you should see:** every line saying `OK`:

```
OK    llama-server: ...
OK    language model: 798M ...
OK    embedding model: 3xxM ...
OK    pdftotext
OK    python3 with requests and sqlite3
OK    SQLite FTS5 (keyword search)
OK    documents: 1 text file(s) in ~/rag/docs
OK    language model server on port 8081
OK    the model answers: "5" (expected: 5)
OK    embedding server on port 8082
OK    one sentence -> a vector of 768 numbers
      available: ... MB
All good. Next: python3 embed_demo.py
```

**The installation is finished.** From here on we always work in `~/rag/scripts`, with both servers running.

---

## 5. Part 1: a minimal RAG

### Step 10. Ask without RAG

**What we do:** see how the model answers when it doesn't have the book. (The questions: "Can I ride an e-scooter on the sidewalk?", "What is the minimum age to ride a scooter?", "Where can I park an e-scooter?")

```bash
cd ~/rag/scripts
python3 rag_mini.py --no-rag "Puc anar amb patinet elèctric per la vorera?"
python3 rag_mini.py --no-rag "Quina edat mínima cal per conduir un patinet?"
python3 rag_mini.py --no-rag "On puc aparcar un patinet elèctric?"
```

**Write down the three answers.** Do they cite any rule? Would you put them in an official city council app?

### Step 11. See what an embedding is

> **Why cosine similarity?** To compare two embeddings we need one number that says how close they are. **Cosine similarity** compares the *direction* of the two vectors: near **1** means the same meaning, near **0** means unrelated. `llama-server` returns vectors of length 1, so the cosine is simply the sum of the products of their numbers (the dot product), which is what `embed_demo.py` computes in one line.

```bash
python3 embed_demo.py
```

The script turns four sentences into vectors and compares their similarity (from 0, unrelated, to 1, same meaning). Three sentences are about e-scooters and the fourth is about the Arduino.

**What you should see:** **high** scores between sentences 1-2 and 1-3, and **low** scores between any sentence and sentence 4. If all the scores are almost the same, the embedding model is not working (section 10).

### Step 12. A complete RAG in 100 lines

> **Why RAG?** We have a model that writes well but doesn't know the rules (step 10), and a way to find passages by meaning (step 11). **RAG**, *retrieval-augmented generation*, puts them together. It is an open-book exam: the model doesn't memorise the ordinance; it reads the right two paragraphs at the moment it answers.
>
> ```
> question ──► 1. RETRIEVE ──► embed the question, find the 2 most similar passages
>                                      │
>              2. AUGMENT  ◄───────────┘   build a prompt:
>                                          "Answer ONLY from these passages. Cite them as [1], [2].
>                                           If they don't answer, say: L'ordenança no ho regula."
>                                      │
>              3. GENERATE ◄───────────┘   the SLM writes a short answer with [1] [2]
> ```
>
> Retrieving is **vector search**: turn the question into a vector, compare it with the vector of every passage, keep the **top k** (we use k = 2). Why RAG and not the alternatives:
>
> | Option | On the UNO Q | When the rules change | Cites its source |
> |---|---|---|---|
> | Paste the whole document in every prompt | Minutes per question | Swap the file | Rarely |
> | Fine-tune (retrain) the model on the text | Not possible on the board | Train again | No |
> | **RAG**: search, then paste only what's relevant | Seconds per question | Index again | **Yes, by design** |
>
> For a city council, citing the source is what makes the answer usable: a person can check it.

**What we do:** the same questions as step 10, now with the book open. `rag_mini.py` holds 14 short sentences about mobility; it embeds them, finds the 2 most similar to the question and puts them in the prompt.

```bash
python3 rag_mini.py "Puc anar amb patinet elèctric per la vorera?"
```

Compare the answer with the one from step 10. Look at the timing line at the end, for example:

```
retrieval 0.1 s | prompt ~180 tokens in ~16 s | answer ~25 tokens in ~5 s
```

**Rovai's key lesson:** searching takes a tenth of a second; what takes time is the model **reading** the prompt, at about 11 tokens per second on the UNO Q. Every chunk added to the prompt is seconds of waiting. You will measure it in step 19.

Open `rag_mini.py` (with `nano rag_mini.py`; exit with `Ctrl+X`) and read it: it has exactly the four steps of any RAG system, however big.

---

## 6. Part 2: the real ordinance

### Step 13. Look at the cleaned text

> **Why clean the text?** The search compares the question with every passage of the document. If the passages are full of noise (page headers, verification codes, page numbers), the search finds the noise instead of the articles, and the noise ends up in the prompt, wasting the model's slow reading time. A legal PDF also has a **structure** (articles, provisions, annexes) that we want to keep, because the answer must cite the article. In practice, cleaning and chunking affect the quality of the answers more than the choice of model.

**What we do:** before indexing, check what the script finds inside the PDF.

```bash
python3 build_index.py ~/rag/docs/ocvv_2025.txt --show
```

Municipal PDFs have typical problems, and the script tries to fix them:

- **Repeated headers and footers:** removed because they appear on many pages.
- **Verification codes**, links and vertical margin text, one letter per line: removed.
- **"(...)"** in amendments: it means "the rest of the article does not change". That text is **not** in the document.
- **Amendment structure:** "Nou.- Es modifica l'article 14 bis, que queda redactat..." ("Nine.- Article 14 bis is amended to read...") followed by the new article. The script keeps the article and drops the introductory sentence.

**What you should see:** a list of articles (`Art. 14 bis · ...`) with the number of words in each. Check whether any article is glued to another, or any header has survived.

### Step 14. Build the index

> **Why chunks?** An embedding represents a whole text with one vector, and the prompt has to be short (step 12). So long articles are cut into **chunks**. Their size is a trade-off: too big, and the key sentence is diluted in the vector and the prompt is slow to read; too small, and "these vehicles" no longer says which vehicles. We cut by article first, then into pieces of about **120 words**, with **15 words of overlap** so a sentence cut in half still appears whole in one chunk.
>
> **Why SQLite?** The chunks and their vectors must be stored somewhere. Big systems use a specialised **vector database** for millions of vectors. We have a few hundred, so **SQLite**, a complete database in one file that comes with Python, is enough: no server, no installation, and a plain Python loop over the vectors is fast. The same file also holds a keyword index for step 16. And one file is easy to copy to a thousand devices (section 11). This stored set of chunks and vectors is the **index**.

**What we do:** cut each article into chunks of 120 words (with 15 words of overlap), embed each chunk and store everything in SQLite.

```bash
python3 build_index.py ~/rag/docs/ocvv_2025.txt
```

Each chunk starts with its article (`[ocvv_2025] Art. 14 bis · Title`), so a chunk that says "these vehicles" keeps its context and the answer can cite the article.

**What you should see:** the number of chunks and the **indexing time**. Write it down: you will need it in section 11.

### Step 15. Ask the ordinance

```bash
python3 ask_mobilitat.py "On puc aparcar un patinet elèctric?"
python3 ask_mobilitat.py --mode hybrid "Quina sanció hi ha per anar amb patinet entre vianants?"
python3 ask_mobilitat.py                    # interactive mode: type questions, exit with Ctrl+C
```

(The second question means "What is the fine for riding a scooter among pedestrians?")

**What you should see:** an answer with `[1]` `[2]`, the list of **sources** (article and score) and a timing line.

Ask **five questions of your own**, and for each one open the cited article. A RAG system can fail in two different places: **the search brings the wrong passage**, or **the search is right and the model reads it wrong**. The sources tell you which one happened. Write down every mistake, and where it came from.

### Step 16. Two ways to search

> **Why keyword search too?** Vector search is good at meaning but blurs exact details: numbers ("16 anys", 16 years), names and references ("Art. 14 bis"). Classic **keyword search** is the opposite. We use **BM25**, the standard formula for ranking passages by the words they share with the question, through **FTS5**, the full-text index built into SQLite. **Hybrid search** runs both and merges the two rankings with **reciprocal rank fusion (RRF)**: a passage that ranks high in either list rises to the top. Legal texts are full of numbers and references, so hybrid search often helps. Check whether it does here.

- `--mode vector` (the default) searches by **meaning**: "Where do I leave the scooter?" finds the parking article even if it doesn't say "park".
- `--mode hybrid` adds a search by **exact words** (BM25, with SQLite's FTS5 table) and merges the two lists. It helps with numbers and names: "16 anys" (16 years), "casc" (helmet), "Art. 14 bis".

Ask the same question in both modes and compare the sources.

---

## 7. Part 3: measure

### Step 17. How good is the search?

> **Why measure?** "It seems to work" after a few questions is not evidence. An **evaluation set** (questions whose right answer we know) turns it into a number we can compare between settings. **hit@1** is the share of questions whose right passage comes **first**. It measures only the search, not the model: if the right passage is not retrieved, no model can answer correctly.

```bash
python3 eval_retrieval.py --verbose
python3 eval_retrieval.py --verbose --mode hybrid
```

The script has 11 questions with words that should appear in the right chunk, and 4 questions the ordinance does not cover.

- `hit@1`: how many questions get the right chunk in **first** position.

Write down the `hit@1` of both modes.

### Step 18. Knowing how to say "not covered"

> **Why a threshold?** The search always returns the top 2 passages, even for a question the ordinance doesn't cover; the model then tries to answer from irrelevant text, and may invent. For a public administration, a wrong rule is worse than "I don't know". A **threshold** on the similarity score lets the system refuse *before* calling the model, which is both safer and instant. Too high, and it rejects valid questions; too low, and it lets the model invent.

Out-of-scope questions ("capital of France", "Wi-Fi of the UNO Q") get lower similarity scores. If you set a **threshold** between the two groups, the system answers without calling the model:

```bash
python3 ask_mobilitat.py --threshold 0.45 "Quina és la capital de França?"
```

**What you should see:** `L'ordenança no ho regula.` ("The ordinance does not regulate this.") in half a second. 0.45 is only an example: **choose your own value** from what you got in step 17.

### Step 19. Where the time goes

> **Why are short prompts so important here?** A language model works in two phases. **Prefill**: it reads the whole prompt (instructions + passages + question), at about **11 tokens per second** on the UNO Q. **Generation**: it writes the answer, one token at a time. Searching takes a tenth of a second, so on this board almost all the waiting is prefill: every extra chunk adds seconds before the first word appears. This is why we use short chunks, only 2 of them, and a threshold that skips the model entirely. On a board with an AI accelerator (an NPU) these numbers change, and so does the price of the device.

```bash
python3 rag_bench.py --k 1 2 3 --cold
```

It measures the time to the first word of the answer with 1, 2 and 3 chunks in the prompt (`--cold` clears the server's cache, to measure a new question).

**What you should see:** the time grows almost in proportion to the prompt's *tokens*. That's why the scripts use 120-word chunks and only 2 chunks by default.

---

## 8. Part 4: the cascade with Day 2

### Step 20. From the VLM's JSON to a report

> **Why a cascade?** It is the pattern from Days 2 and 3: a cheap model is always on, and a more expensive one wakes up only when needed. FOMO detects a scooter in milliseconds; the VLM describes the scene in seconds; and only if the scooter is blocking something does the RAG look up the rule and the SLM write a report. Each step runs only when the previous one asks for it, which saves energy and memory.
>
> **Why a JSON schema?** Here the result is read by another program (an MQTT subscriber, a dashboard), not by a person, so it must be valid JSON every time. Small models asked for JSON often add text, forget a key or close a bracket too early. We send `llama-server` a **JSON schema**; it turns the schema into a **grammar**, and at every step the model can only choose tokens that keep the JSON valid. The *content* can still be wrong, but the *format* never is.

On Day 2, the FOMO detector saw an e-scooter and the VLM answered in JSON:

```json
{"label": "scooter", "blocking": true, "reason": "it blocks the ramp"}
```

Now that JSON becomes a question to the ordinance and a report:

```bash
python3 cascade_from_vlm.py '{"label":"scooter","blocking":true,"reason":"it blocks the ramp"}'
```

**What you should see** (the content will vary; the keys are Catalan for summary, rule and action):

```json
{
  "resum": "...",
  "norma": "Art. ... [1]",
  "accio": "...",
  "fonts": ["Art. ...", "Art. ..."],
  "deteccio": {"label": "scooter", "blocking": true, "reason": "it blocks the ramp"},
  "temps_s": {"retrieval": 0.2, "slm": 40.0}
}
```

The JSON **always** comes out with the same keys, thanks to the grammar. If `blocking` is `false`, the script does nothing: the cheapest answer is no answer.

### Step 21. Connected to the classroom broker

> **Why MQTT?** It is the publish/subscribe protocol from Day 3: a device publishes a small message on a **topic**, and any number of subscribers receive it through a **broker**, without knowing each other. The camera board publishes what it sees; this board subscribes, looks up the rule and publishes an incident on another topic of the city's namespace.

If the Day 2 app publishes the VLM's JSON over MQTT, replace `BROKER` with the address of the classroom broker:

```bash
mosquitto_sub -h BROKER -t 'bcn/+/+/+/vlm' | \
  python3 cascade_from_vlm.py --stdin --mqtt-host BROKER --topic bcn/eixample/square1/cam01/incident
```

> The Day 2 VLM and the two RAG servers don't fit on one board at the same time. Use two boards: one that sees and one that looks things up.

### Step 22. Adapt it to your mission

Open `cascade_from_vlm.py` and add labels to the `QUERIES` dictionary: one detector label and the question to ask the ordinance (for example `bike`, `moped`, `car`). Check that the ordinance covers the question; if it doesn't, the system should say "not covered".

---

## 9. Extra: agentic RAG

### Step 23. Let the model decide

> **Why agentic RAG?** So far the system **always** searches, even when it makes no sense. In **agentic RAG** the model receives **tools**, described in the request, and **decides** whether to use them, which one and in what order, through `llama-server`'s tool-calling API. This is how larger assistants work. The question is whether a 0.8B model can make those decisions reliably.

```bash
python3 agentic_rag.py "Si em multen dues vegades per no baixar del patinet entre vianants, quant pago?"
python3 agentic_rag.py "Quina és la capital de França?"
```

(The first question: "If I'm fined twice for not getting off the scooter among pedestrians, how much do I pay?")

Here the tools are `search_ordinance` (search the ordinance) and `calculate` (do arithmetic, which small models get wrong in their heads). For the first question it should search and then multiply; for the second, answer without searching. With a 0.8B model the behaviour is irregular: that is part of the lesson.

---

## 10. If something goes wrong

| Symptom | Try this |
|---|---|
| `ssh: Could not resolve hostname` | Check the board's name and that it is on the same network. Try its IP address: `ssh arduino@192.168.x.x` |
| The build (step 3) freezes the board | Restart it; check the swap (step 1); build again with `-j2` |
| `No space left on device` | `df -h ~`; delete `~/llama.cpp/build` from a failed attempt; `sudo apt clean` |
| A `wget` download is cut off | Run the same command again: `-c` resumes where it stopped |
| `get_models.sh` can't find the embedding model | Open `https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/tree/main`, copy the name of the Q8_0 `.gguf` file and download it with the command the script prints |
| `Missing: ...` from `start_rag_servers.sh` | A file is not where it should be. Run `./check_setup.sh` to see which. If it lives elsewhere: `LLAMA=... SLM=... EMB=... ./start_rag_servers.sh` |
| `address already in use` | A server is already on that port: `./stop_rag_servers.sh`. If you set up the service from Rovai's chapter 4: `sudo systemctl stop llama-server` |
| A `FAIL` in `check_setup.sh` | The line says what is missing; go back to that step |
| The vector is not 768 long | Another model is running on port 8082 |
| All similarities are almost the same (step 11) | The embedding model file is broken: download it again |
| `input is too large` while indexing | Chunks too long: `python3 build_index.py ... --max-words 80` |
| `--show` finds fewer than 3 articles | The script falls back to one chunk per page; adjust `ARTICLE_RE` in `build_index.py` to the PDF's format |
| The model answers and then adds "L'ordenança no ho regula" | Typical of small models; use the threshold (step 18) |
| The answer starts with `</think>` | Some models do this; `cascade_from_vlm.py` already strips it |
| `pkill -f` closes your SSH session | Use `./stop_rag_servers.sh` |
| Out of memory | `free -m`; stop the Day 2 VLM before starting the servers |
| You want to see what a server is doing | `tail -f ~/rag/logs/slm.log` or `~/rag/logs/embed.log` (exit with `Ctrl+C`) |

---

## 11. Food for thought

- **Business model (Day 1):** who would pay for a regulation assistant that works without internet? The city police, a scooter operator, an insurer? Which Day 1 pattern fits?
- **Responsibility (Day 3):** if the report cites the wrong article and someone gets an unfair fine, who is responsible? Think about the AI Act and the CRA.
- **The document ages (Day 3):** if the ordinance changes, it has to be indexed again. With the time you wrote down in step 14, how would you do it on 1,000 devices? Index on every board, or index once and send the `mobilitat.db` file over the air?

---

## 12. For the teacher

### Before class

The installation (steps 0–9) doesn't fit in a 2 h 30 min session: building takes 20–25 minutes, and downloading 1.2 GB to twenty boards at once over the classroom Wi-Fi is not a good idea. Options:

- Prepare the boards yourself with `./setup_board.sh` (it does steps 1, 3, 4, 5 and 8, and skips what is already done), or
- assign steps 0–9 as homework, or
- prepare one board and clone its image.

`llama.cpp` also publishes prebuilt Linux aarch64 binaries on its [Releases](https://github.com/ggml-org/llama.cpp/releases) page: a 2-minute download instead of a 25-minute build. If you use them, give the path with `LLAMA=/path/llama-server ./start_rag_servers.sh`.

Also check before class:

1. **The 14 facts in `rag_mini.py`**: they summarize the 2025 amendment and the Ajuntament's "Nova normativa de mobilitat" leaflet. Check them against the official text.
2. **`build_index.py --show` with the real PDF**: that it finds the articles correctly. Adjust the cleaning rules if needed.
3. **The expected words in `eval_retrieval.py`**: that they really appear in the ordinance text.
4. **The indexing time** on your board (EmbeddingGemma is slow).

### Session plan (2 h 30 min, no break)

| Time | Block | Steps |
|---|---|---|
| 0:00 | Why RAG: the model invents the rule | Sections 1 and 3 |
| 0:10 | The installation: what's on the board, and check it | Steps 0–9 (walkthrough), step 9 (in class) |
| 0:25 | Part 1: a minimal RAG | 10–12 |
| 0:50 | Part 2: the real ordinance | 13–16 |
| 1:15 | Part 3: retrieval quality and the threshold | 17–18 |
| 1:30 | Part 3: latency | 19 |
| 1:40 | Part 4: the cascade with Day 2 | 20–22 |
| 2:05 | Extra: agentic RAG | 23 |
| 2:15 | Demos (one right answer, one wrong answer and one number) and section 11 | |

---

## 13. Files in this repository

| File | What it does | Step | Origin |
|---|---|---|---|
| `scripts/setup_board.sh` | Prepares a new board in one go | Shortcut | New |
| `scripts/get_models.sh` | Downloads Qwen3.5-0.8B and EmbeddingGemma-300M | 5 | New |
| `scripts/start_rag_servers.sh` | Starts both `llama-server` processes | 6 | Adapted from Rovai |
| `scripts/stop_rag_servers.sh` | Stops them | 6 | New |
| `scripts/get_docs.sh` | Downloads the ordinance and extracts its text | 8 | New |
| `scripts/check_setup.sh` | Checks that everything is there and works | 9 | New |
| `scripts/rag_mini.py` | Minimal RAG over 14 mobility facts | 10, 12 | Adapted |
| `scripts/embed_demo.py` | What an embedding is, with Catalan sentences | 11 | Adapted |
| `scripts/build_index.py` | Cleaning, articles, chunks, embeddings, SQLite | 13, 14 | Adapted (rules for ordinances) |
| `scripts/ask_mobilitat.py` | Asking the ordinance | 15, 16, 18 | Adapted from `ask_dengue.py` |
| `scripts/eval_retrieval.py` | Retrieval quality | 17 | Adapted (expected words instead of section ids) |
| `scripts/rag_bench.py` | Latency by number of chunks | 19 | Adapted |
| `scripts/cascade_from_vlm.py` | From the VLM's JSON (Day 2) to a report citing the article | 20–22 | New |
| `scripts/agentic_rag.py` | The model decides when to search | 23 | Adapted |

## 14. Status and credits

- **Tested:** all the Python scripts and `check_setup.sh` have been run against a simulated server and a sample ordinance text.
- **Not tested yet:** `setup_board.sh`, `get_models.sh` and the whole practice on a real UNO Q with the real models and the official PDF. Do it once before class.
- **Credits:** original lessons and performance figures, Marcelo Rovai, *Generative AI at the Edge* and *RAG at the Edge*, IESTI05 course (UNIFEI), GPL-3.0. Adapted to Barcelona's mobility rules for the Smart Cities master's degree.
- **Documents:** Ajuntament de Barcelona. Each board downloads its own copy; this repository does not redistribute them.

## Glossary

| Term | In one line | Step |
|---|---|---|
| **SLM** | Small language model: writes text, runs on modest hardware | 4 |
| **Parameter** | One of the numbers a model learned during training | 4 |
| **Token** | A piece of text of a few characters; the unit models read and write | 4 |
| **Hallucination** | Fluent, confident text that is not true | 4, 10 |
| **GGUF / Q8_0** | Model file format / 8-bit quantization | 4 |
| **llama.cpp / llama-server** | The engine that runs models on a CPU / serves one model over HTTP | 3, 4 |
| **Embedding** | A vector of numbers that represents the meaning of a text | 5 |
| **Cosine similarity** | How close two embeddings are: ~1 same meaning, ~0 unrelated | 11 |
| **Prompt** | Everything the model reads before answering | 12 |
| **RAG** | Retrieve relevant passages, add them to the prompt, generate the answer | 12 |
| **Vector search / top-k** | Find the k passages whose embeddings are closest to the question's | 12 |
| **Chunk** | A piece of the document small enough to embed and to put in a prompt | 14 |
| **Index** | The stored chunks with their vectors (`mobilitat.db`) | 14 |
| **BM25 / FTS5** | Keyword ranking / SQLite's full-text index that provides it | 16 |
| **Hybrid search / RRF** | Vector and keyword search merged by reciprocal rank fusion | 16 |
| **hit@1** | Share of test questions with the right chunk in first place | 17 |
| **Threshold** | Minimum similarity below which the system answers "not covered" | 18 |
| **Prefill** | The model reading the prompt; the slow part on the board | 19 |
| **JSON schema / grammar** | Constrains the model to valid JSON | 20 |
| **Cascade** | A cheap model always on, an expensive one only when needed | 20 |
| **MQTT** | Publish/subscribe messaging through a broker | 21 |
| **Agentic RAG** | The model decides when to search or use other tools | 23 |
