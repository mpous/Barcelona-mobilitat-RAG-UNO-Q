# RAG a l'edge: un expert en mobilitat de Barcelona dins l'Arduino UNO Q

Pràctica del Dia 4 del màster de Smart Cities (part 2, *tecnologies per a dispositius IoT*).

Un model de llenguatge petit (Qwen3.5-0.8B) sap gramàtica i cultura general, però no sap què diu l'Ordenança de circulació de vianants i de vehicles de Barcelona. En aquesta pràctica li donem una biblioteca: abans de respondre, el sistema busca els articles rellevants de l'ordenança i els posa al prompt. El model respon **citant l'article**, sense internet i sense que cap pregunta surti de la placa.

> **Adaptació** de la lliçó [*RAG at the Edge*](https://github.com/Mjrovai/ARDUINO-UNO-Q/tree/main/RAG_Edge) de **Marcelo Rovai** (UNIFEI, llicència GPL-3.0). La lliçó original fa servir les guies de l'OMS sobre el dengue; aquí fem servir la normativa de mobilitat de Barcelona. Els scripts mantenen l'estructura i la llicència de l'original (vegeu `LICENSE`). Les mesures de rendiment que citem són les de Rovai a la UNO Q de 4 GB.

> **No és assessorament legal.** L'ordenança es fa servir com a corpus realista per aprendre a recuperar informació. Les respostes són una indicació de quin article cal llegir, no una substitució del text oficial.

---

## 1. Què construirem

```
                 (una vegada)                                (per a cada pregunta)
PDF de l'ordenança -> text -> articles -> fragments ->   pregunta -> embedding -> els 2 fragments
                                    |                                              més semblants
                              embedding de cada                                          |
                              fragment -> SQLite  <---------- cerca --------------------+
                                                                                         v
                                                         SLM + fragments -> resposta amb [1] [2]
```

I, per acabar, la **cascada amb el Dia 2**: la càmera i el VLM detecten un patinet que bloqueja una rampa → el RAG busca l'article sobre l'estacionament de patinets → el model escriu un informe d'incidència en JSON → es publica per MQTT al namespace de la ciutat.

## 2. Preparació del professor (abans de classe)

Res d'això hi cap en una sessió de 2 h 30 min. Fes-ho a cada placa abans (o prepara una imatge i clona-la).

| Què | Com | Notes |
|---|---|---|
| Placa | Arduino UNO Q **4 GB** | Amb 2 GB els dos servidors hi caben justos |
| `llama.cpp` compilat | Capítol 2 de Rovai, *Generative AI at the Edge* | `~/llama.cpp/build/bin/llama-server` |
| Model de llenguatge | `Qwen_Qwen3.5-0.8B-Q8_0.gguf` a `~/models/` | El mateix que a la lliçó original |
| Model d'embeddings **multilingüe** | EmbeddingGemma-300M Q8_0 a `~/models/embed/` | Repositori `ggml-org/embeddinggemma-300m-qat-q8_0-GGUF` a Hugging Face. Copia el nom exacte del fitxer de la pestanya *Files* i, si no coincideix, arrenca amb `EMB=/ruta/al/fitxer.gguf ./start_rag_servers.sh` |
| `pdftotext` | `sudo apt install -y poppler-utils` | |
| Clients MQTT (opcional) | `sudo apt install -y mosquitto-clients` | Per publicar l'informe de la cascada |
| Documents | `./scripts/get_docs.sh` | Descarrega els PDF i n'extreu el text |
| Scripts | Copia aquesta carpeta a `~/rag/` | Només fan servir `requests` i la llibreria estàndard: **cap `pip install`** |

**Per què EmbeddingGemma i no bge-small?** L'ordenança és en català, i `bge-small-en` només entén anglès. A les mesures de Rovai, EmbeddingGemma-300M va ser el millor recuperador multilingüe (15 de 17 preguntes amb la secció correcta en primera posició), però és unes quatre vegades més lent d'indexar. L'ordenança és molt més curta que la guia de l'OMS, així que hauria de ser assumible: **mesura-ho a la teva placa abans de classe** (`build_index.py` imprimeix el temps).

**Prova-ho tot abans:**

```bash
cd ~/rag/scripts
./start_rag_servers.sh
python3 embed_demo.py                                      # 1-2 i 1-3 alts, 4 baix
python3 build_index.py ~/rag/docs/ocvv_2025.txt --show     # revisa els articles trobats
python3 build_index.py ~/rag/docs/ocvv_2025.txt
python3 eval_retrieval.py --verbose --mode hybrid
python3 ask_mobilitat.py "On puc aparcar un patinet elèctric?"
```

Fes servir el resultat de `--show` per ajustar `eval_retrieval.py` (paraules esperades) i, si cal, les regles de neteja de `build_index.py`.

## 3. Pla de la sessió (2 h 30 min)

| Temps | Bloc | Què fan els equips | Script |
|---|---|---|---|
| 0:00 | Per què RAG | Pregunten al model sense RAG i veuen com s'inventa la norma | `rag_mini.py --no-rag` |
| 0:15 | Part 1: RAG mínim | Embeddings, similitud i un RAG de 14 fets en ~100 línies | `embed_demo.py`, `rag_mini.py` |
| 0:40 | Part 2: l'ordenança real | Indexen el PDF, fan preguntes, miren les fonts | `build_index.py`, `ask_mobilitat.py` |
| 1:10 | Mesurar | Qualitat de la recuperació i llindar de «no ho regula» | `eval_retrieval.py`, `--threshold` |
| 1:25 | Latència | On se'n va el temps: llegir el prompt, no buscar | `rag_bench.py` |
| 1:40 | Part 3: cascada amb el Dia 2 | El JSON del VLM es converteix en un informe que cita l'article | `cascade_from_vlm.py` |
| 2:05 | Extra: RAG agèntic | El model decideix si cal buscar o calcular | `agentic_rag.py` |
| 2:15 | Demos i tancament | Encerts, errors i qui en respon (CRA i AI Act, Dia 3) | |

## 4. Part 1: un RAG mínim

```bash
python3 rag_mini.py --no-rag "Puc anar amb patinet elèctric per la vorera?"
python3 rag_mini.py "Puc anar amb patinet elèctric per la vorera?"
```

Compareu les dues respostes i la línia final de temps:

```
retrieval 0.1 s | prompt ~180 tokens in ~16 s | answer ~25 tokens in ~5 s
```

**La lliçó clau de Rovai:** buscar costa una dècima de segon; el que costa és que el model *llegeixi* el prompt, a unes 11 paraules (tokens) per segon a la UNO Q. Cada fragment que afegim és espera.

> Professor: els 14 fets de `rag_mini.py` resumeixen la modificació de 2025 i el fulletó «Nova normativa de mobilitat». **Comprova'ls amb el text oficial** abans de classe.

## 5. Part 2: l'ordenança real

### 5.1 El document

`get_docs.sh` descarrega:

1. **La modificació de l'Ordenança de circulació de vianants i de vehicles aprovada el 2025** (portal de transparència de l'Ajuntament). Inclou les normes noves sobre vehicles de mobilitat personal (VMP): velocitat, edat, casc, voreres, estacionament i sancions.
2. **Opcional:** la versió consolidada de 2021 (Norma, Portal Jurídic de Barcelona). És el text complet, però anterior als canvis de 2025.

Si una descàrrega falla, obriu l'enllaç al navegador, deseu el PDF i copieu-lo a `~/rag/docs` amb `scp`.

### 5.2 Netejar i trossejar

```bash
python3 build_index.py ~/rag/docs/ocvv_2025.txt --show
```

Mireu què ha fet la neteja. Els PDF municipals tenen problemes típics:

- **Capçaleres i peus de pàgina** repetits (es detecten perquè surten a moltes pàgines).
- **Codis de verificació (CSV)**, enllaços i text vertical al marge, una lletra per línia.
- **«(...)»** a les modificacions: vol dir «la resta de l'article no canvia». Aquest text **no és** al document.
- **Estructura de modificació:** «Nou.- Es modifica l'article 14 bis, que queda redactat...» seguit de l'article nou. L'script es queda amb l'article i descarta la frase d'introducció.

Cada fragment porta al davant el seu article (`Art. 14 bis · Títol`), perquè un fragment que diu «aquests vehicles» no perdi el context.

```bash
python3 build_index.py ~/rag/docs/ocvv_2025.txt
```

### 5.3 Preguntar

```bash
python3 ask_mobilitat.py "On puc aparcar un patinet elèctric?"
python3 ask_mobilitat.py --mode hybrid "Quina sanció hi ha per anar amb patinet entre vianants?"
python3 ask_mobilitat.py                    # mode interactiu
```

La resposta acaba amb les **fonts** (article i puntuació) i una línia de temps. Llegiu l'article citat: **la recuperació pot encertar i el model, llegir-lo malament.** Apunteu-ho.

### 5.4 Mesurar la recuperació i dir «no ho sé»

```bash
python3 eval_retrieval.py --verbose
python3 eval_retrieval.py --verbose --mode hybrid
```

- `hit@1`: quantes preguntes tenen el fragment correcte en primera posició.
- Les preguntes **fora de l'àmbit** («capital de França», «Wi-Fi de la UNO Q») tenen una similitud més baixa. Trieu un llindar entre els dos grups:

```bash
python3 ask_mobilitat.py --threshold 0.45 "Quina és la capital de França?"
```

Amb el llindar, el sistema respon «L'ordenança no ho regula.» en mig segon, sense cridar el model. El valor 0.45 és un exemple: **feu servir el que surti de la vostra avaluació.**

### 5.5 On se'n va el temps

```bash
python3 rag_bench.py --k 1 2 3 --cold
```

Compareu el temps fins a la primera paraula amb 1, 2 i 3 fragments. Per això els scripts fan servir per defecte fragments de 120 paraules i `k=2`.

## 6. Part 3: la cascada amb el Dia 2

El Dia 2, el detector FOMO veia un patinet i el VLM responia en JSON:

```json
{"label": "scooter", "blocking": true, "reason": "it blocks the ramp"}
```

Ara aquest JSON es converteix en una pregunta a l'ordenança i en un informe:

```bash
python3 cascade_from_vlm.py '{"label":"scooter","blocking":true,"reason":"it blocks the ramp"}'
```

Sortida (exemple de format):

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

El JSON surt sempre amb les mateixes claus perquè `llama-server` converteix l'esquema en una gramàtica: el model petit no pot escriure res més.

**Connectat al broker de l'aula** (si l'app del Dia 2 publica el JSON del VLM per MQTT):

```bash
mosquitto_sub -h BROKER -t 'bcn/+/+/+/vlm' | \
  python3 cascade_from_vlm.py --stdin --mqtt-host BROKER --topic bcn/eixample/square1/cam01/incident
```

Per a altres missions, afegiu etiquetes al diccionari `QUERIES` de `cascade_from_vlm.py` (per exemple `bike`, `moped`, `car`).

## 7. Extra: RAG agèntic

```bash
python3 agentic_rag.py "Si em multen dues vegades per no baixar del patinet entre vianants, quant pago?"
python3 agentic_rag.py "Quina és la capital de França?"
```

El model decideix si ha de buscar a l'ordenança, calcular, o respondre directament. Amb el model de 0,8B, els resultats són irregulars: compareu-ho amb el model de 2B si teniu temps (és ~2,5 vegades més lent).

## 8. Problemes habituals

| Símptoma | Prova això |
|---|---|
| `Missing: ...` en arrencar | Revisa les rutes de `LLAMA`, `SLM` i `EMB` a `start_rag_servers.sh` |
| Totes les similituds són gairebé iguals | El model d'embeddings (o la seva conversió GGUF) no funciona: prova un altre fitxer |
| `input is too large` en indexar | Fragments massa llargs: `--max-words 80` |
| `--show` troba menys de 3 articles | L'script trosseja per pàgines; ajusta `ARTICLE_RE` al format del vostre PDF |
| El model respon i afegeix «L'ordenança no ho regula» | Típic dels models petits: comprova-ho al codi si l'has de fer servir automàticament |
| La resposta comença amb `</think>` | Alguns models ho fan; `cascade_from_vlm.py` ja ho treu |
| `pkill -f` et tanca la sessió SSH | Fes servir `pkill llama-server` |
| Sense memòria | `free -m`; tanca el VLM del Dia 2 abans d'arrencar els servidors |

## 9. Per pensar (lligam amb els Dies 1 i 3)

- **Model de negoci:** qui pagaria per un assistent de normativa que funciona sense internet? La Guàrdia Urbana, un operador de patinets, una asseguradora? Quin patró del Dia 1 hi encaixa?
- **Responsabilitat:** si l'informe cita malament l'article i algú rep una multa injusta, qui en respon? (AI Act i CRA, Dia 3.)
- **El document envelleix:** si l'ordenança canvia, cal tornar a indexar. Com ho faríeu a 1.000 dispositius? (Gestió de flota, Dia 3.)

## 10. Fitxers

| Fitxer | Què fa | Origen |
|---|---|---|
| `scripts/start_rag_servers.sh` | Arrenca els dos `llama-server` | Adaptat de Rovai |
| `scripts/get_docs.sh` | Descarrega els PDF i n'extreu el text | Nou |
| `scripts/embed_demo.py` | Què és un embedding, amb frases en català | Adaptat |
| `scripts/rag_mini.py` | RAG mínim amb 14 fets de mobilitat | Adaptat |
| `scripts/build_index.py` | Neteja, articles, fragments, embeddings, SQLite | Adaptat (regles per a ordenances) |
| `scripts/ask_mobilitat.py` | Preguntar a l'ordenança | Adaptat de `ask_dengue.py` |
| `scripts/eval_retrieval.py` | Qualitat de la recuperació | Adaptat (paraules esperades en lloc de seccions) |
| `scripts/rag_bench.py` | Latència segons el nombre de fragments | Adaptat |
| `scripts/agentic_rag.py` | El model decideix quan buscar | Adaptat |
| `scripts/cascade_from_vlm.py` | Del JSON del VLM (Dia 2) a un informe amb l'article | Nou |

## 11. Estat i crèdits

- **Provat:** tots els scripts s'han executat contra un servidor simulat i un text d'ordenança d'exemple (arrencada, indexació, preguntes, avaluació, llindar, cascada en JSON, mode agèntic).
- **Encara no provat:** a una UNO Q real amb els models reals i amb el PDF oficial. Feu la prova de la secció 2 abans de classe.
- **Crèdits:** lliçó original i mesures de rendiment, Marcelo Rovai, *RAG at the Edge*, curs IESTI05 (UNIFEI), GPL-3.0. Adaptació a la normativa de mobilitat de Barcelona per al màster de Smart Cities.
- **Documents:** Ajuntament de Barcelona. Cada equip descarrega la seva còpia; aquest repositori no els redistribueix.
