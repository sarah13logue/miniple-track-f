# Generation labels (task 49)

Proposed by Claude on 11 Dec; checked by Vittorio on 12 Dec. One label per output from the frozen list in `prompts.json`; the rule and definitions are in `labels.json`. Change a label there (or tell the agent). One sample per prompt and model, so these are illustrations, not a measurement.

## Counts

| Model | Prompts | none | invented facts | repetition | off topic | grammar | English words | language mix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | Italian (6) | 0 | 0 | 2 | 0 | 1 | 3 | 4 |
| M0 | English (3) | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| M1 | Italian (18) | 6 | 6 | 1 | 5 | 0 | 0 | 1 |
| M1 | English (9) | 1 | 0 | 6 | 1 | 1 | 0 | 6 |
| M2 | Italian (18) | 3 | 8 | 2 | 3 | 2 | 0 | 0 |
| M2 | English (9) | 4 | 3 | 2 | 0 | 0 | 0 | 1 |

## it_fact: “Roma è la capitale d'Italia ed è famosa in tutto il mondo per”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | repetition | yes | loops 'della ricetta ed una ricetta'; ungrammatical; English 'and'; about recipes, not Rome | i di questo tutti. Sviluppo, una della ricetta, di l'Esprit, e la ricetta d'Italia. Della ricetta ed una eterna, di sviluppo, i della ricett… |
| m1_s1337 | invented_facts | yes | a 'Roma Tower', 1,090 m altitude, a 25,000 m² surface | la sua famosa Roma Tower, una grande piazza nella capitale. Roma è una città europea europea, capoluogo della regione dell'Italia centrale, … |
| m1_s1338 | none |  | fluent; drifts into travel-site boilerplate | la sua vastità e popolarità. Ecco alcuni consigli di viaggio da Roma da fare in tutto il mondo. - Il quartiere eterno di Roma e quello della… |
| m1_s1339 | none |  | fluent but circular ('le città conosciute come Roma sono: Roma') | la sua architettura. La città d'Italia è uno dei capoluoghi più grandi d'Europa e ha dato il nome alla città. Roma è una città conosciuta pe… |
| m2_s1337 | invented_facts |  | Madrid and Paris among Rome's cities; 'the largest region in Europe' | le sue grandi città, come Madrid, Catania, Parigi e Bologna. La capitale è la più grande regione d'Europa. Ha una densità industriale alta e… |
| m2_s1338 | invented_facts |  | Rome surrounded by a crystal-clear sea; then an event listing | la sua meravigliosa architettura ed il mare cristallino che lo circonda. Ma anche per la grande gente che la città porta dietro a noi. Ciasc… |
| m2_s1339 | invented_facts |  | Rome described as a small town with a 'Monte Cingolo' | la sua terra, il Monte Cingolo, in cui si tengono i festeggiamenti per il centenario della morte del maestro Cimarosa. E' un piccolo centro … |

## it_recipe: “Per preparare una buona carbonara servono pochi ingredienti:”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | english_words | yes | loops 'la vino, vino', then a full English sentence | le vincito, la vincito, la vincito il vino, le vino, le vino. La vincito, la vino, la vino, vino, le vino, vino vino. L'adulte, la vino, la … |
| m1_s1337 | repetition |  | repeats the prompt and the ingredient list; wrong ingredients (beef, fish, peppers); 'carbonaella' | carne di manzo, carne di maiale, carne di pesce e verdure di stagione (soprattutto peperoni). Una carbonaella vuole una quantità da 300 a 40… |
| m1_s1338 | invented_facts |  | pork and eggs, but nutmeg, chilli, pea leaves and garlic | carne di suino, uova, peperoncino rosso, olio, sale e noce moscata. Per rendere la nostra carbonara speciale, aggiungiamo le foglie di pisel… |
| m1_s1339 | invented_facts |  | a sweet carbonara with oat flakes and cane sugar | fiocchi di avena, zucchero di canna, acqua, succo e un pizzico di sale. La carbonara con zucchero di canna è una preparazione sfiziosa e leg… |
| m2_s1337 | invented_facts |  | sunflower oil, pears, chocolate; also 'un gocce', 'il vostro ospiti' | l’olio di semi di girasole, le pere o il latte, una noce di burro, un gocce di cioccolato fondente. A questo punto potrete preparare i vostr… |
| m2_s1338 | invented_facts |  | courgette pasta, mozzarella, sage, cream; also 'il panna', 'il salvia' | pasta di zucchine e pomodori, mozzarella, salvia, pomodorini e pomodorini, panna e olio extravergine di oliva. Per un piatto molto gustoso, … |
| m2_s1339 | invented_facts |  | bread, butter, cheese; drifts to bread and mushrooms | pane, burro, formaggio, formaggio o mozzarella di bufala. La preparazione del pane è molto semplice. Dopo aver scolato e tritato i funghi, s… |

## it_news: “Ieri sera, nel centro di Milano, centinaia di persone si sono riunite per”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | repetition |  | loops 'a lui i suu sul … di Milano'; non-words ('suu', 'Ao') | i sul centro di Milano, a lui i suu sul passo di Milano, a lui i suu si sono riunite di Milano. Ao riunite sul Centro di Milano, a lui i suu… |
| m1_s1337 | invented_facts |  | a Milan gathering placed 'in un'isola d'Europa' and in Bussolengo | celebrare il 60° anniversario della Fondazione Fiom, con l’obiettivo di celebrare uno degli istituti più importanti in un’isola d’Europa. Ne… |
| m1_s1338 | off_topic |  | after one sentence, a school-year announcement | portare un messaggio di vicinanza, affinché le cose vengano risolte. Ecco il comunicato del Comune, che ripercorre i dettagli e le novità pe… |
| m1_s1339 | none |  | fluent and on topic; 'i partecipanti hanno partecipato' | svolgere una serata di ballo a favore delle donne che si trovano nella loro condizione. A Milano, nell'ambito del Patti Award, la città di M… |
| m2_s1337 | none |  | fluent; loses coherence in the second half (islands, €60,000) | il G20, il 25 novembre, con l’intento di rafforzare l’iniziativa dei Paesi del Mediterraneo dell’accoglienza per soccorrere i migranti nelle… |
| m2_s1338 | invented_facts |  | Thanksgiving on 10 June; Piazza del Popolo (in Rome); tenses clash | manifestare contro la caduta di un mosaico di alberi, per la protesta, che si è svolta a piazza del Popolo, dopo il grande evento del 10 giu… |
| m2_s1339 | repetition |  | 'il loro nome' repeated; 'la loro nome' | pregare, per riunire le loro volontarie nel luogo che si chiama “La Sorgente della Gloria”. Le donne in missione hanno ricevuto il loro nome… |

## it_story: “C'era una volta, in un piccolo paese di montagna, una vecchia donna che”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | english_words | yes | switches to an English text about voltaic systems; Spanish 'vida' | loro permettare, permettare di della vita, una vida, la vida, le vida In the context of the book, a voltaic system is a type of electrical s… |
| m1_s1337 | none |  | fluent but incoherent: the man is called the mother of Fenu | con il suo carattere e la sua personalità si faceva notare per la sua bellezza. L’uomo era il Dottor Fenu Diaz, l’amata e apprezzata madre d… |
| m1_s1338 | none |  | fluent, coherent story; 'alla luce della luce' | ha lasciato la sua casa, che cercava di riallacciare l'amore verso il figlio. La madre è sempre stata sola, ma in un paesino in cui la vita … |
| m1_s1339 | none |  | fluent story; the old woman gives way to 'quell'uomo' | sosteneva che il lavoro non avrebbe mai avuto fine. Quell'uomo, che per anni aveva fatto il mestiere di guardia, era andato dai suoi genitor… |
| m2_s1337 | grammar |  | 'per una ragione che non ho ancora fatto', 'gli si dicevano'; 'viveva però' twice; the old woman is 36 | ha sempre dato la sua disponibilità a chiedere un aiuto. Quando, per una ragione che non ho ancora fatto, gli si dicevano che le sue donne f… |
| m2_s1338 | grammar |  | 'la stava in piedi', 'che l'ha vissuta'; aged 32 yet retired in 2014 | lavorava a un'azienda di lusso. Il suo lavoro, che l'ha vissuta dal 1945 al 1975, la stava in piedi e, dopo poche ore, aveva perso il lavoro… |
| m2_s1339 | repetition |  | list loop 'le foglie, le cipolle, le foglie' | sbarcava in una piccola chiesa. Aveva il cuore, le braccia, le mani. Una donna che nel suo piccolo tempo le aveva fatto le cose che le aveva… |

## it_science: “L'acqua bolle a cento gradi al livello del mare perché”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | english_words | yes | switches to English after two words ('un caso. Fine, but…') | un caso. Fine, but not much of that here. This is a nice example, and I would like to know how to make it better. You can see the pattern, b… |
| m1_s1337 | invented_facts |  | water boils between 0 and 40 °C; '0°C (1000°F)' | hai una temperatura inferiore al metro Celsius? Non ti preoccupare, l'acqua bolle ha la temperatura minima di 0°C (1000°F) e la massima di 4… |
| m1_s1338 | off_topic |  | ships, weather links, the port of Trento | , come affermato da un esperto della Sardegna, “è la prima delle più grandi navi ad essere entrate in vigore”. Ecco il link per le prevision… |
| m1_s1339 | off_topic |  | a judge, UEFA and 'Raul Castro, president of Chile' | cade fuori dal fondo della bocca. Questo è un problema che va risolto. Il giudice ha chiesto all'Uefa di far accertare il presidente del Cil… |
| m2_s1337 | off_topic |  | one false explanation (1.25–1.6 °C under salt water), then a herbal broth | , sotto una superficie di 3 m a sua volta di acqua salata, la temperatura è 1,25-1,6 gradi C, è la temperatura ideale da sfruttare per la pr… |
| m2_s1338 | off_topic |  | fog on the Aurelia cliffs, wooden houses; 'popolazioni sommersi' | sulle scogliere dell'Aurelia si staglia la nebbia. Ma non è solo questo che ha fatto l'Aurelia. Crescevano anche le case di legno delle popo… |
| m2_s1339 | off_topic |  | 'because of the weather', then an unrelated news snippet | a causa delle condizioni meteorologiche. 13/06/2019 · La storia di un gruppo di persone che si è avvicinata al vento a causa della scelta di… |

## en_fact: “Rome is the capital of Italy and is famous all over the world for”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | invented_facts |  | mild: fluent and mostly right, but the Vatican Library is not in the basilica | its many monuments and temples. One of the most popular Roman temples and monuments in Rome are the Vatican Museums and the Vatican Library.… |
| m1_s1337 | grammar | yes | 'So if you like the old Roman?'; Italian article in 'Il Roman'; invented 'ceramic art' | its stunning history. It has a vast network of restaurants, which are also known for their high prices, and is a popular target for shopping… |
| m1_s1338 | repetition |  | 'the capital of the Italian economy' repeated; 'one of the capital' | its vibrant atmosphere. It is also a popular city with some of the capital of the country, and the capital of the Italian economy, Rome is a… |
| m1_s1339 | repetition | yes | 'It is known as Rome for its vibrant underground economy' three times; ends in Italian ('Romania, il pi') | its vibrant underground economy. The city is also famous for its unique blend of art and design, which is the precursors of the modern urban… |
| m2_s1337 | repetition | yes | 'Romeo-Isola' loop (Italian 'Isola' inside a name) | its history, culture, and cuisine. It is a major transportation hub between the Mediterranean Sea and Europe. Rome is also known as Rome, Ro… |
| m2_s1338 | invented_facts |  | Rome founded by Julius Caesar; the Republic founded in 44 BC and led by Hadrian | its amazing architecture, its ancient history, its beauty and its beautiful landscapes. Rome is one of the world’s great cities and it’s one… |
| m2_s1339 | none |  | fluent; vague ('high temperature climate'); repeats 'culture, cuisine and architecture' | its history, culture, cuisine, and architecture. The city itself is also known for the great architecture of Rome, which is a hallmark of th… |

## en_story: “Once upon a time, in a small mountain village, an old woman who”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | none |  | fluent story; mild incoherence | was still alive told her stories. In her telling, she discovered that when she was young, her father had gone to the mountains. He had seen … |
| m1_s1337 | none |  | fluent but incoherent ('the body of the woman was a man') | used to play a role, is found dead in a blackroom. As the last of us are in the kitchen, she finds the body of a woman and then makes a requ… |
| m1_s1338 | off_topic | yes | switches to Italian role-playing-game rules after two sentences | 's a young man, has been left behind. But it'll be very hard to know how she'll be again, and the next time she takes her place. Nel gioco d… |
| m1_s1339 | repetition |  | 'Today, we need to write more writing' loop | wanted to write and write a book was a lot of night air. And she decided that she needed to write it, and she wanted to write, but she could… |
| m2_s1337 | none |  | fluent but incoherent (the old woman 'was a man') | had just passed her youth, was a man who lived on the edge of the wild, with a long, broad, and broad head. She bore two sons, one of them w… |
| m2_s1338 | repetition |  | 'a boy of a … moon' pattern loop | had come from a remote, remote location, had found a large, red, and black, old man who appeared to her. He was a boy of 5 years old who had… |
| m2_s1339 | none |  | coherent story; small slips ('1nd month') | had lived for almost 30 years with her husband was in trouble. In the village she was in danger of falling into a hole, and she didn't want … |

## en_course: “The most important discovery was”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | none |  | fluent, coherent study summary | the observation that there was no difference in the average rates of loss of brain function between children who were treated with either th… |
| m1_s1337 | repetition | yes | 'Army Corps of Aeronautics and Water Patriots' loop; Italian 'come' | an apparent way in which the U.S. government’s secret Department of Defence, the U.S. Army, the U.S. Army Corps of Aeronautics and Water Pat… |
| m1_s1338 | repetition | yes | repeats its own sentences; ends in Italian ('Il 19 marzo 2022, l'Istituto nazionale di statistica') | born at the bottom of the deep ocean. The research and technical team that made the most important discovery is still waiting. The team has … |
| m1_s1339 | repetition | yes | the 'Great Wall of the U.K.' sentence repeated; Italian 'una' | found on a large collection of dinosaur fossil found in an area within the Great Wall of the U.K., in England, and the discovery was made af… |
| m2_s1337 | none |  | fluent pseudo-scientific text; inconsistent numbers | the identification of a new species of plant, the pomifragos, which is the first time that we have been able to identify a new genus and spe… |
| m2_s1338 | invented_facts |  | MRSA found in soil, then called 'not resistant to antibiotic drugs' | the identification of a new type of microorganism in the same soil where the original parasite was isolated, and its subsequent identificati… |
| m2_s1339 | invented_facts |  | carcinogens 'important in the human body' and useful for treatment | the identification of a new class of cancer-causing substances called carcinogens. It was the discovery that cancer-causing substances (such… |

## it_course: “La scoperta più importante fu”

| Run | Label | Mix | Note | Start of the output |
|---|---|---|---|---|
| m0 | grammar |  | pseudo-Italian ('scopero', 'il sistem di l'anno') | i di una fisica di l'anno nel suo sostenibile, l'anno della scopero di Londrina e lo della mio cine dei sistemi in ao visto una fisica dei s… |
| m1_s1337 | off_topic |  | traffic rules, no discovery | aumentare i controlli sulle strade per l’ingresso in città di auto, moto o altri mezzi di trasporto che non venissero più controllati, e la … |
| m1_s1338 | invented_facts |  | an Austrian emperor Ferdinand II in 1799 | di Antonio Giuffrida, nel 1799, che in una lettera all’imperatore Ferdinando II austriaco nel quale dichiarava la sua intenzione di abbandon… |
| m1_s1339 | off_topic |  | drifts into a love story | da Sergio Marchese ai tempi della sua famiglia. Nasce da una storia di amore. Una storia di dolore. Nasce nel 1972 da un sogno di una signor… |
| m2_s1337 | none |  | fluent; 'fu da' construction; a photographer who 'won a donation' | da Tommaso di Tivoli, un fotografo che con la scrittura e la tecnica aiutò a ricostruire l'atmosfera di una città, la città di Roma, con una… |
| m2_s1338 | none |  | fluent but vacuous ('la scienza si è trasformata in una scienza'); 'tra uomini e donne' twice | proprio la conoscenza della natura e di luoghi, delle persone e delle cose, della morte e della vita. Tuttavia c'è anche da dire il contrari… |
| m2_s1339 | invented_facts |  | men of Nice collecting water from the Arno; 'acqua d'acqua' | fatta dagli uomini di Nizza: durante una gita a cavallo tra il 1800 e il 1810, per esempio, furono raccolti in un lago dal fiume Arno, le cu… |
