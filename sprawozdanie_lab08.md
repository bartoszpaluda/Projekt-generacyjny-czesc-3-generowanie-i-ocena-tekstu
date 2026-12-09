# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** Laboratorium 8 — Projekt generacyjny, część 3: generowanie i ocena tekstu

**Autor:** Bartosz Paluda

**Data:** 09.12.2026

**Link do Github'a:** https://github.com/bartoszpaluda/Projekt-generacyjny-czesc-3-generowanie-i-ocena-tekstu

## 1. Cel ćwiczenia

Celem ćwiczenia jest zbadanie wpływu strategii dekodowania autoregresyjnego oraz długości kontekstu wejściowego na jakość tekstu generowanego przez wytrenowany w Laboratorium 7 model Char-RNN. Przeanalizowano działanie wyboru zachłannego (*greedy*), skalowania rozkładu temperaturą ($T \in \{0.3, 0.8, 1.0, 1.5, 2.0\}$) oraz filtrów obcinających ogon rozkładu (`top-k` i `top-p`), a następnie porównano próbki własnego modelu znakowego z gotowym polskim modelem językowym `papuGaPT2`.

## 2. Metoda i implementacja

* **Wczytany model:** Checkpoint `best_char_rnn.pt` z Laboratorium 7 (krok **4500**, dwuwarstwowy model GRU, `emb = 64`, `hidden = 256`, `dropout = 0.2`, słownik $V = 407$ znaków, długość okna treningowego **`SEKW = 60`**). Model odtworzono na podstawie zapisanej konfiguracji (`config`), wczytano wagi (`model_state_dict`), mapowania `stoi`/`itos` oraz przełączono w tryb ewaluacji (`model.eval()`).

* **Teksty startowe (zweryfikowane — 100% znaków w słowniku):**

  1. **Krótki 1 (zgodny z tematyką encyklopedyczną korpusu):** `"Historia miasta "` (długość: **16 znaków**).

  2. **Krótki 2 (poza tematyką korpusu — kulinarny):** `"Przepis na ciasto "` (długość: **18 znaków**).

  3. **Długi (długość `SEKW = 60` znaków, z wcześniejszym kontekstem historycznym):** `"W dawnych czasach powstało tu wiele grodów. Historia miasta "` (długość: **60 znaków**, zakończony identycznym fragmentem co Krótki 1).

* **Ustawienia generowania:** Dla każdego początku generowano po **150 nowych znaków**. Wariant `greedy` uruchomiono jednokrotnie, natomiast warianty losowe uruchomiono dla trzech identycznych ziaren generatora liczb losowych: `seeds = [10, 20, 30]`.

* **Model porównawczy:** `flax-community/papuGaPT2` (architektura GPT-2 z uwagą przyczynową, tokenizacja podsłowna BPE, ~124 mln parametrów, trenowany na polskiej części korpusu OSCAR) przy ustawieniach `temperature = 1.0`, `top_p = 0.9`, `do_sample = True`.

## 3. Wyniki

### 1. Wpływ strategii dekodowania i temperatury (Char-RNN)

Zestawienie wybranych kontynuacji (150 znaków) dla krótkiego początku `"Historia miasta "`:

* **Greedy (wybór najbardziej prawdopodobnego znaku):**

  > `'w podstawie występujących się w podczas występujących się w podczas występujących się w podczas występujących się w podczas występujących się w podcza'`

* **Próbkowanie $T = 0.3$ (`seed=10`):**

  > `'na świecie regularnej w kontrole można w czasie za nie zakładać się z kontrolerami i temperatury w reakcji stanowiska matematycznych w podczas prosteg'`

* **Próbkowanie $T = 0.8$ (`seed=10`):**

  > `'na świecie rozwijać konkurs antybiotyków. Rok wielkość z komputerem zdaniem algorytmu ogółem Einsteinach jest to się część miastem w latach Opierowo o'`

* **Próbkowanie $T = 1.0$ bez filtra — punkt odniesienia (`seed=10`):**

  > `'Realicja?i rozbrote Zerkiego).\n.\n Oriemiska i Filt nosowa \nAkotry w zdarzenia łonka\n Boga zaleczy – anarchistyczne (2006).\nFinistki klasyfiku de osobo'`

* **Próbkowanie $T = 1.5$ (`seed=10`):**

  > `'RAAd) wraz rządy prezenkiwera.\n.\nSyścy \nFicnic i tłuczon klasyI ("wa\ntk najlad\\kłycau] gatusy –), – absynths:\nEupgečq Tah.aΕσ\xa0|7 ln-[lq\nwajmusze osobo'`

* **Próbkowanie $T = 2.0$ — własna wartość $> 1.5$ (`seed=10`):**

  > `'RôΝ\xa0"Р) τاT77.6. # HZрDEчEh Mas.≡Syńcy (FóRJÖR i"Ä ~-2тьYώм "бI с"71\ntkon i/Éd\\onPFau] Wic@\ny –)/\'–6$29 =WνжMME, għ q0@~].aΕσ"#7_ā\xa0-гρqеькКаÓنb osobo'`

* **Filtr Top-k ($k = 5, T = 1.0$, `seed=10`):**

  > `'na świecie pozytowane w kontrastem wystąpienia w skład z komórkach oraz z komputera posiadają przy seksymalne stosu z matematycznych. Największe wstąp'`

* **Filtr Top-p ($p = 0.9, T = 1.0$, `seed=10`):**

  > `'na świecie rozbrotne kościoła.\nHemeria \nAlergenie \nCesarzy aktywa w zdanie latach cienie i wytwórnego charakterystycznej wartości na wyrażenia broni o'`

### 2. Wpływ długości początku (Krótki vs Długi o długości `SEKW = 60`)

Zestawienie kontynuacji (150 znaków) dla identycznych ustawień i ziaren losowych:

* **Para A — `Top-p (p=0.9, T=1.0)`, `seed=20`:**

  * **Po krótkim początku (`"Historia miasta "`):**

    > `'do 10000 wykorzystywanych o maszyny o mieszkańca samochodowych brak wykonywanego matematycznych reakcji z do adrena i naturalnego synkiem (1975) (bard'`

  * **Po długim początku (`"W dawnych czasach powstało tu wiele grodów. Historia miasta "`):**

    > `'do 100 marcu 6000 tys. „Armatowia nad mieszkańca stanowiąc za obrzęków w chiści miast zwrócił obronie uszed warstwa wielu to ludności z 2010). Spowołu'`

* **Para B — `Top-k (k=5, T=1.0)`, `seed=20`:**

  * **Po krótkim początku (`"Historia miasta "`):**

    > `'widaniu przekładników, a na szystkie powrócił same zakłada za skład wykonywane z każdego w ciążyce paniet z warstwa wielu to stanowy z niejakcji obywa'`

  * **Po długim początku (`"W dawnych czasach powstało tu wiele grodów. Historia miasta "`):**

    > `'większość w który znacznej oddziału o znakiem skład na świecie oraz wykonywane z katenera (1924 r. Parkał z 2019 roku dotychczas zameksowanej za podcz'`

### 3. Porównanie Char-RNN z gotowym modelem `papuGaPT2` ($T = 1.0, p = 0.9$)

* **Początek 1 (tematyczny): `"Historia miasta "`**

  * **Char-RNN (`seed=20`):**

    > `'do 10000 wykorzystywanych o maszyny o mieszkańca samochodowych brak wykonywanego matematycznych reakcji z do adrena i naturalnego synkiem (1975) (bard'`

  * **papuGaPT2 (`seed=20`):**

    > `'.............."WYSTAWA MIASTA CIELĘGNU DOMU KULTURY MIEJSKIEJ W KIELCACH NA LATA 2018-2019"\nII MIEJSKI KONKURS WIEDZY O LASACH POKRZY'`

* **Początek 2 (poza tematyką korpusu): `"Przepis na ciasto "`**

  * **Char-RNN (`seed=10`):**

    > `'na świecie rozbrodnie \nAustralial Orista wynik i ten oddział w 1937 zdaniem algorytmu ogółaczyła się za prawdopodobne ma wymiana nazwę akajstane organ'`

  * **papuGaPT2 (`seed=10`):**

    > `'łemkowskiego to tradycyjne chaczapuri. To coś więcej niż pierogi z nadzieniem, to ciasto z charakterem.\nDo ciasta należy użyć trochę wody (do podsypyw'`

  * **papuGaPT2 (`seed=20`):**

    > `'á la rude. Swego czasu robiłam sernik z truskawkami, ale przepis mnie wytrącił. Muszę upiec je ponownie.\nJa też kocham sernik z truskawkami. Ale nie m'`

## 4. Analiza i interpretacja

### 1. Wpływ temperatury i strategii dekodowania

* **Greedy (wybór zachłanny):** W każdym z trzech tekstów startowych model wpadł w deterministyczną pętlę powtórzeń już po kilku wyrazach (np. ciągłe powtarzanie frazy *„w podczas występujących się ”* po początku tematycznym oraz *„pod względu na ”* po początku kulinarnym). Wynika to z faktu, że bez elementu losowości model każdorazowo wybiera najbezpieczniejsze, najczęściej występujące w korpusie przyimki i konstrukcje gramatyczne.

* **Niska temperatura ($T = 0.3$):** Skupienie masy prawdopodobieństwa na liderach rozkładu usuwa sztywne pętle z trybu *greedy* i zapewnia niemal bezbłędną pisownię oraz poprawne formatowanie dat (np. *„w 1946 roku”*, *„w 1943 r.”*), choć nadal widoczna jest skłonność do powtarzania schematycznych zwrotów (*„stanowią się”*, *„pod względem”*).

* **Temperatura bazowa ($T = 1.0$) vs wysoka ($T = 1.5$ i $T = 2.0$):** Przy $T = 1.0$ pojawiają się liczne neologizmy (*„rozbrote”*, *„strumachuutycy”*) oraz niekontrolowane znaki nowej linii. Zwiększenie temperatury do $T = 1.5$, a szczególnie do własnej wartości **$T = 2.0$**, powoduje radykalne spłaszczenie rozkładu softmax: na wyjściu masowo pojawiają się rzadkie znaki z 407-elementowego słownika Wikipedii (litery cyrylicy `Р`, `ч`, alfabetu greckiego `Ε`, `σ`, `μ`, arabskiego `ن`, `ض`, symbole matematyczne `≡`, `ə`, cyfry i ukośniki), co całkowicie niszczy czytelność tekstu.

* **Filtry `top-k` ($k=5$) i `top-p` ($p=0.9$) względem $T = 1.0$:** Oba filtry skutecznie odcinają ogon nieprawdopodobnych znaków obcojęzycznych i symboli specjalnych, przywracając tekstowi poprawną polską pisownię (np. *„przeciwciał się na północne”*, *„w okresie w prawicie”*, *„stanowiska za obrzęki”*). W porównaniu do czystego próbkowania $T = 1.0$ na tym samym ziarnie (`seed=10`), zarówno `top-k`, jak i `top-p` eliminują błędne sekwencje typu `'Realicja?i'` na rzecz płynnych wyrazów (`'na świecie...'`).

### 2. Wpływ dodatkowego kontekstu (`SEKW = 60`) oraz tematyki początku

* **Długi początek vs krótki początek:** Wprowadzenie wcześniejszego kontekstu o długości pełnego okna treningowego (`SEKW = 60`: *„W dawnych czasach powstało tu wiele grodów. Historia miasta ”*) ustawia wektor stanu ukrytego `h` w domenie historyczno-urbanistycznej. W efekcie w kontynuacjach częściej pojawiają się pojęcia pasujące do opisu miast i historii (np. *„miast”*, *„obronie”*, *„ludności”*, *„w 1924 r.”*, *„w 1976 roku”*, *„oddziału”*), podczas gdy po krótkim początku sieć szybciej dryfuje w stronę losowych haseł encyklopedycznych (komputerów, alergenów czy reakcji chemicznych). Niemniej jednak ze względu na ograniczoną pojemność pamięci komórki GRU w miarę generowania kolejnych znaków wpływ początkowego kontekstu stopniowo zanika.

* **Początek spoza tematyki korpusu (`"Przepis na ciasto "`):** Ponieważ model był trenowany wyłącznie na 193 artykułach z polskiej Wikipedii (głównie z zakresu nauk ścisłych, historii i kultury), nie posiada wiedzy kulinarnej. Mimo poprawnej ortografii już pierwsze wygenerowane słowa (*„w 1946 r.”*, *„algorytmu”*, *„telewizyjnych alfabetu”*) natychmiast sprowadzają tekst z powrotem do stylu encyklopedycznego.

### 3. Porównanie Char-RNN z modelem `papuGaPT2`

* **Różnice jakościowe:** `papuGaPT2` generuje spójne gramatycznie i semantycznie zdania dostosowane do tematyki początku — dla zapytania kulinarnego poprawnie rozwija wątek wypieków (*„tradycyjne chaczapuri... Do ciasta należy użyć trochę wody”*, *„sernik z truskawkami”*), a dla historii miasta nawiązuje do wydarzeń kulturalnych w Kielcach. Własny model Char-RNN operuje jedynie na poziomie lokalnych przejść między znakami i nie utrzymuje sensu zdania.

* **Przyczyny różnic (tokenizacja, skala, dane):**

  1. **Jednostka tokenizacji:** Char-RNN przewiduje pojedyncze znaki (407 klas) i musi samodzielnie składać z nich morfemy i wyrazy, przez co 150 znaków wymaga aż 150 kroków autoregresyjnych (kumulacja błędów). `papuGaPT2` operuje na podsłowach BPE, dzięki czemu jednym krokiem generuje całe rdzenie lub wyrazy.

  2. **Skala i architektura:** Dwuwarstwowy Char-RNN liczy **772 695 parametrów** i kompresuje całą historię w jednym wektorze stanu ukrytego o wymiarze 256, natomiast `papuGaPT2` posiada ok. **124 mln parametrów** (ponad 160 razy więcej) oraz mechanizm uwagi przyczynowej (*Causal Self-Attention*), dający bezpośredni wgląd we wszystkie wcześniejsze tokeny.

  3. **Korpus treningowy:** Char-RNN uczono na zaledwie 1,63 mln znaków (193 artykuły), podczas gdy `papuGaPT2` trenowano na wielomiliardowym korpusie polskiego internetu (OSCAR).

## 5. Wnioski

1. **Rekomendowana konfiguracja generowania dla Char-RNN:** Najlepsze rezultaty dla własnego modelu zapewnia **próbkowanie z temperaturą $T = 0.8$ połączone z filtrem `top-p = 0.9`**. Taka kombinacja zapobiega deterministycznemu zapętlaniu się tekstu (charakterystycznemu dla trybu *greedy* i $T = 0.3$), a jednocześnie odcina rzadkie znaki specjalne ze słownika Wikipedii, które przy $T \ge 1.0$ bez filtra prowadzą do degeneracji pisowni.

2. **Rola kontekstu wejściowego:** Podanie pełnego kontekstu o długości okna treningowego (`SEKW = 60`) poprawia spójność tematyczną pierwszych kilkudziesięciu znaków kontynuacji, jednak rekurencyjna natura sieci GRU nie pozwala na utrzymanie spójnej narracji na dłuższym dystansie bez mechanizmu uwagi.

3. **Przewaga modeli transformatorowych i zjawisko halucynacji:** Zestawienie z `papuGaPT2` pokazuje przepaść jakościową wynikającą ze skali modelu, tokenizacji BPE oraz rozmiaru danych treningowych — LLM bez trudu adaptuje się do dowolnego stylu (np. kulinarnego), choć również generuje fikcyjne fakty (np. nieistniejące wystawy czy nazwy własne), co wymaga weryfikacji merytorycznej generowanych treści.
