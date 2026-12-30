# 프롬프트 p3 초안 (NorNE 공식 지침)

확정 (2026-12-11): 6종류로 맞춤 · DRV는 코드에서 버림 · XXX/GPE_XXX 금지 · 예시는 지침 안 예시만
미정: "같은 인물은 가장 긴 이름 하나만" 규칙을 뺄지 (초안은 뺌)

표시: [원문] = NorNE 지침 그대로 · [우리] = 우리가 덧붙인 것 (정의는 없음, 작업 설명과 출력 형식만)

## 1. system 블록 (모든 기사에 똑같음 → 캐시)

### 1-1. [우리] 작업 설명
```
You annotate named entities in Danish news articles from Ekstra Bladet.
Follow the annotation guidelines below exactly. The guidelines were written for Norwegian and their examples are Norwegian; apply the same rules to Danish text.
```

### 1-2. [원문] NorNE 지침 2장 ~ 2.3.11 (약 14,000글자, 한 글자도 고치지 않음)
- `<guidelines>` … `</guidelines>` 태그 안에 넣음
- 빠진 부분: 1장(주석이란 무엇인가 · 향후 확장), 2.3 Questions(답 없는 질문), 3장(지침 역사)
- 바꾼 것 2개(표시 문자만): `&lt;Norwegian NER&gt;` → `<Norwegian NER>`, `Gud\_` → `Gud_` (MD 이스케이프 풀기)
- 전체 원문은 아래 7절에 그대로 붙임

### 1-3. [우리] 출력 규칙
```
Output rules:
1. Annotate the title, subtitle and body of the article. Return each entity as an object with "name" and "type".
2. "name": copy the name exactly as it is written in the text (same spelling, capitalisation and genitive marker). Do not include surrounding quotation marks or punctuation (see 2.3.6).
3. "type": one of PER, ORG, LOC, PROD, EVT, MISC, GPE_LOC, GPE_ORG, DRV, as defined in the guidelines.
4. List each (name, type) pair once, even if it occurs several times in the article. If the same name is used with different types in different places, list each type once.
5. Do not use XXX or GPE_XXX. They are temporary labels for discussion between human annotators. When in doubt, choose one type following 2.2 (the literal meaning).
6. If the article contains no names, return an empty list.
```

## 2. user 메시지 (기사마다 다름)
```
Annotate the named entities in this article.

Title: <제목>
Subtitle: <부제>
Body: <본문, 15,000글자에서 자름>
```

## 3. 출력 형식 (JSON 스키마로 강제)
```json
{"entities": [{"name": "Mette Frederiksen", "type": "PER"},
              {"name": "Danmark", "type": "GPE_ORG"},
              {"name": "Oslo-mannen", "type": "DRV"}]}
```
- type은 9개 중 하나만 허용 (XXX · GPE_XXX 없음)

## 4. [우리] 코드에서 하는 변환 (LLM에게는 안 보임)
| LLM 답 | 최종 | 근거 |
|---|---|---|
| PER, ORG, LOC, PROD, MISC | 그대로 | |
| EVT | EVENT | 이름만 EB 표기로 |
| GPE_LOC | LOC | 지침 2.1 "can be mapped to LOC" |
| GPE_ORG | ORG | 지침 2.1 "can be mapped to ORG" |
| DRV | 버림 (개수 기록) | 지침 2.1.8 "이름 자체가 아님" |

## 5. 지난번 p2에서 빠진 것
- 우리가 만든 6종류 정의 → NorNE 원문으로 교체
- "확실하지 않으면 빼라" → 빠짐. 애매하면 지침 2.2(기본 뜻)로 하나를 고름 (공개 NorNE 데이터에도 XXX · GPE_XXX는 0개)
- "같은 개체는 가장 긴 형태 하나만" → 빠짐 (지침은 나온 이름을 모두 표시)
- EB 예시 기사 5개 → 빠짐 (EB 정답은 NorNE 정의와 달라서 섞이면 안 됨. 지침 안 예시만 씀)
- "외부 지식 쓰지 마라 · 원문에 없는 이름 금지" → 출력 규칙 2("쓰인 그대로 복사")로 대신함

## 6. 길이 · 비용 (어림)
- system 블록 약 15,040글자 ≈ 약 4,000토큰. 모든 요청에서 같아서 캐시됨.

## 7. [원문] 지침 2장 ~ 2.3.11 전체 (system에 들어가는 그대로)

## 2. What should be annotated?

In the <Norwegian NER> project we annotate named entities. All names of people (fictional and real), organizations, places, products and events that are found in the texts should be annotated.

The main rules of thumb for annotating something as a name are:
- The word is **capitalized**
  Exceptions:
  - Most words in sentence-initial position
  - Names correctly spelled with initial lowercase, e.g. ‘de Soto’ or ‘iPhone’
  - Spelling errors, e.g. ‘charlie chaplin’
- The word has a **unique reference**, i.e. it points to a single thing in the world
  Exceptions:
  - Brands (e.g. ‘Audi’), refers to a single brand but a range of objects/object types
  - Some titles, e.g. the reference of ‘Kongen av Danmark’ will change over time
- The reference is **constant over time**
  - ‘Rosenborg-keeperen’ is not a name, as it’s reference will change over time
  - ‘O.J.-saken’ is a name, as it’s reference does not change
- The word is or contains a **proper noun**
  - ‘Per Hansen’ are two consecutive proper nouns with a single reference
  - Names may include words which are not proper nouns, e.g. prepositions, as in ‘Kongen av Danmark’
- The word is not inflected, and not possible to inflect (except for genetive form)
  - ‘Per’ can not be inflected: ‘Perer*’ or ‘Peren*’
  - ‘Pers’ is the genitive form, we do not treat genitives as inflections in our context

  - ‘Toyotaer’ or ‘Toyota’er’ : A few names may be inflected. We annotate the inflected forms as derived from the original name, but not as a name in itself.

Some examples which are regarded names:
- Names: E.g., ‘Harry Hole’, 'Hole', 'Harry'
- Initials: E.g. 'H.H.'
- Spelling mistakes: E.g. 'Hary Hole'
- All orthographic variations E.g. 'harry hole', 'Harry HOLE'
- Names of fictional characters, but only when capitalized: ‘Den Grønnkledde’ and ‘Fiskerkona’.

Some examples which are regarded non-names:
- Subject headings (except when they are a proper name like described above)
- Pronouns (han, hun, De, Dem, Deres)
- Expressions of time (exceptions are time expressions that refer to specific events, such as “9/11” and “22. juli”)
- Currencies (Euro, Kroner, etc.)

### 2.1 Entity types

There are 6 types of entities:
- Person (PER)
- Organisation (ORG)
- Location (LOC)
- Product (PROD)
- Event (EVT)
- Miscellaneous (MISC)

In addition, there are three “special” entity types:
- Geo-political entity, GPE,with sub-types:
  - GPE_LOC (mainly a locative sense), can be mapped to LOC
  - GPE_ORG (mainly a non-locative sense), can be mapped to ORG
  - GPE_XXX (uncertain about the sense)
- Words derived from names (DRV)
- Uncertain (XXX)

Entities are not organized hierarchically now, but this is also a possible future extension.

The same proper name can belong to different types due to different contexts. Thus, the same name can refer to both the organization and the place where it is:
- Hun jobbet for <u>Theatercaféen</u>(ORG), men de møttes på <u>Kafe Løve</u>(LOC).

Stortinget is a location when something happens there, and an organisation when they decide something.

Newspapers and tv-shows are products when we refer to the product, but organisations if we refer to them as workplaces.
- Han jobber i <u>Aftenposten</u>(ORG).
- Hun fikk <u>Aftenposten</u>(PROD) på døra.

Newspapers are organizations when they are actors:
- <u>Klassekampen</u>(ORG) skriver at...

...but products when the physical newspaper is referred to:
- I <u>Klassekampen</u>(PROD) står det at...

#### 2.1.1 Entity type: Person

The person name category includes names of real people and fictional characters. Names of animals and sometimes non-living things are also annotated as Person.
- Den kjente TV-hunden <u>Lassie</u>(PER)
- <u>Bo Obama</u>(PER) is a pet dog of the <u>Obama</u>(PER) family.

Family names should be annotated as person, even if they refer to several people.

Gods are also annotated as Persons, when capitalized and having a single reference
- <u>Gud</u>(PER) spiller en stor rolle i livet.

When sentence-initial and not having a single reference, it is not tagged:
- Gud_ eller ikke, <u>Zlatan</u>(PER) er best

#### 2.1.2 Entity type: Organization

Include any named collection of people, such as firms, institutions, organizations, pop groups, sports teams, unions, political parties etc.

Organization also includes names of places when they act as administrative units:
- <u>Vålerenga</u>(ORG) tapte mot <u>Tromsø</u>(ORG).

Corporate designators like AS, Co. and Ltd. Are to be included as part of the name.

The term “& co” in “Bjørgen & co” should not be annotated because it is a designator for unnamed persons, and not an organization or a company:
- <u>Bjørgen</u>(PER) & co gjorde rent bord

In contrast to e.g.:
- Advokatfirmaet <u>Lie & Co</u>(ORG) representerer <u>Hansen</u>(PER).
- Jeg leser ofte <u>Donald Duck & Co</u>(PROD)

#### 2.1.3 Entity type: Location

Includes geographical places, buildings and facilities. Examples are airports, churches, restaurants, hotels, tourist attractions, hospitals, shops, street addresses, roads, oceans, fjords, mountains, parks and also fictional locations.
Postal addresses are not annotated, but the building, town, county, country within the address are to be annotated, all as LOC entities.
E.g.:
- <u>Øvregaten 2a</u>(LOC), 5003 <u>Bergen</u>(LOC)

#### 2.1.4 Entity type: Products

All things artificially produced are regarded products. This may include more abstract entities, such as speeches, radio shows, programming languages, contracts, laws and even ideas (if they are named).

Brands are products when they refer to a product or a line of products, but organisation when they refer to the acting or producing entity:
- Jeg har kjøpt meg <u>Audi A9</u>(PROD). (Single reference)
- <u>Audi</u>(PROD) er den beste bilen. (Brand reference)
- <u>Audi</u>(ORG) lager de beste bilene. (Actor reference)
- <u>Audi</u>(ORG) hevder de ikke jukset med utslippene. (Actor reference)

#### 2.1.5 Entity type: Event

Includes names of festivals, cultural events, sports events, weather phenomena and wars. Events always have a time span, and often a location where they take place as well.

An event and the organization that arranges the event can share a name, but should be annotated with different categories: event and organization.
- <u>Quartfestivalen</u>(ORG) gikk konkurs i 2008.
- <u>Rolling Stones</u>(ORG) fikk dessverre aldri spilt på <u>Quartfestivalen</u>(EVT).

#### 2.1.6 Entity type: Miscellaneous

Includes all proper names that do not belong in the other categories. Examples are animals species, latin names and names of medical diseases and medical disorders. Things that are manufactured or produced are generally Products, whereas thing naturally or spontaneously arising are in general Miscellaneous.

#### 2.1.7 Special entity type: Geo-Political Entity

Geo-Political Entity (GPE) - GPE entities are geographical regions defined by political and/or social groups. A GPE entity subsumes and does not distinguish between a nation, its region, its government, or its people. Geo-Political Entities are composite entities comprised of a population, a government, a physical location, and a nation (or province, state, county, city, etc.).

An entity that is a GPE, is always tagged as a GPE, but further with a sub type. We further divide GPEs into two different senses, LOC and ORG, by the following principle:
- If a sense is mostly locative, annotate as GPE_LOC
- If a sense is **not** mostly locative, annotate as GPE_ORG
- If in doubt, annotate as GPE_XXX (temporary annotation), and we’ll discuss it and improve the guidelines

A GPE must be one of the following: Nation, City, Region with a parliament-like government
The following are not GPEs: Parts of cities, Roads,

Examples:
- <u>Finlands</u>(GPE_ORG) kvinnelige president, Tarja
- Presidenten i <u>Finland</u>(GPE_ORG)
- <u>Norge</u>(GPE_ORG) reagerer på politivolden i <u>Catalonia</u>(GPE_LOC)

Sometimes the names of GPE entities may be used to refer to other things associated with a region besides the government, people, or aggregate contents of the region. The most common examples are sports teams:
- <u>Norge</u>(ORG) slo <u>Sverige</u>(ORG) i <u>Sveits</u>(GPE_LOC)

These entities should be marked as teams (ORG), as they do not refer to any geo-political aspect of the entity.

#### 2.1.8 Special entity type: Derived

Special category for words with proper derived from names, with the following traits:
- Contains a full name
- Is capitalized
- Is not a name itself

Examples are:
- <u>Oslo-mannen</u>(DRV) sa at …
- <u>Høyre-leder</u>(DRV) <u>Jan Petersen</u>(PER)

Names that are inflected and used as nouns, are also tagged derived (DRV):
- Nobel-prisene

#### 2.1.9 Special entity type: Unknown

If you do not know which entity type to use, mark the entity as unknown. This is important in order to collect and document all difficult cases.

Example:
- <u>Kong Harald</u>(XXX) og dronning <u>Sonja</u>(PER) (should title be part of the name here)

When using XXX, always add a note about the reason for the uncertainty

### 2.2 Ambiguity

Ambiguity is a frequent source of doubt when annotating. We choose to solve ambiguity in general as follows:
- Always use local context (the document) to resolve ambiguity.
- Choose the entity type based on the local context.
- We assume that every entity has a base, or literal, meaning.
- When there is ambiguity, either because of lack of context or genuine ambiguity, always choose the literal meaning of the word(s).

Examples:
- Vietnam er flott (unclear reference, choose literal meaning GPE_LOC)
- Den kalde krigen var aldri det samme etter Vietnam (choose EVT here, as it is clear that the reference is the Vietnam war)
- Ifølge Aftenposten er… (ambiguous, choose literal meaning PROD)
- Stjal krokodille fordi dyrene ved Akvariet lider (ambiguous, choose literal meaning LOC)

### 2.3 Examples

#### 2.3.1 Nested names

Always annotate the whole name, never nested parts.

Annotate like this:
- <u>Høgskolen i Oslo og Akershus</u>(ORG)

And not like this:
- Høgskolen i <u>Oslo</u>(GPE) og <u>Akershus</u>(GPE)

#### 2.3.2 Possession/genitive

Annotate the genitive marker as part of the name
- <u>Harry Holes</u>(PER) kontor.

Note that the possessor and possessed named entity substring should be tagged separately:
- <u>Mortens</u>(PER) <u>Citroën</u>(PROD).

#### 2.3.3 Titles

Most titles do not have an initial capital letter in Norwegian. The exception are some instances of royal titles. We never annotate titles as a name or part of a name:
- Deres Majestet.
- Ærede <u>Kong Harald</u>(PER)
- Mullah <u>Omar</u>(PER)

Official work titles like ‘Fylkesmannen’ and ‘Rådmannen’ should be annotated as organizations because they refer to official institutions:
- I går ble det klart at <u>Fylkesmannen</u>(ORG) har vedtatt ...

When the same words refer to the person/occupation, they are not considered names:
- Fylkesmannen kjørte i grøfta sør for...

#### 2.3.4 Names connected by conjunctions

Annotate names connected by conjunctions as multiple distinct entities:
- <u>Eli</u>(PER) og <u>Carl I. Hagen</u>(PER)

#### 2.3.5 Names that include numbers

Include numbers when they are part of the entity name:
- <u>Pilestredet 48</u>(LOC)
- <u>Rema 1000</u>(ORG)
- <u>1001 natt</u>(PROD)
- <u>22. Juli</u>(EVT)

#### 2.3.6 Quotations around a name

Exclude quotations and other punctuation characters as part of the name:
- "<u>Forføreren</u>(PROD)" av <u>Jan Kjærstad</u>(PER).
- <u>Oslo</u>(GPE_LOC)-<u>Bergen</u>(GPE_LOC) er ganske langt…

#### 2.3.7 Words derived from names

Words that contain names, but are not in themselves a name, and are not capitalized, should not be annotated:
- Han der newyorkeren
- <u>New York-baserte</u>(DRV) <u>ACLU</u>(ORG).
- Bergensbølgen er en betegnelse på populærmusikalske strømninger fra bergensområdet.
- Bergensbølgen er en betegnelse på populærmusikalske strømninger fra <u>Bergen-distriktet</u>(DRV).
- Folk sier at bergensbølgen er en betegnelse på populærmusikalske strømninger fra <u>Bergen</u>(GPE).

The reason for this is that these words do not have a unique entity as a reference, but rather exploit an entity as part of their semantics. Also, the derived word itself belongs to a word class not being a Proper Noun.

#### 2.3.8 Proper names that include hyphens

All names that include hyphens should be annotated, if and only if they constitute a new name:
- <u>Lillehammer-saken</u>(EVT) (named event)

- Lillehammer-advokaten (not a name)

#### 2.3.9 - og, - eller and slashes

Names that are combined using various conventions, should be given type by the combination of the names:
- <u>Arbeids- og inkluderingsdepartementet</u>(ORG)
- <u>HIV/AIDS-katastrofen</u>(DRV)
- <u>Per- eller Arne-saken</u>(EVT) (fictional example)

#### 2.3.10 Names containing lowercased words

According to [Språkrådets advice concerning capitalization](http://www.sprakradet.no/sprakhjelp/Skriveregler/Stor_eller_liten_forbokstav/), many names should only be capitalized in their first word. We still treat the following words as part of the name:
- <u>Oslo rådhus</u>(ORG) vedtok i dag.
- <u>Oslo rådhus</u>LOC) ble innviet i 1950.

#### 2.3.11 Names and metonymical usage

There are subtle differences between metonymy, derived senses and actual new names. A few examples from the data:
- I dag skal <u>Fr.p.-gruppen</u>(DRV) si ja eller nei til en ny regjering <u>Bondevik</u>(PER).

Here, we choose the literal sense.

- <u>Fr.p.</u>(ORG) baner veien for <u>Bondevik II</u>(ORG).

In this example, however, we are talking about a specific government. It even has it’s own name, given the “II” suffix.

- I dag skal <u>Fr.p.-gruppen</u>(DRV) ta stilling til om de vil felle <u>Bondevik-regjeringen</u>(ORG). (fictional)

In this example, the Fr.p.-gruppen is interpreted as a generic term, whereas Bondevik-regjeringen has a clear reference, even though the reference is not constant.The boundaries here are not clear, however.

