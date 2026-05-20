# Lista de Exercícios — Embeddings & APIs de LLM

> Aula: Fundamentos de Vetorização e Embeddings + Exploração de APIs de Modelos de Linguagem
> Nível: Iniciante com noção de código (Python)
> Tempo estimado total: 3-4 horas de prática

---

## Como usar esta lista

Os exercícios estão divididos em **3 níveis de dificuldade**:

- 🟢 **Básico** — para fixar o conceito recém-visto
- 🟡 **Intermediário** — para começar a juntar as ideias
- 🔴 **Desafio** — para quem quer ir além

Cada exercício tem: enunciado, dicas e critério do que conta como "feito".

---

# Parte 1 — Fundamentos de Vetorização e Embeddings

## Setup inicial

Antes de tudo, instale as bibliotecas que vamos usar:

```bash
pip install sentence-transformers numpy scikit-learn
```

E confirme que está tudo OK:

```python
from sentence_transformers import SentenceTransformer
print("Tudo certo!")
```

---

## 🟢 Exercício 1.1 — Vetorização manual com Bag-of-Words

**Enunciado:** Sem usar nenhuma biblioteca, escreva uma função `bag_of_words(frase, vocabulario)` que retorne um vetor com a contagem de cada palavra do vocabulário na frase.

**Exemplo:**

```python
vocabulario = ["gato", "cachorro", "dorme", "corre"]
bag_of_words("O gato dorme e o cachorro corre", vocabulario)
# → [1, 1, 1, 1]
```

**Dicas:**
- Use `.lower()` para ignorar maiúsculas.
- Use `.split()` para separar as palavras.

**Critério de pronto:** sua função retorna o vetor correto para 3 frases de teste diferentes.

---

## 🟢 Exercício 1.2 — Seu primeiro embedding

**Enunciado:** Use o `sentence-transformers` para gerar o embedding das seguintes 3 frases. Imprima o tamanho (quantidade de dimensões) do vetor.

```python
frases = [
    "Eu amo pizza.",
    "Adoro comer pizza.",
    "Hoje vai chover muito.",
]
```

**Dicas:**
- Use o modelo `'paraphrase-multilingual-MiniLM-L12-v2'`.
- Use `len(vetor)` para descobrir as dimensões.

**Critério de pronto:** você consegue dizer quantas dimensões o vetor tem e mostrar os 5 primeiros números do embedding da primeira frase.

---

## 🟢 Exercício 1.3 — Calculando similaridade

**Enunciado:** Usando os 3 embeddings do exercício anterior, calcule a similaridade do cosseno entre:

1. Frase 1 e Frase 2 (devem ser parecidas)
2. Frase 1 e Frase 3 (devem ser diferentes)

**Dica:** use `from sentence_transformers import util` e `util.cos_sim(a, b)`.

**Critério de pronto:** você imprime os 2 scores e explica em uma frase por que um é alto e o outro é baixo.

---

## 🟡 Exercício 1.4 — Encontre o mais parecido

**Enunciado:** Dado um conjunto de "perguntas frequentes" e uma pergunta do usuário, encontre a FAQ mais parecida.

```python
faq = [
    "Como faço para trocar minha senha?",
    "Quais são as formas de pagamento?",
    "Qual o prazo de entrega?",
    "Como cancelar minha assinatura?",
    "Posso devolver um produto?",
]

pergunta_usuario = "Quero meu dinheiro de volta de uma compra que fiz."
```

**Tarefa:**
1. Gere o embedding de todas as FAQs.
2. Gere o embedding da pergunta do usuário.
3. Calcule a similaridade da pergunta com cada FAQ.
4. Imprima a FAQ mais parecida e o score.

**Critério de pronto:** o programa retorna a FAQ "Posso devolver um produto?" como a mais parecida.

---

## 🟡 Exercício 1.5 — Detector de duplicatas

**Enunciado:** Dada uma lista de comentários, encontre todos os pares de comentários que são quase duplicatas (similaridade > 0.85).

```python
comentarios = [
    "O produto chegou rápido e em boas condições.",
    "Adorei! Chegou rapidinho e bem embalado.",
    "Não gostei, o material parece frágil.",
    "Produto frágil, não vale o preço.",
    "Entrega super rápida, recomendo!",
    "A cor é diferente da foto.",
]
```

**Tarefa:** liste todos os pares (i, j) cujo score > 0.85.

**Critério de pronto:** seu programa identifica pelo menos 2 pares de comentários parecidos.

---

## 🟡 Exercício 1.6 — Agrupando textos (clustering manual)

**Enunciado:** Dada uma lista de manchetes de notícias, agrupe-as manualmente em "esporte", "tecnologia" e "saúde" usando embeddings.

```python
manchetes = [
    "Brasil vence partida de futebol no último minuto",
    "Nova vacina contra dengue é aprovada",
    "Apple lança novo iPhone com IA integrada",
    "Maratona de São Paulo bate recorde de inscritos",
    "Estudos mostram benefícios da meditação na saúde mental",
    "OpenAI anuncia GPT-5 com capacidades de raciocínio",
]

# Embeddings "âncora" das categorias
categorias = ["esporte", "tecnologia", "saúde"]
```

**Tarefa:** para cada manchete, calcule a similaridade com cada categoria e atribua a manchete à categoria de maior score.

**Critério de pronto:** classificações corretas para pelo menos 5 das 6 manchetes.

---

## 🔴 Exercício 1.7 — Mini motor de busca semântica

**Enunciado:** Construa uma função `buscar(consulta, documentos, top_k=3)` que retorne os `top_k` documentos mais parecidos com a consulta.

```python
documentos = [
    "Python é uma linguagem de programação fácil de aprender.",
    "Cachorros são animais de estimação populares.",
    "Machine learning está revolucionando várias áreas.",
    "Receita: misture farinha, ovos e leite para fazer panquecas.",
    "Inteligência artificial usa muito Python no dia a dia.",
    "Gatos são independentes e gostam de espaços altos.",
    # ... adicione mais 10 documentos seus
]

buscar("Como começar com IA?", documentos, top_k=3)
# → deve retornar algo como:
# [("Machine learning está revolucionando...", 0.62),
#  ("Inteligência artificial usa muito Python...", 0.55),
#  ("Python é uma linguagem...", 0.40)]
```

**Critério de pronto:** sua função retorna uma lista ordenada por score decrescente.

---

## 🔴 Exercício 1.8 — Visualizando embeddings em 2D

**Enunciado:** Use `scikit-learn` (PCA ou t-SNE) para reduzir embeddings de 384 dimensões para 2 dimensões e plote em um gráfico.

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
```

**Tarefa:**
1. Gere embeddings para 12-15 frases de 3 categorias diferentes (ex.: comida, esporte, tecnologia).
2. Use PCA para reduzir para 2D.
3. Plote os pontos coloridos por categoria.

**Critério de pronto:** o gráfico mostra que frases da mesma categoria ficam próximas no espaço 2D.

---

# Parte 2 — APIs de Modelos de Linguagem

## Setup inicial

Crie contas (gratuitas, todas têm free tier) e gere chaves:

- OpenAI → https://platform.openai.com/api-keys
- Gemini → https://aistudio.google.com/apikey
- Groq → https://console.groq.com/keys
- Hugging Face → https://huggingface.co/settings/tokens

Defina como variáveis de ambiente:

```bash
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="..."
export GROQ_API_KEY="gsk_..."
export HF_TOKEN="hf_..."
```

Instale os SDKs:

```bash
pip install openai google-generativeai groq huggingface_hub
```

> ⚠️ **Importante:** se algum provedor estiver fora do seu acesso, foque nos que funcionam. Os conceitos são os mesmos.

---

## 🟢 Exercício 2.1 — Olá, LLM!

**Enunciado:** Faça uma chamada à API da OpenAI (ou Groq, se preferir grátis) pedindo para o modelo se apresentar em 1 parágrafo, em português.

**Critério de pronto:** o programa imprime a resposta na tela.

---

## 🟢 Exercício 2.2 — System prompt em ação

**Enunciado:** Repita o exercício anterior, mas usando um `system` prompt que defina:

> "Você é um pirata. Responda sempre como um pirata falando português."

**Critério de pronto:** a resposta vem com "arrr", "marujo", "tesouro" e afins. 🏴‍☠️

---

## 🟢 Exercício 2.3 — Brincando com temperature

**Enunciado:** Faça 3 chamadas com o **mesmo prompt** ("Escreva um nome criativo para uma cafeteria"), mas variando a temperature:
- `temperature=0`
- `temperature=0.7`
- `temperature=1.5`

Rode cada uma 3 vezes.

**Critério de pronto:** você consegue explicar em 1 parágrafo o que observou — qual variação dá respostas mais "iguais" e qual dá respostas mais "loucas".

---

## 🟡 Exercício 2.4 — Chatbot com memória

**Enunciado:** Faça um chatbot de console que mantém o histórico da conversa.

```python
historico = [
    {"role": "system", "content": "Você é um assistente educado."}
]

while True:
    user_input = input("Você: ")
    if user_input == "sair":
        break
    historico.append({"role": "user", "content": user_input})
    # ... chame a API com `historico`
    # ... acrescente a resposta como {"role": "assistant", "content": ...}
    # ... imprima a resposta
```

**Critério de pronto:** o bot lembra do que foi dito antes. Teste:
- "Meu nome é Maria."
- "Qual é o meu nome?"

Ele precisa responder "Maria".

---

## 🟡 Exercício 2.5 — Comparando provedores

**Enunciado:** Mande o **mesmo prompt** para OpenAI (gpt-4o-mini), Gemini (gemini-1.5-flash) e Groq (llama-3.1-8b-instant).

Prompt sugerido:
> "Explique, em 3 frases curtas, o que é uma rede neural, para uma criança de 10 anos."

Imprima as 3 respostas lado a lado e meça quanto tempo cada uma demorou.

**Dica:** use `import time; t0 = time.time(); ...; print(time.time() - t0)`.

**Critério de pronto:** você consegue dizer qual foi o mais rápido e dar uma opinião sobre qual respondeu melhor.

---

## 🟡 Exercício 2.6 — Extração estruturada

**Enunciado:** Dado o texto abaixo, peça ao LLM para retornar **apenas JSON** com os campos: `nome`, `idade`, `cidade`, `profissao`.

```python
texto = """
Olá, meu nome é Carlos Silva, tenho 32 anos e moro em Recife.
Trabalho como engenheiro de software em uma startup local.
"""
```

**Resultado esperado:**
```json
{
  "nome": "Carlos Silva",
  "idade": 32,
  "cidade": "Recife",
  "profissao": "engenheiro de software"
}
```

**Dicas:**
- Na OpenAI, use `response_format={"type": "json_object"}`.
- Em outros provedores, peça explicitamente: "Responda apenas JSON válido, sem texto extra."
- Faça `json.loads(resposta)` para validar.

**Critério de pronto:** o programa retorna um dicionário Python com os 4 campos corretos.

---

## 🟡 Exercício 2.7 — Classificador de sentimento

**Enunciado:** Faça uma função `classificar_sentimento(texto) -> str` que use um LLM para classificar o sentimento de um comentário como `"positivo"`, `"negativo"` ou `"neutro"`.

Teste com:

```python
exemplos = [
    "Adorei o atendimento! Voltarei com certeza.",
    "Esperei 40 minutos e a comida chegou fria.",
    "O lugar é como descrito no site.",
    "Melhor pizza da minha vida!",
    "Nunca mais.",
]
```

**Dica:** use `temperature=0` para classificações.

**Critério de pronto:** acertar pelo menos 4 dos 5 exemplos.

---

## 🔴 Exercício 2.8 — Calculadora de custo

**Enunciado:** Crie uma função `estimar_custo(messages, modelo) -> float` que:

1. Conte quantos tokens há no input (use a biblioteca `tiktoken` para OpenAI, ou aproxime: 1 token ≈ 3 caracteres em português).
2. Receba como segundo argumento o nome do modelo.
3. Use uma tabela de preços que você define e retorne o **custo estimado em dólares** apenas do input.

```python
PRECOS = {
    "gpt-4o-mini":     {"input": 0.15, "output": 0.60},  # por 1M tokens
    "gpt-4o":          {"input": 2.50, "output": 10.00},
    "gemini-1.5-flash":{"input": 0.07, "output": 0.30},
    # ...
}
```

**Critério de pronto:** sua função retorna um número plausível (geralmente fração de centavo) para mensagens curtas.

---

## 🔴 Exercício 2.9 — Mini-RAG (junta os dois módulos!)

**Enunciado:** Crie um mini-chatbot que conhece sobre **um tema específico** usando RAG.

Passos:

1. Crie uma lista de 8-12 "documentos" sobre um tema do seu interesse (futebol do seu time, sua empresa, suas matérias da faculdade, etc.).
2. Gere embeddings de todos os documentos (Hugging Face / sentence-transformers).
3. Para cada pergunta do usuário:
   - Gere o embedding da pergunta.
   - Encontre os 3 documentos mais parecidos.
   - Monte um prompt para o LLM:
     ```
     Use APENAS os documentos abaixo para responder.
     Se a resposta não estiver nos documentos, diga que não sabe.

     Documentos:
     1. ...
     2. ...
     3. ...

     Pergunta: {pergunta}
     ```
   - Chame a API (qualquer provedor) e mostre a resposta.

**Critério de pronto:**
- Pergunta sobre o tema → responde com base nos docs.
- Pergunta fora do tema → diz "não sei".

---

## 🔴 Exercício 2.10 — Comparador de respostas com voto

**Enunciado:** Faça um sistema que:

1. Recebe uma pergunta.
2. Chama **3 provedores diferentes** (OpenAI, Gemini, Groq) com a mesma pergunta.
3. Mostra as 3 respostas.
4. Faz uma 4ª chamada (use o provedor que preferir) com o prompt:
   > "Aqui estão 3 respostas para a pergunta '{X}'. Qual é a melhor e por quê? Responda em 2 frases."
5. Imprime o "veredito".

**Critério de pronto:** o programa roda sem erro e retorna um juiz final.

---

# 🎁 Projeto final (opcional, mas recomendado)

Junte tudo em **um projeto seu** à sua escolha. Algumas ideias:

- **Buscador de receitas semântico** — dado "quero algo doce com fruta", encontra receitas parecidas.
- **Triagem de e-mails** — classifica e-mails em "urgente / normal / spam" usando LLM.
- **Resumidor de PDFs** — recebe um PDF, divide em pedaços, faz embedding, e responde perguntas sobre ele.
- **Roteador de atendimento** — recebe a mensagem de um cliente e direciona para o departamento certo (financeiro, suporte técnico, vendas).

> 💡 **Dica:** comece pelo mais simples possível. Faça funcionar com 5 entradas, depois cresça.

---

## Checklist final

- [ ] Conseguiu gerar e comparar embeddings.
- [ ] Entendeu a diferença entre BoW e embeddings modernos.
- [ ] Fez ao menos 1 chamada para cada provedor.
- [ ] Conseguiu pegar `usage` (tokens) e estimar custo.
- [ ] Brincou com `temperature` e viu a diferença.
- [ ] Construiu pelo menos um mini-projeto que junta embeddings + LLM.

**Se marcou tudo, parabéns — você sabe o suficiente para começar a construir produtos reais com IA! 🎉**
