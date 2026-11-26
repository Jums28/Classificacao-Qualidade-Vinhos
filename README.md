# 🍷 Prevendo a qualidade de vinhos tintos a partir de análises de laboratório

> Projeto final da parceria **EBAC × Semantix** — Profissão Cientista de Dados
> Autora: **Juliana Marques Santos**

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SEU-USUARIO/classificacao-qualidade-vinhos/blob/main/classificacao_qualidade_vinhos.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange) ![Licença](https://img.shields.io/badge/licença-MIT-green)

---

## O problema de negócio

A nota de qualidade de um vinho é dada por **provadores especialistas**: um processo caro, lento, que depende da agenda de poucas pessoas e tem um componente subjetivo. Já as **análises físico-químicas** (teor alcoólico, acidez, sulfatos, dióxido de enxofre etc.) são baratas, rápidas e fazem parte da rotina de controle de qualidade de qualquer vinícola.

**Pergunta:** é possível prever a nota sensorial de um vinho usando apenas as análises de laboratório?

**Por que Machine Learning?** A relação entre a química e a nota não é simples nem linear: nenhuma variável sozinha explica a qualidade, e o efeito de uma depende das outras. Um modelo aprende esses padrões a partir de vinhos já avaliados e pode, depois, **triar novos lotes em segundos**, ajudando a vinícola a:

- priorizar quais lotes enviar para a prova sensorial;
- sinalizar cedo lotes com risco de qualidade baixa;
- identificar candidatos a rótulos **premium**.

## Resultados em 30 segundos

| | |
|---|---|
| 🎯 **Acerto da nota exata** (estimativa honesta, sem vazamento) | **~62%**, contra 43% de um chute fixo na nota mais comum |
| 📏 **Previsões a até ±1 nota da real** | **~96%** |
| 🥇 **Triagem de vinhos premium** (nota ≥ 7) | sinalizando 19% dos lotes, encontra **2/3 dos premium**, com taxa de acerto **3,4× maior** que ao acaso |
| 🔬 **O que mais pesa na nota** | álcool (↑), sulfatos (↑) e acidez volátil (↓) |
| ⚠️ **Achado metodológico** | 240 linhas duplicadas inflavam a acurácia em ~8 p.p.; corrigido com validação cruzada agrupada |

<p align="center"><img src="07_triagem_premium.png" width="720" alt="Na triagem de premium, o modelo multiplica por 3,4 a taxa de acerto"></p>

---

## Estrutura do repositório

```
classificacao-qualidade-vinhos/
├── README.md                              ← documentação (este arquivo)
├── winequality-red.csv                    ← base pública (UCI, CC BY 4.0)
├── classificacao_qualidade_vinhos.ipynb   ← análise completa, executada
├── 01_ … 07_*.png                         ← visualizações geradas pelo notebook
├── requirements.txt
└── LICENSE
```

---

## 1. Coleta de dados

**Fonte.** *Wine Quality Data Set* — UCI Machine Learning Repository ([doi:10.24432/C56S3T](https://doi.org/10.24432/C56S3T)), originalmente publicado por Cortez et al. (2009). Usamos a parte de **vinhos tintos** da variante portuguesa *Vinho Verde*.

**Natureza dos dados.** Públicos, sem dados pessoais e sem informação confidencial (por questões de sigilo comercial, a base original não traz marca, preço nem tipo de uva). Licença **Creative Commons Attribution 4.0**, que permite redistribuição com atribuição — por isso o CSV está incluído no repositório.

**Conteúdo.** 1.599 vinhos × 12 colunas: 11 medidas físico-químicas de laboratório + `quality`, a mediana de pelo menos três avaliações de especialistas numa escala de 0 a 10. 

**Dicionário de dados**

| Coluna | Descrição | Unidade |
|---|---|---|
| `fixed acidity` | Acidez fixa (principalmente ácido tartárico) | g/dm³ |
| `volatile acidity` | Acidez volátil (ácido acético); em excesso dá aroma de vinagre | g/dm³ |
| `citric acid` | Ácido cítrico; confere frescor | g/dm³ |
| `residual sugar` | Açúcar residual após a fermentação | g/dm³ |
| `chlorides` | Cloretos (sal) | g/dm³ de cloreto de sódio |
| `free sulfur dioxide` | SO₂ livre; protege contra oxidação e micróbios | mg/dm³ |
| `total sulfur dioxide` | SO₂ total (livre + combinado) | mg/dm³ |
| `density` | Densidade | g/cm³ |
| `pH` | pH | — |
| `sulphates` | Sulfatos (sulfato de potássio); aditivo antimicrobiano | g/dm³ |
| `alcohol` | Teor alcoólico | % vol. |
| `quality` | **Alvo.** Mediana de ≥ 3 avaliações sensoriais de especialistas | 0 a 10 (observado: 3 a 8) |

**Qualidade dos dados.**

| Verificação | Resultado | Decisão |
|---|---|---|
| Tipos | 11 `float64` + alvo `int64`, nenhuma coluna categórica | nenhum *encoding* necessário |
| Valores faltantes | 0 em todas as colunas | nenhuma imputação ou remoção |
| Duplicatas | 240 linhas (15%) idênticas a outras | mantidas, mas **agrupadas na validação** (ver 2.5) |
| Outliers (regra 1,5 × IQR) | presentes em quase todas as variáveis, sobretudo açúcar residual, cloretos e SO₂ total | mantidos: são valores plausíveis e o modelo de árvores é robusto a extremos |

---

## 2. Modelagem

### 2.1 Análise exploratória

<p align="center"><img src="01_distribuicao_notas.png" width="640" alt="82% dos vinhos receberam nota 5 ou 6"></p>

O alvo é **muito desbalanceado**: notas 5 e 6 somam 82,5% da base, enquanto as notas 3, 4 e 8 juntas são apenas 5%. Não há vinhos com nota 1, 2, 9 ou 10 — o problema é uma **classificação multiclasse com 6 classes (3 a 8)**. Isso define tanto a métrica (F1 ponderado e F1 macro, não só acurácia) quanto a divisão estratificada dos dados.

<p align="center"><img src="02_alcool_acidez_por_nota.png" width="760" alt="Vinhos mais bem avaliados têm mais álcool e menos acidez volátil"></p>

As variáveis mais associadas à nota são **álcool** (r = +0,48) e **acidez volátil** (r = −0,39), seguidas de sulfatos (+0,25) e ácido cítrico (+0,23). O padrão é coerente com a enologia: a acidez volátil elevada está ligada ao aroma de vinagre, um defeito clássico.

### 2.2 Pré-processamento e seleção de variáveis

- **Seleção:** mantidas as 8 variáveis com |correlação de Pearson com a nota| ≥ 0,10; descartadas `residual sugar`, `free sulfur dioxide` e `pH`. Na seção 2.6 testamos as 11 variáveis e o resultado é praticamente o mesmo, então a versão mais simples foi mantida.
- **Escala:** sem normalização no Random Forest (árvores não dependem de escala). Na Regressão Logística, a padronização fica **dentro de um pipeline**, ajustada só nos dados de treino de cada fold.
- **Divisão:** 80% treino / 20% teste, **estratificada** pela nota (garante as classes raras nos dois conjuntos), `random_state=42`.

### 2.3 Modelo base — Random Forest

Escolhido por lidar bem com relações não lineares e interações entre variáveis, ser robusto a outliers, dispensar normalização e oferecer importância de variáveis interpretável.

| Métrica (teste, 320 vinhos) | Valor |
|---|---|
| Acurácia | 0,669 |
| F1 ponderado | 0,654 |
| F1 macro | 0,418 |

Desempenho bom nas notas 5 e 6 (F1 0,72 e 0,66) e na 7 (0,62); **nulo nas notas 3 e 4**, que o modelo nunca acertou.

### 2.4 Otimização de hiperparâmetros

`RandomizedSearchCV` com 40 combinações × validação cruzada de 5 folds no **treino** (o teste não participa da escolha), otimizando o F1 ponderado. Melhor combinação: `class_weight='balanced_subsample'`, `max_depth=30`, `max_features=None`, `min_samples_split=5`, `n_estimators=212`. No teste: acurácia 0,678 (+0,9 p.p.) e F1 ponderado 0,664 — ganho de cerca de 3 acertos em 320, dentro da variação esperada.

### 2.5 Rigor metodológico: vazamento por duplicatas

Ao revisar o projeto, verificamos a hipótese levantada na reflexão final: **76 dos 320 vinhos do teste (24%) tinham uma cópia idêntica no treino**. O modelo estava sendo avaliado, em parte, em vinhos que já tinha visto.

A correção foi usar **validação cruzada estratificada e agrupada** (`StratifiedGroupKFold`): cada combinação única de linha vira um grupo, e cópias nunca são separadas entre treino e validação. Cinco folds repetidos com três sementes (15 avaliações) dão também uma estimativa com barra de erro.

<p align="center"><img src="05_impacto_vazamento.png" width="720" alt="Duplicatas inflavam a acurácia em cerca de 8 pontos"></p>

### 2.6 Comparação de modelos (validação agrupada)

| Modelo | Acurácia | F1 ponderado | F1 macro |
|---|---|---|---|
| Referência (sempre nota 5) | 0,426 | 0,254 | 0,100 |
| Regressão Logística (padronizada, pesos balanceados) | 0,398 | 0,448 ± 0,021 | 0,260 |
| HistGradientBoosting | 0,581 | 0,563 ± 0,041 | 0,274 |
| Random Forest (otimizado na seção 2.4) | 0,596 | 0,583 ± 0,037 | 0,295 |
| **Random Forest (padrão)** | **0,615** | **0,593 ± 0,033** | 0,288 |

*8 variáveis selecionadas; média (± desvio-padrão) de 15 folds agrupados. Com as 11 variáveis originais, os resultados variam menos de 0,02.*

<p align="center"><img src="06_comparacao_modelos.png" width="720" alt="Random Forest padrão é o melhor; otimizar não trouxe ganho real"></p>

- Todos os modelos superam a referência, e o Random Forest é o melhor: confirma a escolha.
- O modelo linear fica bem atrás, o que indica relações não lineares entre química e nota.
- **O ganho da otimização não se sustenta** sob a régua honesta. A busca usou folds com vazamento e favoreceu árvores muito profundas, que memorizam as cópias. Lição: a validação da busca precisa ser a mesma da avaliação final.

### 2.7 Interpretação e padrão de erros

<p align="center"><img src="03_importancia_variaveis.png" width="640" alt="Álcool, sulfatos e acidez volátil concentram o poder preditivo"></p>

<p align="center"><img src="04_matriz_confusao.png" width="560" alt="Quando erra, o modelo quase sempre erra por uma nota"></p>

Com previsões *fora da amostra* para os 1.599 vinhos, o modelo acerta a nota exata em 61,7% dos casos e fica **a até ±1 nota em 95,7%**. Os erros vão quase sempre para notas vizinhas, e as notas extremas são "puxadas" para o centro (5 e 6) por falta de exemplos.

### 2.8 Do modelo à decisão: triagem de vinhos premium

Como a nota exata é difícil nos extremos, reformulamos a pergunta para o uso mais valioso no negócio: **"este lote é premium (nota ≥ 7)?"**. Random Forest binário, mesma validação agrupada:

| Limiar | Lotes sinalizados | Precisão | Premium encontrados (recall) | Ganho vs. acaso |
|---|---|---|---|---|
| 0,2 | 27% | 39% | 78% | 2,9× |
| **0,3** | **19%** | **47%** | **67%** | **3,4×** |
| 0,4 | 14% | 52% | 54% | 3,8× |
| 0,5 | 10% | 56% | 42% | 4,2× |

ROC AUC = **0,87**. O limiar é uma escolha de negócio: mais baixo quando deixar passar um premium custa caro, mais alto quando a prova sensorial é o gargalo.

---

## 3. Conclusões

1. **As análises de laboratório carregam sinal real sobre a qualidade.** Álcool, sulfatos e acidez volátil são os fatores dominantes, de forma coerente com a enologia.
2. **Random Forest foi o melhor modelo** entre os comparados. Na estimativa honesta, acerta a nota exata em ~62% dos vinhos (contra 43% de um chute fixo) e fica a ±1 nota em ~96%.
3. **A acurácia de 67–68% do teste único estava inflada por duplicatas** em cerca de 8 p.p. Identificar e corrigir esse vazamento foi o principal ganho de rigor do projeto — e mostrou que a otimização de hiperparâmetros não trazia ganho real.
4. **As notas extremas (3, 4 e 8) seguem como ponto fraco.** É uma limitação dos dados (10, 53 e 18 exemplos), não do algoritmo: nenhum modelo testado as resolve.
5. **Como ferramenta de triagem de vinhos premium, o modelo já gera valor:** concentra a prova sensorial em ~1/5 dos lotes e encontra 2/3 dos premium, com taxa de acerto 3,4× maior que ao acaso.

**Recomendação.** Usar o modelo como **apoio** à prova sensorial, não como substituto: triar lotes, priorizar a agenda dos provadores e sinalizar candidatos a premium.

**Limitações.** Base de uma única variante regional (*Vinho Verde* tinto), sem informação de uva, safra ou preço; a nota é a mediana de poucos avaliadores; poucas amostras nas classes extremas.

**Próximos passos.**
- Refazer a busca de hiperparâmetros com a validação agrupada, otimizando o F1 macro.
- Tratar o desbalanceamento (SMOTE ou *oversampling* dentro do pipeline de validação) e testar abordagens ordinais, em que errar 5 por 6 pesa menos que 3 por 8.
- Coletar mais vinhos com notas extremas — nenhum ajuste de modelo substitui exemplos.
- Testar o modelo com dados de outras safras antes de qualquer uso em produção.

---

## Como reproduzir

**Google Colab:** clique no botão "Abrir no Colab" no topo e envie o `winequality-red.csv` quando o notebook pedir.

**Localmente:**

```bash
git clone https://github.com/SEU-USUARIO/classificacao-qualidade-vinhos.git
cd classificacao-qualidade-vinhos
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook classificacao_qualidade_vinhos.ipynb
```

Execute as células na ordem; as figuras são regeneradas em ``. Todas as etapas aleatórias usam semente fixa (`SEED = 42`). Testado com Python 3.13, pandas 3.0, scikit-learn 1.9, matplotlib 3.11 e seaborn 0.13; a execução completa leva cerca de 3 minutos.

## Referências

- Cortez, P., Cerdeira, A., Almeida, F., Matos, T. & Reis, J. (2009). *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems, 47(4), 547–553. [doi:10.1016/j.dss.2009.05.016](https://doi.org/10.1016/j.dss.2009.05.016)
- Cortez, P. et al. (2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository. [doi:10.24432/C56S3T](https://doi.org/10.24432/C56S3T)
- Documentação do scikit-learn: [`StratifiedGroupKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html), [`RandomizedSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html), [importância por permutação](https://scikit-learn.org/stable/modules/permutation_importance.html).

## Autora

**Juliana Marques Santos** — Cientista de Dados em formação (EBAC)
[LinkedIn](https://www.linkedin.com/in/SEU-PERFIL) · [GitHub](https://github.com/SEU-USUARIO)
